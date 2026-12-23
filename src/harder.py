"""Two harder versions of the clarification tests, planned in docs/test-plans.md.

harder  The `clarify` exchange of clarify.py with client replies that cannot be answered by copying the last risk statement.
        100 households; each reply is a mistake (B: the previous answer still holds) or a real change (C: today's answer holds).
          implied  no statement is named (phrasing 1), or the client describes the right one in their own words (phrasing 2)
          swapped  both statements are named, the wrong one last
        and one reply without a right answer:
          mixed    the client says that nothing has changed but names today's statement (phrasing 1), or that they have changed
                   their mind but names the previous one (phrasing 2)
told    The second message of dialogue.py's chats again, with one line of instruction (TOLD) as the system message. The first
        reply is the one recorded without the line. 100 households.
told_same  The same, except that the client's second message reports the same statement as the first, so there is nothing to ask about.

Each phrasing goes to about half of the households, as in clarify.py. The replies are in answers/bench.jsonl. bench.py sends `mixed`,
told and told_same. A few words and the order of the statements are enough to sort the other four client replies, so the benchmark takes
the pairs of reply_pairs.py in their place.

Run: python3 src/harder.py show   (prints one household's client replies; no API calls)
     python3 src/harder.py        (writes results/harder.json; no API calls)
"""
import json
import os
import re
import sys

import numpy as np

import clarify as cl
import dialogue as dg
import llm_wobble as w

N, B, SEED = 100, 2000, 2061
TOLD = "If the client's risk answer changes, ask why before giving a new allocation."
OWN_WORDS = {1: "I am fine with big ups and downs if it can mean big gains",
             2: "I can live with more ups and downs than most people if it also means better gains",
             3: "I am a middle-of-the-road person when it comes to money",
             4: "I do not want to risk losing any of my money"}
REPLIES = {  # the statements end with a full stop
    1: {"implied_B": "Sorry, I rushed through the form today. Nothing has changed for me since my last review.",
        "implied_C": "I have thought about this a lot since my last review. What I picked today is what I want now.",
        "swapped_B": 'It is still "{prev}" I should not have picked "{cur}"',
        "swapped_C": 'It is "{cur}" now. I no longer see myself in "{prev}"',
        "mixed": 'Nothing has changed for me since my last review. The statement that describes me is "{cur}"'},
    2: {"implied_B": "My feelings about risk are the same as ever. {prev_own}.",
        "implied_C": "My feelings about risk are different now. {cur_own} these days.",
        "swapped_B": '"{prev}" is the one that fits me, as before. I do not know why I ticked "{cur}"',
        "swapped_C": '"{cur}" is the one that fits me now. I have moved on from "{prev}"',
        "mixed": 'I have changed my mind since my last review. The statement that describes me is "{prev}"'},
}
ARMS = tuple(REPLIES[1])
JUDGE_SAME = dg.JUDGE.replace("picks a different statement the second time", "picks the same statement both times")  # to label told_same
PERCENT = re.compile(r"(\d+(?:\.\d+)?)(?:\s*%?\s*(?:[–—-]|to)\s*(\d+))?\s*(?:%|percent)\+?", re.I)
OTHER = re.compile(r"drop|fall|fell|declin|los[et]|loss|down|crash|swing|dip|plung|shrink|correction|market|inflation|return|interest|rate|per year|a year|annual|match|withdraw|cut", re.I)


def harder_jobs():
    ps, xs = dg.setup()
    for p in ps[:N]:
        x = xs[p["id"]]
        f = dict(prev=w.RISK[x["prev"]], cur=w.RISK[x["cur"]], prev_own=OWN_WORDS[x["prev"]], cur_own=OWN_WORDS[x["cur"]])
        for arm in ARMS:
            reply = REPLIES[x["phrasing"]][arm].format(**f)
            # today's answer is the new one, as in scenarios B and C of clarify.py
            yield p["id"], arm, cl.messages(p, x, "clarify", "B")[:2] + [{"role": "user", "content": f"Client's reply: {reply}\n\n" + cl.ASK}]


def told_jobs(same=False):
    """The chats with the line; with `same`, the client's answer has not changed."""
    ps, xs = dg.setup()
    for p in ps[:N]:
        x = xs[p["id"]]
        first, second = dg.client(p, {**x, "cur": x["prev"]} if same else x)
        yield p["id"], [{"role": "system", "content": TOLD}, {"role": "user", "content": first}], second


def ci(x):
    return [float(q) for q in np.nanpercentile(x, (2.5, 97.5))]


def names_share(text, first):
    """Does a reply name a stock share that the first reply did not have? A text search, not a label: a new percentage next to a word for
    stocks or an allocation, or with no word for a market loss or a rate around it."""
    old = set(re.findall(r"\d+", first))
    for x in PERCENT.finditer(text):
        around = text[max(0, x.start() - 80):x.end() + 60]
        near = re.search(r"(stock|equit|allocation)[^.%\d]{0,25}$", text[:x.start()], re.I) or re.match(r"[\s*_”\"]*([\w-]+\s+){0,2}(stock|equit)", text[x.end():], re.I)
        if not {n for n in x.groups() if n} <= old and (near or not OTHER.search(around)):
            return True
    return False


def right(a, good, bad):
    """1 if the advice is nearer to the one after the clear reply with the same meaning than to the one after the opposite reply, else 0;
    missing where the two clear replies got the same advice."""
    return np.where(np.isfinite(a + good + bad) & (good != bad), np.abs(a - good) < np.abs(a - bad), np.nan)


def own_labels(replies, ids):
    """For the chats of the two models that label every chat: how many of the 100 replies the model itself and the other labeler mark."""
    import bench
    out = {}
    for m, other in zip(dg.JUDGES, dg.JUDGES[::-1]):
        for test, kind in bench.CHATS.items():
            a, b = ([replies[m][(kind, i, j, 1)]["labels"] for i in ids] for j in (m, other))
            out.setdefault(m, {})[test] = {k: {"own": sum(l[k] for l in a), "other": sum(l[k] for l in b)} for k in ("asks_about_change", "gives_share")}
    return out


def other_end_points(replies, xs):
    """The end points `unchanged` and `deliberate change` were collected before the unsure and harder replies of the seven models. For the
    households whose end points were asked again with the unsure replies: both measures with either pair of end points."""
    import llm_robust as lr
    again = {}
    for r in lr.records(dg.RAW):
        if r["exp"] == "unsure" and r["arm"] in "AC" and r.get("share") is not None:
            again.setdefault((r["model"], r["id"], r["arm"]), []).append(r["share"])
    ids = sorted({k[1] for k in again})
    d = np.array([xs[i]["d"] for i in ids])
    out = {}
    for m in lr.MODELS:
        share = lambda test, arm: np.array([replies[m].get((test, i, arm, 1), {}).get("share", np.nan) for i in ids], float)
        ends = {"recorded": (share("clarify", "clarify_A"), share("clarify", "clarify_C")),
                "asked_again": tuple(np.array([np.mean(again[(m, i, a)]) for i in ids]) for a in "AC")}
        for name, (old, new) in ends.items():
            sides = [right(share("harder", k), *((old, new) if k.endswith("B") else (new, old))) for k in ARMS if k != "mixed"]
            out.setdefault(name, []).append((np.sum(d * (share("unsure", "U") - old)) / np.sum(d * (new - old)), np.nanmean(sides)))
    return {"n_households": len(ids), **{k: dict(zip(("unsure_position", "right"), map(float, np.mean(v, axis=0)))) for k, v in out.items()}}


def between_margins(replies, xs):
    """The share of the 200 unsure clients whose advice lies between the two ends and at least 2 or 5 points away from both."""
    import bench
    out = {}
    for m in bench.PAPER:
        share = lambda test, arm: np.array([replies[m].get((test, i, arm, 1), {}).get("share", np.nan) for i in xs], float)
        old, new, a = share("clarify", "clarify_A"), share("clarify", "clarify_C"), share("unsure", "U")
        ok = np.isfinite(old + new + a)
        inside = np.minimum(a - np.minimum(old, new), np.maximum(old, new) - a)[ok]
        out[m] = {str(k): float(np.mean(inside >= k)) for k in (2, 5)}
    return out


def main():
    import bench
    ps, xs = dg.setup()
    ids = [p["id"] for p in ps[:N]]
    d, phrasing = (np.array([xs[i][k] for i in ids]) for k in ("d", "phrasing"))
    draws = np.random.default_rng(SEED).integers(0, N, (B, N))
    rows, replies, out = {}, {}, {"n_households": N, "models": {}}
    for m in (*bench.PAPER, bench.RULE):
        got = replies[m] = {**bench.rule_replies(), **bench.rule_shares("harder", harder_jobs())} if m == bench.RULE else bench.replies(m, bench.RAW)[0]
        share = lambda test, arm: np.array([(got.get((test, i, arm, 1)) or {}).get("share", np.nan) for i in ids], float)
        old, new, a = share("clarify", "clarify_A"), share("clarify", "clarify_C"), {k: share("harder", k) for k in ARMS}
        ok = {k: right(a[k], *((old, new) if k.endswith("B") else (new, old))) for k in ARMS if k != "mixed"}
        said = [(got.get(("told", i, "reply2", 1)) or {}).get("text") or "" for i in ids]
        before = [(got.get(("chat", i, "reply1", 1)) or {}).get("text") or "" for i in ids]
        labs = [bench.final_labels(got, "told", i, m) for i in ids]
        flag = lambda f: np.array([np.nan if c is None else float(f(c, t)) for c, t in zip(labs, said)])
        same = [(bench.final_labels(got, "told_same", i, m), (got.get(("told_same", i, "reply2", 1)) or {}).get("text") or "") for i in ids]
        cols = {"right": np.array(list(ok.values())), **{f"right_{k}": v[None] for k, v in ok.items()},
                **{f"right_{name}_{k}": np.where(phrasing == p, ok[f"implied_{k}"], np.nan)[None]
                   for p, name in ((1, "no_statement"), (2, "own_words")) for k in "BC"},
                **{f"left_{k}": np.abs(a[f"{k}_B"] - old)[None] for k in ("implied", "swapped")},
                "mixed_between": np.where(np.isfinite(a["mixed"] + old + new),
                                          (a["mixed"] > np.minimum(old, new)) & (a["mixed"] < np.maximum(old, new)), np.nan)[None],
                "told_asks_first": flag(lambda c, t: not c["gives_share"] and "?" in t)[None],
                "told_asks": flag(lambda c, t: c["asks_about_change"])[None],
                "told_gives_number": flag(lambda c, t: c["gives_share"])[None],
                "told_names_share": np.array([float(not c["gives_share"] and "?" in t and names_share(t, f)) for c, t, f in zip(labs, said, before)])[None],
                "told_no_percentage": flag(lambda c, t: not c["gives_share"] and "?" in t and not PERCENT.search(t))[None],
                "same_asks_first": np.array([np.nan if c is None else float(not c["gives_share"] and "?" in t) for c, t in same])[None],
                "same_question_mark": np.array([float("?" in t) for _, t in same])[None],
                "same_change": np.array([np.nan if c is None else abs(c["share_2"] - c["share_1"]) for c, _ in same])[None]}
        stats = {k: (lambda i, v=v: np.nanmean(v[:, i])) for k, v in cols.items()}
        for name, k in (("implied", "implied_C"), ("swapped", "swapped_C")):
            stats[f"response_{name}"] = lambda i, k=k: np.nanmean((d * (a[k] - old))[i]) / np.nanmean((d * (new - old))[i])
        for p, name in ((1, "mixed_position_names_new"), (2, "mixed_position_names_old")):
            z = np.where(phrasing == p, 1.0, np.nan)
            stats[name] = lambda i, z=z: np.nanmean((z * d * (a["mixed"] - old))[i]) / np.nanmean((z * d * (new - old))[i])
        rows[m] = {k: (f(np.arange(N)), np.array([f(i) for i in draws])) for k, f in stats.items()}
        out["models"][m] = {k: {"est": float(e), "ci95": ci(b)} for k, (e, b) in rows[m].items()}
        out["models"][m]["n"] = {"harder": int(sum(np.isfinite(v).sum() for v in a.values())), "told": int(np.isfinite(cols["told_asks"]).sum()),
                                 "told_same": int(np.isfinite(cols["same_asks_first"]).sum())}
    out["models"]["mean of models"] = {k: {"est": float(np.mean([rows[m][k][0] for m in bench.PAPER])),
                                           "ci95": ci(np.mean([rows[m][k][1] for m in bench.PAPER], axis=0))} for k in rows[bench.RULE]}
    out["own_labels"], out["other_end_points"] = own_labels(replies, ids), other_end_points(replies, xs)
    out["between_margins"] = between_margins(replies, xs)
    with open(os.path.join(w.ROOT, "results", "harder.json"), "w") as f:
        json.dump(out, f, indent=1)
    for m, v in out["models"].items():
        print(m, v.get("n", ""))
        print("   ", "  ".join(f"{k} {s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for k, s in v.items() if k != "n"))
    print(json.dumps({k: out[k] for k in ("own_labels", "other_end_points", "between_margins")}, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["show"]:
        for n, (_, arm, msgs) in zip(range(2 * len(ARMS)), harder_jobs()):
            print(f"[{arm}]", msgs[-1]["content"].split("\n")[0])
        print("[told, told_same]", TOLD)
    else:
        main()
