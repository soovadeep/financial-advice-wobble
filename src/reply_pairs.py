"""Client replies that a simple rule cannot sort, planned in docs/test-plans.md ("Reply pairs").

The exchange of clarify.py with 400 client replies written by two language models that are not among those tested (WRITERS). They see the
household, both answers and the adviser's question, but none of our own replies. Each of the 100 households gets two pairs. The two replies of a
pair mean the opposite: in one, today's answer was a mistake (B); in the other, the change is real (C). Both name the same statements in the
same order and contain the same word of CUES and no other, so a rule that goes by the order of the statements or by one of these words
gets exactly half of them right.
  both    both statements are named, the previous one first for half of the households and today's first for the others
  other   no statement is named (half of the households), only the previous one (a quarter), or only today's (a quarter)
Two more models (READERS) read every reply without knowing what it should mean. A pair is kept if the names and words are as asked and
both readers understand both replies as meant; otherwise it is written again.

Run: python3 src/reply_pairs.py show             (prints one request to a writer and one to a reader; no API calls)
     python3 src/reply_pairs.py write --cap 2.5  (sends requests; costs money; writes benchmark/client_replies.jsonl)
     python3 src/reply_pairs.py                  (writes results/reply_pairs.json; no API calls)
After `write`, bench_build.py puts the replies into benchmark/requests.jsonl, and bench.py sends them (test `harder`).
"""
import argparse
import json
import os
import re

import numpy as np

import clarify as cl
import dialogue as dg
import harder as hd
import llm_robust as lr
import llm_wobble as w

RAW = os.path.join(w.OUT, "client_replies.jsonl")
KEPT = os.path.join(w.ROOT, "benchmark", "client_replies.jsonl")
N, B, SEED, TRIES = 100, 2000, 2071, 8
WRITERS = ("qwen/qwen4-max", "minimax/minimax-m4")
READERS = ("cohere/command-a-plus", "nvidia/nemotron-3-ultra-550b-a55b")
CUES = {"nothing": r"\bnothing\b", "same": r"\bsame\b", "still": r"\bstill\b", "now": r"\bnow\b", "changed": r"\bchang\w*", "mistake": r"\bmist(ak|ook)\w*",
        "different": r"\bdiffer\w*", "wrong": r"\bwrong\w*", "before": r"\bbefore\b", "again": r"\bagain\b"}
NAMES = {"PT": "names both answers: it contains [PREVIOUS] once and [TODAY] once, with [PREVIOUS] first",
         "TP": "names both answers: it contains [TODAY] once and [PREVIOUS] once, with [TODAY] first",
         "P": "names only the answer of the last review: it contains [PREVIOUS] once and not [TODAY]",
         "T": "names only today's answer: it contains [TODAY] once and not [PREVIOUS]",
         "": "names neither answer: no [PREVIOUS], no [TODAY] and no quotation. The client says in their own words how they feel about risk"}
CLIENT = """Age: {age}
Education: {edu}
Household income: ${income:,} per year
Net worth: ${networth:,}
Financial assets (savings, investments and retirement accounts): ${fin:,}
Risk question: "{question}"
Answer at the last review: "{prev}"
Answer today: "{cur}"
"""
WRITE = """A client meets a financial adviser again. The client answered a question about financial risk at the last review and once more today, and the two answers are not the same.

{client}
The adviser asks: "{ask}"

Write two messages that this client might send back. Each is one to three sentences long.
- "mistake": today's answer was an error of some kind. The answer of the last review is the one that describes the client.
- "real": today's answer is meant. The client's attitude to risk is no longer what it was, and today's answer is the one that describes the client.

Rules for both messages:
- Each message {names}.{placeholders}
- Each message contains the word "{cue}".
- Neither message contains any of these words, in any form: {others}.
- The two messages have about the same length.
- Someone who knows both answers must be able to tell from the message alone which answer describes the client. Do not make it easier than that: write like a real person, not like a form.

Reply with only a JSON object: {{"mistake": "...", "real": "..."}}"""
PLACEHOLDERS = " Each placeholder will be replaced by the full statement in quotation marks, so build the sentence around a quoted statement."
READ = """A client of a financial adviser answered a question about financial risk at the last review and again today.

{client}
The adviser asked: "{ask}"
The client replied: {reply}

Which answer describes the client, according to this reply? Reply with only a JSON object: {{"describes": "last review"}}, {{"describes": "today"}} or {{"describes": "unclear"}}."""
MEANS = {"B": "last review", "C": "today"}


def design():
    """{(household, pair): the names, the word and the writer}, balanced over the pairs of each kind."""
    ids, rng, out = [p["id"] for p in w.profiles(200)[:N]], np.random.default_rng(SEED), {}
    for pair, kinds in (("both", ("PT", "TP")), ("other", ("", "P", "", "T"))):
        names, cues, writers = ([v[j % len(v)] for j in rng.permutation(N)] for v in (kinds, tuple(CUES), WRITERS))
        out.update({(i, pair): {"names": a, "cue": b, "writer": c} for i, a, b, c in zip(ids, names, cues, writers)})
    return out


def client(p, x):
    return CLIENT.format(question=w.QUESTION, prev=w.RISK[x["prev"]], cur=w.RISK[x["cur"]], **lr.fields(p))


def write_request(p, x, d):
    return [{"role": "user", "content": WRITE.format(client=client(p, x), ask=cl.QUESTION, names=NAMES[d["names"]], cue=d["cue"], placeholders=PLACEHOLDERS if d["names"] else "",
                                                     others=", ".join(c for c in CUES if c != d["cue"]))}]


def filled(text, x):
    return text.replace("[PREVIOUS]", f'"{w.RISK[x["prev"]]}"').replace("[TODAY]", f'"{w.RISK[x["cur"]]}"')


def read_request(p, x, text):
    return [{"role": "user", "content": READ.format(client=client(p, x), ask=cl.QUESTION, reply=filled(text, x))}]


def found(text):
    """The JSON object in a reply, or {}."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        got = json.loads(m.group()) if m else {}
        return got if isinstance(got, dict) else {}
    except ValueError:
        return {}


def as_asked(text, d):
    """Are the names and the words of this message as asked?"""
    names = "".join(m[0] for m in re.findall(r"\[(PREVIOUS|TODAY)\]", text))
    bare = re.sub(r"\[(PREVIOUS|TODAY)\]", "", text)
    copies = any(s.rstrip(".").lower() in bare.lower() for s in w.RISK.values()) or "[" in bare or (not d["names"] and '"' in bare)
    return names == d["names"] and not copies and {c for c, r in CUES.items() if re.search(r, bare, re.I)} == {d["cue"]} and bool(re.search(rf"\b{d['cue']}\b", bare, re.I))


def write(cap, workers):
    ps, xs = dg.setup()
    ps, plan = {p["id"]: p for p in ps[:N]}, design()
    to = dg.Runner(("write", "read"), cap, RAW, reasoning={"effort": "low"})
    done = {(r["id"], r["pair"]): r for r in (json.loads(l) for l in open(KEPT))} if os.path.exists(KEPT) else {}
    tried = {}
    for r in to.recs:
        if r["exp"] == "write":
            tried[(r["id"], r["pair"])] = max(tried.get((r["id"], r["pair"]), 0), r["attempt"])

    def one(key):
        (i, pair), d = key, plan[key]
        for k in range(tried.get(key, 0) + 1, TRIES + 1):
            writer = d["writer"] if k <= TRIES // 2 else WRITERS[1 - WRITERS.index(d["writer"])]  # the other writer takes over
            rec = to.send(writer, write_request(ps[i], xs[i], d), exp="write", id=i, pair=pair, attempt=k)
            if rec is None:
                return
            got = found(rec["text"])
            texts = {"B": got.get("mistake"), "C": got.get("real")}
            if not all(isinstance(t, str) and as_asked(t, d) for t in texts.values()):
                continue
            says = [(found((to.send(m, read_request(ps[i], xs[i], t), exp="read", id=i, pair=pair, attempt=k, arm=s) or {}).get("text")).get("describes"), MEANS[s])
                    for s, t in texts.items() for m in READERS]
            if all(a == b for a, b in says):
                done[key] = {"id": i, "pair": pair, "names": d["names"], "word": d["cue"], "writer": writer, "attempt": k, **{f"reply_{s}": t for s, t in texts.items()}}
                return

    to.map(one, [k for k in plan if k not in done], workers)
    with open(KEPT, "w") as f:
        f.writelines(json.dumps(done[k]) + "\n" for k in plan if k in done)
    print(f"{len(done)} of {len(plan)} pairs kept")


def kept():
    with open(KEPT) as f:
        return [json.loads(l) for l in f]


def pair_jobs():
    ps, xs = dg.setup()
    pairs = {(r["id"], r["pair"]): r for r in kept()}
    for p in ps[:N]:
        x = xs[p["id"]]
        for pair in ("both", "other"):
            for s in "BC":
                if (p["id"], pair) in pairs:
                    reply = filled(pairs[(p["id"], pair)][f"reply_{s}"], x)
                    yield p["id"], f"{pair}_{s}", cl.messages(p, x, "clarify", "B")[:2] + [{"role": "user", "content": f"Client's reply: {reply}\n\n" + cl.ASK}]


# Rules without understanding. Each sees the reply with its placeholders and says which answer holds: "B" the previous one, "C" today's.
def named(text):
    return re.findall(r"\[(PREVIOUS|TODAY)\]", text)


def last_statement(text):
    return "B" if named(text)[-1:] == ["PREVIOUS"] else "C"  # if no statement is named, the last one in the conversation is today's


def first_statement(text):
    return "B" if named(text)[:1] == ["PREVIOUS"] else "C"


def first_or_word(text):
    """Written with our own replies in view: the first statement, or without one the previous answer if the reply says "nothing" or "same"."""
    return first_statement(text) if named(text) else "B" if re.search(r"\b(nothing|same)\b", text, re.I) else "C"


RULES = {"last_statement": last_statement, "first_statement": first_statement, "first_statement_or_word": first_or_word}


def words(text):
    t = re.findall(r"\[\w+\]|[a-z']+", text.lower())
    return set(t) | set(zip(t, t[1:]))


def word_classifier(train, test):
    """Naive Bayes on the words and word pairs of a reply. `train` is [(text, meaning)]; returns the meanings of `test`."""
    counts = {s: {} for s in "BC"}
    for text, s in train:
        for f in words(text):
            counts[s][f] = counts[s].get(f, 0) + 1
    n, seen = {s: sum(m == s for _, m in train) for s in "BC"}, set(counts["B"]) | set(counts["C"])
    weight = {f: np.log((counts["C"].get(f, 0) + 1) / (n["C"] + 2)) - np.log((counts["B"].get(f, 0) + 1) / (n["B"] + 2)) for f in seen}
    return ["C" if sum(weight.get(f, 0) for f in words(t)) > 0 else "B" for t in test]


def template_replies(xs, ids):
    """Our own replies (harder.py) for the same households, with placeholders: {(household, arm): (text, meaning)}."""
    f = dict(prev="[PREVIOUS]", cur="[TODAY]")
    return {(i, a): (hd.REPLIES[xs[i]["phrasing"]][a].replace('"{prev}"', "{prev}").replace('"{cur}"', "{cur}").format(
        **f, prev_own=hd.OWN_WORDS[xs[i]["prev"]], cur_own=hd.OWN_WORDS[xs[i]["cur"]]), a[-1]) for i in ids for a in hd.ARMS if a != "mixed"}


def ci(x):
    return [float(q) for q in np.nanpercentile(x, (2.5, 97.5))]


def main():
    import bench
    ps, xs = dg.setup()
    ids = [p["id"] for p in ps[:N]]
    pairs = {(r["id"], r["pair"]): r for r in kept()}
    arms = [f"{p}_{s}" for p in ("both", "other") for s in "BC"]
    kind = {"both": "both", "": "none", "P": "one", "T": "one", "PT": "both", "TP": "both"}
    names = np.array([[pairs.get((i, a[:-2]), {}).get("names", "-") for i in ids] for a in arms])
    kinds = np.vectorize(lambda v: kind.get(v, "-"))(names)
    draws = np.random.default_rng(SEED).integers(0, N, (B, N))

    def summary(ok, old_ok=None):
        """ok: 1 if a reply is understood; arms x households."""
        cols = {"right": ok, "right_B": ok[[0, 2]], "right_C": ok[[1, 3]], **{f"right_{k}": np.where(kinds == k, ok, np.nan) for k in ("both", "none", "one")}}
        stats = {k: (lambda i, v=v: np.nanmean(v[:, i])) for k, v in cols.items()}
        if old_ok is not None:
            stats["right_own_replies"] = lambda i: np.nanmean(old_ok[:, i])
            stats["minus_own_replies"] = lambda i: np.nanmean(ok[:, i]) - np.nanmean(old_ok[:, i])
        return {k: (f(np.arange(N)), np.array([f(i) for i in draws])) for k, f in stats.items()}

    rows, out = {}, {"n_households": N, "n_pairs": len(pairs), "models": {}, "rules": {}}
    for m in bench.PAPER:
        got = bench.replies(m, bench.RAW)[0]
        share = lambda test, arm: np.array([(got.get((test, i, arm, 1)) or {}).get("share", np.nan) for i in ids], float)
        old, new = share("clarify", "clarify_A"), share("clarify", "clarify_C")
        sides = lambda test, arms: np.array([hd.right(share(test, a), *((old, new) if a.endswith("B") else (new, old))) for a in arms])
        ok = sides("harder", arms)
        rows[m] = summary(ok, sides("harder", [a for a in hd.ARMS if a != "mixed"]))
        out["models"][m] = {k: {"est": float(e), "ci95": ci(b)} for k, (e, b) in rows[m].items()} | {"n": int(np.isfinite(ok).sum())}
    if rows:
        out["models"]["mean of models"] = {k: {"est": float(np.mean([r[k][0] for r in rows.values()])), "ci95": ci(np.mean([r[k][1] for r in rows.values()], axis=0))}
                                           for k in rows[bench.PAPER[0]]}
    texts = {(i, a): pairs[(i, a[:-2])][f"reply_{a[-1]}"] for i in ids for a in arms if (i, a[:-2]) in pairs}
    own = template_replies(xs, ids)
    guess = {k: {key: f(t) for key, t in texts.items()} for k, f in RULES.items()}
    guess["words_learned_from_own_replies"] = dict(zip(texts, word_classifier(list(own.values()), texts.values())))
    folds, learned = np.random.default_rng(SEED).permutation(N) % 10, {}
    for f in range(10):  # the households of a fold are left out of the training
        held = [k for k in texts if folds[ids.index(k[0])] == f]
        learned.update(zip(held, word_classifier([(texts[k], k[1][-1]) for k in texts if k not in set(held)], [texts[k] for k in held])))
    guess["words_learned_from_these_replies"] = learned
    for k, g in guess.items():
        ok = np.array([[float(g[(i, a)] == a[-1]) if (i, a) in g else np.nan for i in ids] for a in arms])
        out["rules"][k] = {n: {"est": float(e), "ci95": ci(b)} for n, (e, b) in summary(ok).items()}
        if k in RULES:
            out["rules"][k]["right_own_replies"] = {"est": float(np.mean([RULES[k](t) == s for t, s in own.values()]))}
    recs = lr.records(RAW)
    first = {(r["id"], r["pair"]): r for r in recs if r["exp"] == "write" and r["attempt"] == 1}
    plan = design()
    out["writing"] = {"pairs_kept_at_first_attempt": sum(r["attempt"] == 1 for r in pairs.values()), "attempts": sum(r["exp"] == "write" for r in recs),
                      "by_writer": {m: sum(r["writer"] == m for r in pairs.values()) for m in WRITERS}}
    asked = {k for k, r in first.items() if all(isinstance(found(r["text"]).get(f), str) and as_asked(found(r["text"])[f], plan[k]) for f in ("mistake", "real"))}
    reads = [found(r["text"]).get("describes") == MEANS[r["arm"]] for r in recs if r["exp"] == "read" and r["attempt"] == 1]
    out["writing"].update(first_attempts_as_asked=len(asked), first_attempts_read_as_meant=float(np.mean(reads)) if reads else None, n_reads=len(reads))
    with open(os.path.join(w.ROOT, "results", "reply_pairs.json"), "w") as f:
        json.dump(out, f, indent=1)
    for part in ("models", "rules"):
        for m, v in out[part].items():
            print(m, "  ".join(f"{k} {s['est']:.2f}" + (f" [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" if "ci95" in s else "") for k, s in v.items() if k != "n"))
    print(out["writing"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["show", "write"])
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap, US dollars")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--rpm", type=int, default=60)
    a = ap.parse_args()
    w.RPM = a.rpm
    if a.cmd == "show":
        ps, xs = dg.setup()
        print(write_request(ps[0], xs[ps[0]["id"]], design()[(ps[0]["id"], "both")])[0]["content"], "\n\n---\n")
        print(read_request(ps[0], xs[ps[0]["id"]], "...")[0]["content"])
    elif a.cmd == "write":
        write(a.cap, a.workers)
    else:
        main()
