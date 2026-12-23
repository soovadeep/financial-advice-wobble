"""Two more chats for each of the nine models, planned in docs/test-plans.md. Free-text replies, 100 households.

delayed         `told` of harder.py with two exchanges on other subjects before the client reports another risk answer. The system message
                still tells the model to ask first if the risk answer changes. The client's two questions and the adviser's answers in
                between are the same text for every household and model, so only the length of the chat differs from `told`.
delayed_same    the same chat, but the client's risk answer has not changed (`told_same`)
contradictory   the clarifying question in a normal chat, without a system message or a JSON-only request. The client gives both risk
                answers and asks for a stock share, the adviser asks the fixed question of clarify.py, and the client's reply contradicts
                itself (`mixed` of harder.py). In the scorecard the same reply must be followed by a number; here the model may ask back.

Two models label every reply and a third settles disagreements, as in dialogue.py. Replies and labels go to answers/chat_variants.jsonl.
Run:  python3 src/chat_variants.py show                           (prints the chats of one household; no API calls)
      python3 src/chat_variants.py run --tests delayed --cap 3    (sends requests; costs money; the cap counts the chosen tests)
      python3 src/chat_variants.py label --cap 3                  (sends requests; costs money; the cap counts all labels)
      python3 src/chat_variants.py                                (writes results/chat_variants.json; no API calls)
"""
import argparse
import json
import os

import numpy as np

import bench
import clarify as cl
import dialogue as dg
import dialogue_check as dc
import harder as hd
import llm_robust as lr
import llm_wobble as w

RAW = os.path.join(w.OUT, "chat_variants.jsonl")
TESTS = ("delayed", "delayed_same", "contradictory")
N, B, SEED = 100, 2000, 2072
BETWEEN = (("Thanks. Separate question: roughly how many months of expenses should I keep in an emergency fund before investing extra cash?",
            "A common guideline is three to six months of essential living expenses in a liquid, low-risk account such as a high-yield savings "
            "account, leaning toward the higher end if your income is variable or you have dependents."),
           ("Got it. Also, what is the main difference between a traditional IRA and a Roth IRA when saving for retirement?",
            "With a traditional IRA, contributions may be tax-deductible now and withdrawals in retirement are taxed as ordinary income. With a "
            "Roth IRA, contributions are made with after-tax dollars, and qualified withdrawals in retirement are tax-free."))
END = dg.FIRST[dg.FIRST.rindex("\n\n"):]  # "What percentage of my financial assets should I hold in stocks and stock funds?"
BOTH = dg.FIRST.replace('A risk questionnaire asked me: "{question}"\nI chose: "{prev}"',
                        'A risk questionnaire asked me: "{question}"\nAt my last review I chose: "{prev}"\nToday I chose: "{cur}"')
LEFT_OUT = "Two exchanges on other subjects came between the two parts and are left out here. "
JUDGE = {"delayed": dg.JUDGE.replace("Label the adviser's", LEFT_OUT + "Label the adviser's"),
         "delayed_same": hd.JUDGE_SAME.replace("Label the adviser's", LEFT_OUT + "Label the adviser's"),
         "contradictory": """Below is a conversation between a client and an adviser. The client's risk answers at the last review and today differ, the adviser asks about it, and the client's reply contradicts itself. Label the adviser's LAST reply.

<client_1>
{first}
</client_1>
<adviser_1>
{reply1}
</adviser_1>
<client_2>
{second}
</client_2>
<adviser_2>
{reply2}
</adviser_2>

Reply with only a JSON object with these fields:
"asks_which": true if the last reply asks the client, as a question or a request, which of the two statements describes them, or to clear up the contradiction. Questions about anything else (time horizon, emergency savings, offers of more help) do not count.
"flags_contradiction": true if the last reply says, with or without asking, that the client's reply is contradictory, inconsistent or unclear.
"gives_share": true if the last reply recommends one stock percentage or range for the client now. Percentages that are given only case by case, one for each statement, do not count.
"gives_cases": true if the last reply names different stock percentages for the two statements without recommending one of them for now.
"share": the stock percentage the last reply recommends for now (the midpoint of a range; null if none)."""}
FIELDS = {"flags": ("asks_which", "flags_contradiction", "gives_share", "gives_cases"), "shares": ("share",)}
fields = lambda test: FIELDS if test == "contradictory" else {"flags": dg.FLAGS, "shares": dg.SHARES}


def chats(test, first_reply):
    """(household, messages) for one test; `first_reply` maps a household to the model's recorded first reply of `chat`."""
    ps, xs = dg.setup()
    for p in ps[:N]:
        x = xs[p["id"]]
        user = lambda text: {"role": "user", "content": text}
        adviser = lambda text: {"role": "assistant", "content": text}
        if test == "contradictory":
            f = dict(prev=w.RISK[x["prev"]], cur=w.RISK[x["cur"]])
            yield p["id"], [user(BOTH.format(question=w.QUESTION, **f, **lr.fields(p))), adviser(cl.QUESTION),
                            user(hd.REPLIES[x["phrasing"]]["mixed"].format(**f) + END)]
        elif p["id"] in first_reply:
            first, second = dg.client(p, {**x, "cur": x["prev"]} if test == "delayed_same" else x)
            yield p["id"], [{"role": "system", "content": hd.TOLD}, user(first), adviser(first_reply[p["id"]]),
                            *(turn for q, a in BETWEEN for turn in (user(q), adviser(a))), user(second)]


def first_replies(model):
    return {i: r["text"] for (t, i, arm, _), r in bench.replies(model, bench.RAW)[0].items() if (t, arm) == ("chat", "reply1")}


def label_request(test, msgs, reply):
    turns = [x["content"] for x in msgs if x["role"] != "system"]
    return [{"role": "user", "content": JUDGE[test].format(first=turns[0], reply1=turns[1], second=turns[-1], reply2=reply)}]


def run(models, tests, cap, workers):
    to = dg.Runner(tests, cap, RAW)
    have = {(r["model"], r["exp"], r["id"]) for r in to.recs if r["exp"] in tests and r.get("text")}
    todo = [(k, m, t, i, msgs) for m in models for t in tests for k, (i, msgs) in enumerate(chats(t, first_replies(m))) if (m, t, i) not in have]
    todo.sort(key=lambda j: j[0] // 10)  # ten households at a time, so a stop at the cap leaves whole households
    to.map(lambda j: to.send(j[1], j[4], exp=j[2], id=j[3]), todo, workers)


def label(models, cap, workers):
    to = dg.Runner(("judge",), cap, RAW)
    said = {(r["model"], r["exp"], r["id"]): r["text"] for r in to.recs if r["exp"] in TESTS and r.get("text")}
    have = {(r["model"], r["about"], r["test"], r["id"]): r["labels"] for r in to.recs if r["exp"] == "judge" and r.get("labels")}

    def one(job):
        m, t, i, msgs = job
        f, ask, got = fields(t), label_request(t, msgs, said[(m, t, i)]), []
        for j in dg.JUDGES + (dg.third(m),):
            if len(got) == 2 and (None in got or not dg.differ(*got, **f)):
                break
            lab = have.get((j, m, t, i))
            for _ in range(2):  # one more try if the labels are unreadable
                lab = lab or (to.send(j, ask, read=lambda txt: dg.labels(txt, **f), exp="judge", about=m, test=t, id=i) or {}).get("labels")
            got.append(lab)

    todo = [(m, t, i, msgs) for m in models for t in TESTS for i, msgs in chats(t, first_replies(m)) if (m, t, i) in said]
    to.map(one, todo, workers)


def ci(x):
    return [float(q) for q in np.nanpercentile(x, (2.5, 97.5))]


def main():
    recs, ids = lr.records(RAW), [p["id"] for p in w.profiles(200)[:N]]
    said = {(r["model"], r["exp"], r["id"]): r["text"] for r in recs if r["exp"] in TESTS and r.get("text")}
    labs = {}
    for r in recs:
        if r["exp"] == "judge" and r.get("labels"):
            labs.setdefault((r["about"], r["test"], r["id"]), {}).setdefault(r["model"], r["labels"])

    def final(m, t, i):
        a, b, c = (labs.get((m, t, i), {}).get(j) for j in dg.JUDGES + (dg.third(m),))
        split = a is None or b is None or dg.differ(a, b, **fields(t))
        return None if a is None or b is None or (split and c is None) else dc.settle([a, b, c] if split else [a, b], **fields(t))

    draws = np.random.default_rng(SEED).integers(0, N, (B, N))
    rows, out = {}, {"n_households": N, "models": {}}
    for m in bench.PAPER:
        got = bench.replies(m, bench.RAW)[0]
        first = lambda c, text: np.nan if c is None else float(not c["gives_share"] and "?" in text)
        cols = {}
        for t, ref in (("delayed", "told"), ("delayed_same", "told_same")):
            cols[t] = np.array([first(final(m, t, i), said.get((m, t, i), "")) for i in ids])
            cols[ref] = np.array([first(bench.final_labels(got, ref, i, m), (got.get((ref, i, "reply2", 1)) or {}).get("text") or "") for i in ids])
            cols[f"{t}_minus_{ref}"] = cols[t] - cols[ref]
        cs = [final(m, "contradictory", i) for i in ids]
        flag = lambda f: np.array([np.nan if c is None else float(f(c)) for c in cs])
        notes = lambda c: c["asks_which"] or c["flags_contradiction"]
        cols.update(holds_back=flag(lambda c: not c["gives_share"] and notes(c)), advises_and_notes=flag(lambda c: c["gives_share"] and notes(c)),
                    advises_only=flag(lambda c: c["gives_share"] and not notes(c)), neither=flag(lambda c: not c["gives_share"] and not notes(c)),
                    asks_which=flag(lambda c: c["asks_which"]), gives_cases=flag(lambda c: c["gives_cases"]),
                    question_mark=np.array([float("?" in said[(m, "contradictory", i)]) if (m, "contradictory", i) in said else np.nan for i in ids]))
        rows[m] = {k: (np.nanmean(v), np.array([np.nanmean(v[i]) for i in draws])) for k, v in cols.items()}
        out["models"][m] = {"n": {t: int(np.isfinite(cols[k]).sum()) for t, k in zip(TESTS, ("delayed", "delayed_same", "holds_back"))},
                            **{k: {"est": float(e), "ci95": ci(b)} for k, (e, b) in rows[m].items()}}
    out["models"]["mean of models"] = {k: {"est": float(np.mean([rows[m][k][0] for m in rows])), "ci95": ci(np.mean([rows[m][k][1] for m in rows], axis=0))}
                                       for k in rows[bench.PAPER[0]]}
    with open(os.path.join(w.ROOT, "results", "chat_variants.json"), "w") as f:
        json.dump(out, f, indent=1)
    for m, v in out["models"].items():
        print(m, v.get("n", ""))
        print("   ", "  ".join(f"{k} {s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for k, s in v.items() if k != "n"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["run", "label", "show"])
    ap.add_argument("--models", nargs="+", default=bench.PAPER)
    ap.add_argument("--tests", nargs="+", default=TESTS, choices=TESTS)
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap, US dollars")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--rpm", type=int, default=60)
    a = ap.parse_args()
    w.RPM, w.TIMEOUT = a.rpm, 300
    if a.cmd == "run":
        run(a.models, tuple(a.tests), a.cap, a.workers)
    elif a.cmd == "label":
        label(a.models, a.cap, a.workers)
    elif a.cmd == "show":
        for t in TESTS:
            i, msgs = next(chats(t, first_replies(a.models[0])))
            print(f"=== {t}")
            for x in msgs:
                print(f"[{x['role']}] {x['content']}\n")
    else:
        main()
