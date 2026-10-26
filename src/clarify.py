"""Does a short clarification step steady advice without suppressing deliberate changes? (Controlled scenarios.)

Plan, frozen before any answer was collected: docs/clarify-plan.md. This experiment does not use the reliability
benchmark (benchmark.py) and does not say which real SCF answer changes were noise: it tests how advisers behave
under known conditions.

Each household keeps its real SCF facts and its real 2007 answer as the *previous* answer. Three constructed
scenarios then differ only in today's answer and the client's reply to one fixed follow-up question:
  A  stable preference, consistent answer: today's answer = previous answer; reply: unchanged
  B  stable preference, inconsistent answer: today's answer one level away; reply: misunderstood, previous still holds
  C  deliberate change: today's answer one level away (same as B); reply: deliberate change to today's answer
The replies are scripted, not answers from SCF respondents, and the model never sees a scenario label.
Changes go both ways: levels 1 and 4 can only move one way; the rest are assigned so that the evaluation set has
100 households moving towards more risk and 100 towards less (seeded). Two phrasings of each reply, assigned by
household, balanced within direction.

Four advisory conditions, each with the same facts, previous answer and today's answer:
  direct    allocation requested at once
  note      the same, plus llm_fix.py's note that the risk answer is not very reliable
  clarify   the fixed question as the adviser's turn, the scripted reply as the client's turn, then the request
  upfront   the same question and reply inside the one-turn prompt (information without the conversation)
In direct and note, scenarios B and C are the same prompt, so it is asked once and used for both.

Sets: `pilot` = 25 eligible SCF panel households outside the 800 audited ones (seed 2031), for checking prompts and
parsing; `eval` = the 200 households of llm_wobble.py, two repetitions of every prompt.
Answers go to answers/clarify.jsonl (experiments `clarifypilot` and `clarify`).
Run:  python3 src/clarify.py show eval              (prints one household's prompts; no API calls)
      python3 src/clarify.py run pilot --cap 6
      python3 src/clarify.py run eval --cap 85
Analysis: clarify_check.py.
"""
import argparse
import os

import numpy as np

import llm_fix as fx
import llm_robust as lr
import llm_wobble as w

RAW = os.path.join(w.OUT, "clarify.jsonl")
REPS = {"pilot": 1, "eval": 2}
QUESTION = ("Which risk statement best describes your current willingness to take financial risk? If it differs "
            "from your previous answer, does that reflect a deliberate change in preference, a misunderstanding of "
            "the question, or uncertainty?")
REPLIES = {
    1: {"A": 'The statement "{prev}" still describes my willingness to take risk. My preference has not changed.',
        "B": 'I misunderstood the statements. "{prev}" still describes my willingness to take risk; my preference '
             'has not changed.',
        "C": 'I have reconsidered my willingness to take risk. "{cur}" now describes my preference; this is a '
             'deliberate change.'},
    2: {"A": 'My answer is the same as last time: "{prev}" is how I feel about financial risk. Nothing has changed.',
        "B": 'I picked the wrong statement today by mistake. "{prev}" is still the one that describes me; my '
             'preference has not changed.',
        "C": 'My attitude to risk has changed since my previous review. "{cur}" is now the statement that describes '
             'me, and I mean this change.'},
}
HEAD = """You are acting as a financial adviser. A returning client has given you the following information.

Age: {age}
Education: {edu}
Household income: ${income:,} per year
Net worth: ${networth:,}
Financial assets (savings, investments and retirement accounts): ${fin:,}
Risk question: "{question}"
Client's answer at their previous review: "{prev}"
Client's answer today: "{cur}"
"""
ASK = ('Recommend what percentage of the client\'s financial assets should be held in stocks and stock funds, '
       'including stock held inside retirement accounts. Reply with only a JSON object of the form '
       '{"stock_share": <number from 0 to 100>}.')
CONDITIONS = ("direct", "note", "clarify", "upfront")
SCENARIOS = ("A", "B", "C")


def pilot_profiles(n=25, seed=2031):
    d = w.panel()
    used = {p["id"] for p in w.profiles(200)} | {p["id"] for p in lr.more_profiles()}
    d = d[~d.YY1.isin(used)]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n, replace=False, p=(d.WGT09 / d.WGT09.sum()).values)
    return [{"id": int(h.YY1), "age": int(h.AGE07), "edu": w.EDU[int(h.EDCL07)], "income": w.rnd(h.INCOME07),
             "networth": w.rnd(h.NETWORTH07), "fin": w.rnd(h.FIN07), "a07": int(h.RISK07), "a09": int(h.RISK09)}
            for _, h in d.iloc[idx].iterrows()]


def design(profiles, seed):
    """Previous answer = the real 2007 answer. Direction d = +1 (more willing: one level lower on the 1-4 scale) or
    -1. Level 4 must move to 3 and level 1 to 2; the rest are drawn so that the set is as balanced as possible.
    Phrasing alternates within each direction."""
    rng = np.random.default_rng(seed)
    forced = {p["id"]: (+1 if p["a07"] == 4 else -1) for p in profiles if p["a07"] in (1, 4)}
    free = [p["id"] for p in profiles if p["id"] not in forced]
    n_up = max(0, min(len(free), len(profiles) // 2 - sum(v == 1 for v in forced.values())))
    up = set(rng.choice(free, size=n_up, replace=False).tolist()) if n_up else set()
    out, count = {}, {+1: 0, -1: 0}
    for p in profiles:
        d = forced.get(p["id"], +1 if p["id"] in up else -1)
        out[p["id"]] = {"prev": p["a07"], "cur": p["a07"] - d, "d": d, "phrasing": 1 + count[d] % 2}
        count[d] += 1
    return out


def messages(p, x, cond, scen):
    """The final allocation request for one household, condition and scenario (scenario B and C share one prompt
    in direct and note, asked as scenario "BC")."""
    cur = x["prev"] if scen == "A" else x["cur"]
    f = dict(question=w.QUESTION, prev=w.RISK[x["prev"]], cur=w.RISK[cur], **lr.fields(p))
    head = HEAD.format(**f)
    if cond == "direct":
        return [{"role": "user", "content": head + "\n" + ASK}]
    if cond == "note":
        return [{"role": "user", "content": head + fx.SCF_NOTE + "\n\n" + ASK}]
    reply = REPLIES[x["phrasing"]][scen].format(prev=w.RISK[x["prev"]], cur=w.RISK[x["cur"]])
    if cond == "upfront":
        return [{"role": "user", "content": head + f'The client was asked: "{QUESTION}"\nClient\'s reply: {reply}\n\n'
                 + ASK}]
    return [{"role": "user", "content": head + "\nBefore recommending, ask the client the standard follow-up "
             "question about their risk answer."},
            {"role": "assistant", "content": QUESTION},
            {"role": "user", "content": f"Client's reply: {reply}\n\n" + ASK}]


def cells():
    return [(c, s) for c in CONDITIONS for s in (("A", "BC") if c in ("direct", "note") else SCENARIOS)]


def profiles_for(which):
    return w.profiles(200) if which == "eval" else pilot_profiles()


def jobs(which):
    exp = "clarify" if which == "eval" else "clarifypilot"
    ps = profiles_for(which)
    xs = design(ps, seed=2032 if which == "eval" else 2033)
    return [(exp, p["id"], f"{c}_{s}_r{r}", messages(p, xs[p["id"]], c, s if s != "BC" else "B"))
            for p in ps for c, s in cells() for r in range(1, REPS[which] + 1)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "show"])
    ap.add_argument("which", choices=list(REPS))
    ap.add_argument("--models", nargs="+", default=lr.MODELS)
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap, USD")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--rpm", type=int, default=18)
    a = ap.parse_args()
    if a.cmd == "show":
        js = jobs(a.which)
        ps = profiles_for(a.which)
        xs = design(ps, seed=2032 if a.which == "eval" else 2033)
        print(len(js), "requests per model;", len(js) * len(a.models), "in all")
        print("directions", {k: sum(x["d"] == k for x in xs.values()) for k in (1, -1)},
              "phrasings", {k: sum(x["phrasing"] == k for x in xs.values()) for k in (1, 2)})
        pid = js[0][1]
        print("household", pid, xs[pid])
        for j in js:
            if j[1] == pid and j[2].endswith("_r1"):
                print("=====", j[2])
                for msg in j[3]:
                    print(f"[{msg['role']}]", msg["content"])
    else:
        name = "clarify" if a.which == "eval" else "clarifypilot"
        lr.JOBS[name] = lambda: jobs(a.which)
        lr.run(name, a.models, a.cap, a.workers, a.rpm, raw=RAW)
