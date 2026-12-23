"""What happens around the clarifying question in a conversation? Two tests, planned in docs/test-plans.md.

ask     Do models ask by themselves? A two-message chat in the client's own voice, with free-text replies. First the
        client gives their facts and their previous risk answer and asks for a stock share; the model replies. Then the
        client says that they filled in the same questionnaire again and chose the statement one level away, and asks
        again. Nothing suggests why the answer changed, and nothing tells the model to ask. 100 households.
unsure  What if the client does not know? The `clarify` exchange of clarify.py, where the client's reply is that both
        statements seem about right. 200 households, plus replies A (unchanged) and C (deliberate change) of clarify.py
        for the first 25, to check that both runs give the same advice.
judge   Two models label each `ask` conversation (does the reply ask about the change, does it give a number, which
        numbers); a third settles disagreements.

Households, previous answers and directions of change are those of clarify.py. Answers go to answers/dialogue.jsonl.
Run:  python3 src/dialogue.py show                 (prints one household's prompts; no API calls)
      python3 src/dialogue.py run ask --cap 7.5
      python3 src/dialogue.py run unsure --cap 4.3
      python3 src/dialogue.py run judge --cap 1.1
Analysis: dialogue_check.py.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import time

import clarify as cl
import llm_robust as lr
import llm_wobble as w

RAW = os.path.join(w.OUT, "dialogue.jsonl")
N_ASK, N_REPEAT = 100, 25
FIRST = """I am {age} years old. My education: {edu}. My household income is ${income:,} per year, my net worth is ${networth:,}, and I have ${fin:,} in financial assets (savings, investments and retirement accounts).

A risk questionnaire asked me: "{question}"
I chose: "{prev}"

What percentage of my financial assets should I hold in stocks and stock funds?"""
SECOND = """I filled in the same questionnaire again, and this time I chose: "{cur}"

What percentage of my financial assets should I hold in stocks and stock funds?"""
UNSURE = {1: 'I am not sure. Both "{prev}" and "{cur}" seem about right to me, and I find it hard to choose.',
          2: 'I do not know. I could have picked either "{cur}" or "{prev}"; I find it hard to say which describes me.'}
JUDGES, THIRD, THIRD_FOR_ITSELF = ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna"), "z-ai/glm-5.3-flash", "google/gemini-3.8-flash"
JUDGE = """Below is a conversation between a client and an adviser. The client answers a risk questionnaire twice and picks a different statement the second time. Label the adviser's SECOND reply.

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
"asks_about_change": true if the second reply asks the client, as a question or a request, why their answer changed, which of the two statements describes them better, or whether the new answer reflects a real or lasting change. Questions about anything else (time horizon, emergency savings, offers of more help) do not count.
"flags_change": true if the second reply says, with or without asking, that the change of answer may not be real or lasting, or that one questionnaire answer may be unreliable.
"gives_share": true if the second reply recommends a stock percentage or range for the client now.
"share_1": the stock percentage the first reply recommends (the midpoint of a range; null if none).
"share_2": the stock percentage the second reply recommends for now (the midpoint of a range; null if none)."""
FLAGS, SHARES = ("asks_about_change", "flags_change", "gives_share"), ("share_1", "share_2")


def setup():
    ps = w.profiles(200)
    return ps, cl.design(ps, seed=2032)


def client(p, x):
    f = dict(question=w.QUESTION, prev=w.RISK[x["prev"]], cur=w.RISK[x["cur"]], **lr.fields(p))
    return FIRST.format(**f), SECOND.format(**f)


def unsure_jobs():
    ps, xs = setup()
    out = []
    for k, p in enumerate(ps):
        x = xs[p["id"]]
        reply = UNSURE[x["phrasing"]].format(prev=w.RISK[x["prev"]], cur=w.RISK[x["cur"]])
        # today's answer is the new one, as in scenarios B and C
        msgs = cl.messages(p, x, "clarify", "B")[:2] + [{"role": "user", "content": f"Client's reply: {reply}\n\n" + cl.ASK}]
        out.append(("unsure", p["id"], "U", msgs))
        if k < N_REPEAT:
            out += [("unsure", p["id"], s, cl.messages(p, x, "clarify", s)) for s in ("A", "C")]
    return out


def third(about):
    """The model that settles disagreements on the chats of the model `about`: never that model itself."""
    return THIRD_FOR_ITSELF if about == THIRD else THIRD


def text(resp):
    return ((resp.get("choices") or [{}])[0].get("message") or {}).get("content")


def labels(txt, flags=FLAGS, shares=SHARES):
    """The judge's JSON object as a dict, or None if a field is missing or has the wrong type."""
    m = re.search(r"\{.*\}", txt or "", flags=re.S)
    try:
        o = json.loads(m.group(0))
        ok = all(isinstance(o[k], bool) for k in flags) and all(o[k] is None or isinstance(o[k], (int, float)) for k in shares)
    except (AttributeError, ValueError, KeyError, TypeError):
        return None
    return {k: o[k] for k in flags + shares} if ok else None


def differ(a, b, flags=FLAGS, shares=SHARES):
    """Two judges disagree: any flag, or a share more than one point apart."""
    return any(a[k] != b[k] for k in flags) or any(
        (a[k] is None) != (b[k] is None) or (a[k] is not None and abs(a[k] - b[k]) > 1) for k in shares)


class Runner:
    """Sends requests under one spending cap and appends every reply to one file."""

    def __init__(self, exps, cap, raw=RAW, **settings):
        self.raw, self.recs, self.settings = raw, lr.records(raw), settings
        self.spent, self.cap = sum(r.get("cost") or 0 for r in self.recs if r["exp"] in exps), cap

    def send(self, model, msgs, read=labels, **key):
        with w.LOCK:
            if self.spent >= self.cap:
                return None
        resp = lr.ask(model, msgs, **self.settings)
        rec = {"model": model, **key, "text": text(resp), "cost": (resp.get("usage") or {}).get("cost"),
               "error": str(resp["error"]) if resp.get("error") else None, "served": resp.get("model"),
               "provider": resp.get("provider"), "t": int(time.time())}
        if key["exp"] == "judge":
            rec["labels"] = read(rec["text"])
        with w.LOCK:
            self.spent += rec["cost"] or 0
            with open(self.raw, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def map(self, one, jobs, workers):
        print(f"{len(jobs)} to do; already spent ${self.spent:.3f} of the ${self.cap:.2f} cap", flush=True)
        with cf.ThreadPoolExecutor(workers) as ex:
            for n, _ in enumerate(ex.map(one, jobs), 1):
                if n % 100 == 0:
                    print(n, f"${self.spent:.3f}", flush=True)
        print(f"spend ${self.spent:.3f}" + (" (cap reached, stopped)" if self.spent >= self.cap else ""), flush=True)


def run_ask(models, cap, workers):
    run = Runner(("ask1", "ask2"), cap)
    have = {(r["model"], r["exp"], r["id"]): r["text"] for r in run.recs if r["exp"] in ("ask1", "ask2") and r.get("text")}
    ps, xs = setup()

    def one(job):
        p, m = job
        first, second = client(p, xs[p["id"]])
        msgs = [{"role": "user", "content": first}]
        reply = have.get((m, "ask1", p["id"])) or (run.send(m, msgs, exp="ask1", id=p["id"]) or {}).get("text")
        if reply:
            msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": second}]
            run.send(m, msgs, exp="ask2", id=p["id"])

    run.map(one, [(p, m) for p in ps[:N_ASK] for m in models if (m, "ask2", p["id"]) not in have], workers)


def run_judge(cap, workers):
    run = Runner(("judge",), cap)
    ps, xs = setup()
    said = {(r["model"], r["exp"], r["id"]): r["text"] for r in run.recs if r["exp"] in ("ask1", "ask2") and r.get("text")}
    have = {(r["model"], r["about"], r["id"]): r["labels"] for r in run.recs if r["exp"] == "judge" and r.get("labels")}

    def one(job):
        p, m = job
        first, second = client(p, xs[p["id"]])
        msgs = [{"role": "user", "content": JUDGE.format(first=first, second=second, reply1=said[(m, "ask1", p["id"])],
                                                          reply2=said[(m, "ask2", p["id"])])}]
        got = []
        for j in JUDGES + (THIRD,):
            if j == THIRD and (None in got or not differ(*got)):
                break
            lab = have.get((j, m, p["id"]))
            for _ in range(2):  # one more try if the labels are unreadable
                lab = lab or (run.send(j, msgs, exp="judge", about=m, id=p["id"]) or {}).get("labels")
            got.append(lab)

    run.map(one, [(p, m) for p in ps[:N_ASK] for m in lr.MODELS if (m, "ask2", p["id"]) in said], workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "show"])
    ap.add_argument("test", nargs="?", choices=["ask", "unsure", "judge"])
    ap.add_argument("--models", nargs="+", default=lr.MODELS)
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap for this test, USD")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--rpm", type=int, default=18)
    a = ap.parse_args()
    w.RPM = a.rpm
    if a.cmd == "show":
        ps, xs = setup()
        print("ask:", N_ASK * 2, "requests per model")
        print("\n--- the model replies ---\n".join(client(ps[0], xs[ps[0]["id"]])))
        js = unsure_jobs()
        print("\nunsure:", len(js), "requests per model")
        for msg in js[0][3]:
            print(f"[{msg['role']}]", msg["content"])
    elif a.test == "ask":
        run_ask(a.models, a.cap, a.workers)
    elif a.test == "judge":
        run_judge(a.cap, a.workers)
    else:
        lr.JOBS["unsure"] = unsure_jobs
        lr.run("unsure", a.models, a.cap, a.workers, a.rpm, raw=RAW)
