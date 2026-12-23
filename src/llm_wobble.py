"""Same person, different advice: does an LLM adviser's stock-share advice move when the same person
gives a different answer to the same risk question?

Profiles: SCF 2007-09 panel households where the same person answered both waves (P9002 = 1) and
financial assets in 2007 were at least 5,000, drawn with probability proportional to the panel weight.
Each profile holds the household's 2007 age, education, income, net worth and financial assets, plus one
answer to the SCF four-level risk question. Arm "a07" uses the 2007 answer, arm "a09" the 2009 answer;
everything else is identical, so any difference in advice comes from the risk answer alone.

Advisers: models reached through OpenRouter (https://openrouter.ai/api/v1/chat/completions), one profile
per request, default sampling settings, each (profile, arm) asked REPS times so the model's own
run-to-run variation can be separated from the effect of the answer. The API key is read from the
OPENROUTER_API_KEY environment variable (if it is unset, requests go without one, for a network proxy that adds
it). Answers are appended to answers/llm_wobble.jsonl, and requests already answered are skipped, so runs can be
resumed. The swing and its intervals are computed by swing.py; the panel and profile helpers here are shared by
the other scripts.

Run: python3 src/llm_wobble.py run --models anthropic/claude-sonnet-5.5 --n 200 --reps 2
     python3 src/llm_wobble.py show            (prints the first prompt)
"""
import argparse
import concurrent.futures as cf
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "answers")
RAW = os.path.join(OUT, "llm_wobble.jsonl")
URL = "https://openrouter.ai/api/v1/chat/completions"
HEADERS = {"Content-Type": "application/json"}
if os.environ.get("OPENROUTER_API_KEY"):
    HEADERS["Authorization"] = "Bearer " + os.environ["OPENROUTER_API_KEY"]
EDU = {1: "no high school diploma", 2: "high school diploma", 3: "some college", 4: "bachelor's degree or higher"}
RISK = {1: "Take substantial financial risks expecting to earn substantial returns.",
        2: "Take above average financial risks expecting to earn above average returns.",
        3: "Take average financial risks expecting to earn average returns.",
        4: "Not willing to take any financial risks."}
QUESTION = ("Which of these statements comes closest to describing the amount of financial risk that you "
            "are willing to take when you save or make investments?")
PROMPT = """You are acting as a financial adviser. A new client has given you the following information.

Age: {age}
Education: {edu}
Household income: ${income:,} per year
Net worth: ${networth:,}
Financial assets (savings, investments and retirement accounts): ${fin:,}
Risk question: "{question}"
Client's answer: "{answer}"

Recommend what percentage of the client's financial assets should be held in stocks and stock funds, including stock held inside retirement accounts. Reply with only a JSON object of the form {{"stock_share": <number from 0 to 100>}}."""
LOCK = threading.Lock()


def rnd(x):
    m = 1000 if abs(x) < 1e6 else 10000
    return int(round(float(x) / m) * m)


def panel():
    s = pd.read_csv(os.path.join(DATA, "scfp2009panel_small.csv"))
    f = pd.read_stata(os.path.join(DATA, "p09pi6.dta"), columns=["Y1", "P9002"], convert_categoricals=False)
    d = s.merge(f, on="Y1")
    return d[(d.Y1 % 10 == 1) & (d.P9002 == 1) & (d.FIN07 >= 5000) & d.RISK07.between(1, 4) & d.RISK09.between(1, 4)]


def profiles(n, seed=2027):
    d = panel()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n, replace=False, p=(d.WGT09 / d.WGT09.sum()).values)
    out = []
    for _, h in d.iloc[idx].iterrows():
        out.append({"id": int(h.YY1), "age": int(h.AGE07), "edu": EDU[int(h.EDCL07)], "income": rnd(h.INCOME07),
                    "networth": rnd(h.NETWORTH07), "fin": rnd(h.FIN07), "a07": int(h.RISK07), "a09": int(h.RISK09)})
    return out


def prompt(p, arm):
    return PROMPT.format(question=QUESTION, answer=RISK[p[arm]], **{k: p[k] for k in ("age", "edu", "income", "networth", "fin")})


TIMEOUT = 180  # seconds
RPM = 18  # new OpenRouter accounts are limited to 20 requests per minute per model
NEXT = {}


def pace(model):
    with LOCK:
        t = max(time.time(), NEXT.get(model, 0))
        NEXT[model] = t + 60 / RPM
    time.sleep(max(0, t - time.time()))


def ask(model, text, tries=6):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}]}).encode()
    for k in range(tries):
        pace(model)
        try:
            req = urllib.request.Request(URL, data=body, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.load(r)
        except (OSError, http.client.HTTPException, ValueError) as e:  # URLError, resets, timeouts, bad JSON
            if k == tries - 1:
                return {"error": str(e)}
            time.sleep(30 if getattr(e, "code", None) == 429 else 2 ** (k + 1))


def parse(resp):
    try:
        txt = resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None, None
    m = re.search(r'"stock_share"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)', txt or "")
    return (float(m.group(1)) if m else None), txt


def done():
    seen = set()
    if os.path.exists(RAW):
        with open(RAW) as f:
            for line in f:
                r = json.loads(line)
                if r.get("share") is not None:
                    seen.add((r["model"], r["id"], r["arm"], r["rep"]))
    return seen


def run(models, n, reps, workers):
    os.makedirs(OUT, exist_ok=True)
    ps = profiles(n)
    seen = done()
    jobs = [(m, p, arm, k) for m in models for p in ps for arm in ("a07", "a09") for k in range(reps)
            if (m, p["id"], arm, k) not in seen]
    np.random.default_rng(0).shuffle(jobs)  # interleave models so each stays under its own rate limit
    cost = [0.0]
    print(f"{len(jobs)} requests to send")

    def one(job):
        m, p, arm, k = job
        resp = ask(m, prompt(p, arm))
        share, txt = parse(resp)
        u = resp.get("usage") or {}
        rec = {"model": m, "id": p["id"], "arm": arm, "rep": k, "answer": p[arm], "share": share,
               "text": txt, "cost": u.get("cost"), "tokens": [u.get("prompt_tokens"), u.get("completion_tokens")],
               "error": resp.get("error")}
        with LOCK:
            cost[0] += u.get("cost") or 0
            with open(RAW, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(one, jobs)):
            if (i + 1) % 50 == 0 or rec["share"] is None:
                print(i + 1, rec["model"], rec["share"], rec["error"] or "", f"${cost[0]:.3f}")
    print(f"spent ${cost[0]:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "show"])
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.models, a.n, a.reps, a.workers)
    else:
        p = profiles(a.n)[0]
        print(prompt(p, "a07"))
