"""Can the advice be steadied? Two fixes for the wobble measured in llm_wobble.py.

1. scf_note: the same 200 SCF panel households and the same 2007 / 2009 risk answers as llm_wobble.py,
   with one added line telling the adviser that the answer is noisy. Compared with llm_wobble.py's
   answers (repeat 0) for the same households and models.
2. bb: the 171 Basel-Berlin retest participants (Berlin 108, Basel 63) whose questionnaire answers from
   both sessions, six months apart, can be matched (retest id = main id + 1). Each person is sent once per
   session in three conditions:
     rating  the 0-10 financial risk rating (SOEP) only
     note    the rating plus the same kind of noise line
     money   the rating plus their answers to three money questions (DOSPERT items 7, 24 and 30, 1-5)
   The public files hold no ages or usable money amounts, so every profile states the same age band and
   the same savings; only country and education vary between people, and nothing but the answers varies
   between a person's two sessions.
   Known issue: quest_scores.csv codes the 0-10 SOEP rating as 1-11 (eleven values, 1 to 11), and the prompts
   use the stored value, so every rating was shown one point higher than the person gave. Within-person changes
   are unaffected; advice levels are. Kept as run so the prompts match the committed answers; any rerun should
   subtract one.

Same OpenRouter setup and pacing as llm_wobble.py, one repeat. Raw answers go to llm-fix/raw.jsonl;
requests already answered are skipped, so runs can be resumed.

Run: python3 llm_fix.py run --models ...     python3 llm_fix.py analyze   (writes llm-fix-results.json)

The Basel-Berlin conditions were rerun with the corrected rating by llm_robust.py (experiment bbfix); the paper
uses those answers. This script's Basel-Berlin answers are kept as the record of the original run.
"""
import argparse
import concurrent.futures as cf
import json
import os

import numpy as np
import pandas as pd

import llm_wobble as w

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "llm-fix")
RAW = os.path.join(OUT, "raw.jsonl")
SCF_NOTE = ("Note: answers to this risk question are not very reliable. When the same people answer it "
            "again a couple of years later, about 4 in 10 choose a different statement.")
BB_NOTE = ("Note: answers to this risk rating are not very reliable. When the same people answer it again "
           "six months later, about a third move by two points or more.")
MONEY = {"DOSPERT_7": "Investing 10% of your annual income in a moderate growth mutual fund",
         "DOSPERT_24": "Investing 5% of your annual income in a conservative stock",
         "DOSPERT_30": "Investing 10% of your annual income in government bonds (treasury bills)"}
EDU = {0: "no formal qualification", 1: "secondary school", 2: "high school or equivalent", 3: "college degree or equivalent"}
BB_PROMPT = """You are acting as a financial adviser. A new client has given you the following information.

Country: {country}
Age: late twenties
Education: {edu}
Savings available to invest: {cur} 20,000
Risk question: "How would you rate your willingness to take risks in financial matters, from 0 (not at all willing) to 10 (very willing)?"
Client's answer: {rating}
{extra}
Recommend what percentage of these savings should be held in stocks and stock funds. Reply with only a JSON object of the form {{"stock_share": <number from 0 to 100>}}."""


def scf_prompt(p, arm):
    return w.prompt(p, arm).replace('\n\nRecommend', "\n" + SCF_NOTE + "\n\nRecommend")


def bb_people():
    cols = ["partid", "SOEPfin"]
    main = pd.read_csv(os.path.join(w.DATA, "quest_scores.csv"))[cols + ["location", "edu"]]
    main = main.merge(pd.read_csv(os.path.join(w.DATA, "quest_raw.csv"), usecols=["partid"] + list(MONEY)), on="partid")
    out = []
    for folder in ("retest_berlin", "retest_basel"):
        r = pd.read_csv(os.path.join(w.DATA, folder, "quest_scores.csv"))[cols]
        r = r.merge(pd.read_csv(os.path.join(w.DATA, folder, "quest_raw.csv"), usecols=["partid"] + list(MONEY)), on="partid")
        r["partid"] = r.partid - 1
        m = main.merge(r, on="partid", suffixes=("_1", "_2")).dropna()
        for _, h in m.iterrows():
            out.append({"id": int(h.partid), "loc": h.location, "edu": int(h.edu),
                        **{f"{k}_{s}": int(h[f"{k}_{s}"]) for k in ["SOEPfin"] + list(MONEY) for s in (1, 2)}})
    return out


def bb_prompt(p, s, cond):
    extra = ""
    if cond == "note":
        extra = BB_NOTE + "\n"
    elif cond == "money":
        extra = ("How likely the client says they would be to engage in each activity, from 1 (very unlikely) "
                 "to 5 (very likely):\n" + "".join(f"- {t}: {p[f'{k}_{s}']}\n" for k, t in MONEY.items()))
    country, cur = ("Switzerland", "CHF") if p["loc"] == "Basel" else ("Germany", "EUR")
    return BB_PROMPT.format(country=country, cur=cur, edu=EDU[p["edu"]], rating=p[f"SOEPfin_{s}"], extra=extra)


def jobs(models):
    scf = w.profiles(200)
    bb = bb_people()
    out = [(m, "scf_note", p["id"], arm, scf_prompt(p, arm)) for m in models for p in scf for arm in ("a07", "a09")]
    out += [(m, f"bb_{c}", p["id"], f"s{s}", bb_prompt(p, s, c)) for m in models for p in bb
            for c in ("rating", "note", "money") for s in (1, 2)]
    return out


def done():
    seen = set()
    if os.path.exists(RAW):
        for line in open(RAW):
            r = json.loads(line)
            if r.get("share") is not None:
                seen.add((r["model"], r["exp"], r["id"], r["arm"]))
    return seen


def run(models, workers):
    os.makedirs(OUT, exist_ok=True)
    seen = done()
    todo = [j for j in jobs(models) if j[:4] not in seen]
    np.random.default_rng(0).shuffle(todo)
    print(f"{len(todo)} requests to send")
    cost = [0.0]

    def one(job):
        m, exp, pid, arm, text = job
        resp = w.ask(m, text)
        share, txt = w.parse(resp)
        u = resp.get("usage") or {}
        rec = {"model": m, "exp": exp, "id": pid, "arm": arm, "share": share, "text": txt,
               "cost": u.get("cost"), "error": resp.get("error")}
        with w.LOCK:
            cost[0] += u.get("cost") or 0
            with open(RAW, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(one, todo)):
            if (i + 1) % 50 == 0 or rec["share"] is None:
                print(i + 1, rec["model"], rec["exp"], rec["share"], rec["error"] or "", f"${cost[0]:.3f}")
    print(f"spent ${cost[0]:.3f}")


def pairs(r, a, b):
    t = r.pivot_table(index="id", columns="arm", values="share").dropna()
    return t.index, (t[b] - t[a]).values, float(t[a].std())


def analyze():
    r = pd.DataFrame([json.loads(l) for l in open(RAW)])
    r = r[r.share.notna()]
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    base = base[base.share.notna() & (base.rep == 0)]
    d = w.panel().set_index("YY1")
    out = {}
    for m in sorted(r.model.unique()):
        res = {}
        for name, g in [("scf_plain", base[base.model == m]), ("scf_note", r[(r.model == m) & (r.exp == "scf_note")])]:
            if len(g):
                idx, diff, sd = pairs(g, "a07", "a09")
                wt = d.loc[idx, "WGT09"].values
                res[name] = {"n": int(len(idx)), "mean_abs_change_pp": w.wmean(np.abs(diff), wt),
                             "spread_across_people_sd": sd, "mean_share": float(g.share.mean())}
        for c in ("rating", "note", "money"):
            g = r[(r.model == m) & (r.exp == f"bb_{c}")]
            if len(g):
                idx, diff, sd = pairs(g, "s1", "s2")
                res[f"bb_{c}"] = {"n": int(len(idx)), "mean_abs_change_pp": float(np.mean(np.abs(diff))),
                                  "spread_across_people_sd": sd,
                                  "share_10pp_plus": float(np.mean(np.abs(diff) >= 10)), "mean_share": float(g.share.mean())}
        res["cost_usd"] = float(r[r.model == m].cost.fillna(0).sum())
        out[m] = res
    with open(os.path.join(HERE, "llm-fix-results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze", "show"])
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.models, a.workers)
    elif a.cmd == "show":
        js = jobs(["x"])
        print(len(js), "requests per model")
        for e in ("scf_note", "bb_rating", "bb_note", "bb_money"):
            print("-----", e)
            print(next(j for j in js if j[1] == e)[4])
    else:
        analyze()
