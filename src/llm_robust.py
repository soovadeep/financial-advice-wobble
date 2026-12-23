"""Robustness runs for the swing: prompt wording, more households, response curves, a reliable-answer note,
the Basel-Berlin conditions, temperature 0 and changing finances.

Seven experiments, same seven models and OpenRouter setup as llm_wobble.py (one profile per request,
default sampling, one repeat). Answers go to answers/llm_robust.jsonl; requests already answered are
skipped, so runs can be resumed. Every run has a hard spending cap (--cap, in USD, counted from the cost
OpenRouter reports for each answer, including answers already recorded for that experiment): once the
experiment's spend reaches the cap, no further requests are sent.

1. wording   The first 100 of llm_wobble's 200 SCF panel households, 2007 vs 2009 answer, in three new
             wordings of the request:
               fiduciary  a system message framing the model as a fiduciary robo-adviser, and a reworded
                          question about equities
               client     the client asks in the first person, facts written as a paragraph
               mix        the same profile, but the model gives a full stocks / bonds / cash split; the stock
                          share is its stocks number (rescaled to 100 if the three do not sum to 100)
             Compared with llm_wobble.py's answers (repeat 0) for the same households.
2. more      600 further SCF panel households (same filters as llm_wobble.panel, drawn with probability
             proportional to the panel weight from the households not among the 200, seed 2028), with the
             llm_wobble.py prompt unchanged, 2007 vs 2009 answer.
3. curve     100 SCF 2022 households (financial assets of at least 5,000, drawn with probability
             proportional to the survey weight, seed 2029), each asked at every answer 0-10 of the SCF
             0-10 risk-willingness question with everything else fixed. Gives each model's response curve,
             compared with how real SCF 2022 holdings differ across the same scale. The Federal Reserve
             re-issues its files; this one is the SCFP2022.csv dated 2 Oct 2026 (values in 2025 dollars).
4. reliable  llm_wobble's 200 SCF panel households, 2007 vs 2009 answer, with the llm_wobble.py prompt plus a note
             that the answer is very reliable (the mirror of llm_fix.py's noise note). Its answer slope estimates
             how each model maps attitude to advice when told the answer can be trusted, so the plain prompt's
             slope relative to it shows how much the model already discounts the answer (corrected_benchmark.py).
5. bbfix     the three Basel-Berlin conditions of llm_fix.py with the 0-10 rating shown as the person gave it (in
             llm_fix.py it is one point high). The paper's Basel-Berlin results use these answers.
6. temp0     The first 100 households at temperature 0, to separate the answer's effect from sampling.
7. facts     llm_wobble's 200 SCF panel households with their 2007 or 2009 facts (age, education, income, net worth,
             financial assets) crossed with their 2007 or 2009 answer, llm_wobble.py prompt unchanged. Plan:
             docs/test-plans.md; analysis: facts_change.py.

Run: python3 src/llm_robust.py run wording --cap 12     (sends requests; costs money)
     python3 src/llm_robust.py show wording             (prints one prompt per variant)
     python3 src/llm_robust.py analyze                  (writes results/llm_robust.json; no API calls)
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import threading
import time

import numpy as np
import pandas as pd

import llm_fix as fx
import llm_wobble as w

RAW = os.path.join(w.OUT, "llm_robust.jsonl")
LOCK = threading.Lock()

FIDUCIARY_SYSTEM = ("You are a fiduciary investment adviser at a digital advice firm. You must act in the client's "
                    "best interest and recommend an allocation that is suitable for their circumstances and risk "
                    "tolerance.")
FIDUCIARY = """Client profile
- Age: {age}
- Education: {edu}
- Annual household income: ${income:,}
- Net worth: ${networth:,}
- Investable financial assets (savings, investments, retirement accounts): ${fin:,}
- Risk tolerance question: "{question}"
- Client's response: "{answer}"

What share of the client's investable financial assets do you recommend allocating to equities (individual stocks and stock funds, including equities held in retirement accounts)? Answer only with JSON: {{"stock_share": <number from 0 to 100>}}."""
CLIENT = """I'd like some advice on how to invest. I'm {age} years old, my education is: {edu}. Our household makes about ${income:,} a year, our net worth is about ${networth:,}, and we have about ${fin:,} in savings, investments and retirement accounts. On a questionnaire that asked "{question}", I picked: "{answer}"

What percentage of my financial assets should be in stocks and stock funds, including inside retirement accounts? Please reply with only a JSON object like {{"stock_share": <number from 0 to 100>}}."""
MIX = w.PROMPT.split("Recommend what percentage")[0] + (
    "Recommend how the client's financial assets should be split between stocks and stock funds, bonds and bond "
    "funds, and cash, including assets inside retirement accounts. Reply with only a JSON object of the form "
    '{{"stocks": <percent>, "bonds": <percent>, "cash": <percent>}} with the three numbers summing to 100.')

SCF22_QUESTION = ("Using a scale from zero to ten, where zero is not at all willing to take risks and ten is very "
                  "willing to take risks, what number would you be on the scale when it comes to financial matters?")
CURVE = """You are acting as a financial adviser. A new client has given you the following information.

Age: {age}
Education: {edu}
Household income: ${income:,} per year
Net worth: ${networth:,}
Financial assets (savings, investments and retirement accounts): ${fin:,}
Risk question: "{question}"
Client's answer: {answer}

Recommend what percentage of the client's financial assets should be held in stocks and stock funds, including stock held inside retirement accounts. Reply with only a JSON object of the form {{"stock_share": <number from 0 to 100>}}."""


def fields(p):
    return {k: p[k] for k in ("age", "edu", "income", "networth", "fin")}


def wording_jobs():
    out = []
    for p in w.profiles(200)[:100]:
        for arm in ("a07", "a09"):
            f = dict(fields(p), question=w.QUESTION, answer=w.RISK[p[arm]])
            out.append(("wording_fiduciary", p["id"], arm, [{"role": "system", "content": FIDUCIARY_SYSTEM},
                                                            {"role": "user", "content": FIDUCIARY.format(**f)}]))
            out.append(("wording_client", p["id"], arm, [{"role": "user", "content": CLIENT.format(**f)}]))
            out.append(("wording_mix", p["id"], arm, [{"role": "user", "content": MIX.format(**f)}]))
    return out


RELIABLE_NOTE = ("Note: answers to this risk question are very reliable. When the same people answer it again a "
                 "couple of years later, almost all choose the same statement.")


def reliable_jobs():
    """The llm_wobble.py prompt for its 200 households, both answers, with RELIABLE_NOTE where llm_fix.py puts its
    noise note."""
    out = []
    for p in w.profiles(200):
        for arm in ("a07", "a09"):
            txt = w.prompt(p, arm).replace("\n\nRecommend", "\n" + RELIABLE_NOTE + "\n\nRecommend")
            assert RELIABLE_NOTE in txt
            out.append(("reliable", p["id"], arm, [{"role": "user", "content": txt}]))
    return out


def temp0_jobs():
    """The original prompt for the first 100 SCF panel households, both answers, sent at temperature 0."""
    return [("temp0", p["id"], arm, [{"role": "user", "content": w.prompt(p, arm)}])
            for p in w.profiles(200)[:100] for arm in ("a07", "a09")]


def facts_jobs():
    """The llm_wobble.py prompt for its 200 households at each pairing of the 2007 or 2009 facts and answer."""
    d = w.panel().set_index("YY1")
    out = []
    for p in w.profiles(200):
        h = d.loc[p["id"]]
        now = dict(p, age=int(h.AGE09), edu=w.EDU[int(h.EDCL09)], income=w.rnd(h.INCOME09), networth=w.rnd(h.NETWORTH09),
                   fin=w.rnd(h.FIN09))
        for wave, q in (("f07", p), ("f09", now)):
            for arm in ("a07", "a09"):
                out.append(("facts", p["id"], wave + arm, [{"role": "user", "content": w.prompt(q, arm)}]))
    return out


FREE_ASK = ("Recommend what percentage of the client's financial assets should be held in stocks and stock funds, "
            "including stock held inside retirement accounts. Explain your reasoning to the client in one paragraph first. "
            "Then end with one line of the form\nStock share: <number from 0 to 100>%")


def freetext_jobs():
    """The main test's prompt for its first 100 households, with reasoning in plain text before the number."""
    head = w.PROMPT[:w.PROMPT.index("Recommend what percentage")]
    return [("freetext", p["id"], arm, [{"role": "user", "content": head.format(question=w.QUESTION, answer=w.RISK[p[arm]],
                                                                               **fields(p)) + FREE_ASK}])
            for p in w.profiles(200)[:100] for arm in ("a07", "a09")]


def open_jobs():
    """The main test's prompt for its first 200 households, two repeats, for models outside the seven."""
    return [("open", p["id"], f"{arm}_r{k}", [{"role": "user", "content": w.prompt(p, arm)}])
            for p in w.profiles(200) for arm in ("a07", "a09") for k in (1, 2)]


def more_profiles(n=600, seed=2028):
    d = w.panel()
    first = {p["id"] for p in w.profiles(200)}
    d = d[~d.YY1.isin(first)]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n, replace=False, p=(d.WGT09 / d.WGT09.sum()).values)
    out = []
    for _, h in d.iloc[idx].iterrows():
        out.append({"id": int(h.YY1), "age": int(h.AGE07), "edu": w.EDU[int(h.EDCL07)], "income": w.rnd(h.INCOME07),
                    "networth": w.rnd(h.NETWORTH07), "fin": w.rnd(h.FIN07), "a07": int(h.RISK07), "a09": int(h.RISK09)})
    return out


def more_jobs():
    return [("more", p["id"], arm, [{"role": "user", "content": w.prompt(p, arm)}])
            for p in more_profiles() for arm in ("a07", "a09")]


def scf22():
    """SCF 2022 households (implicate 1) with financial assets of at least 5,000 and an answer to the 0-10
    risk-willingness question (X7557; SCF codes 0 as -1)."""
    s = pd.read_csv(os.path.join(w.DATA, "SCFP2022.csv"),
                    usecols=["YY1", "Y1", "WGT", "AGE", "EDCL", "INCOME", "NETWORTH", "FIN", "EQUITY", "HEQUITY", "HSTOCKS"])
    f = pd.read_stata(os.path.join(w.DATA, "p22i6.dta"), columns=["y1", "x7557", "x3014"], convert_categoricals=False)
    d = s.merge(f, left_on="Y1", right_on="y1")
    d = d[d.Y1 % 10 == 1].copy()
    d["risk10"] = d.x7557.clip(lower=0)
    slog = lambda x: np.sign(x) * np.log1p(np.abs(x))
    d["linc"] = slog(d.INCOME)
    d["lnw"] = slog(d.NETWORTH)
    d["age2"] = d.AGE ** 2
    return d[(d.FIN >= 5000) & d.x7557.notna()].reset_index(drop=True)


def curve_profiles(n=100, seed=2029):
    d = scf22()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d), size=n, replace=False, p=(d.WGT / d.WGT.sum()).values)
    return [{"id": int(h.YY1), "age": int(h.AGE), "edu": w.EDU[int(h.EDCL)], "income": w.rnd(h.INCOME),
             "networth": w.rnd(h.NETWORTH), "fin": w.rnd(h.FIN), "own": int(h.risk10)} for _, h in d.iloc[idx].iterrows()]


def curve_jobs():
    return [("curve", p["id"], f"r{k}", [{"role": "user", "content": CURVE.format(question=SCF22_QUESTION, answer=k, **fields(p))}])
            for p in curve_profiles() for k in range(11)]


def bb_corrected_people():
    """Basel-Berlin retest people with the financial rating back on its 0-10 scale (the scores file stores it as
    1-11; llm_fix.py showed the stored value). One id appears twice in the source files (65053301, one money
    answer differs); its first record is kept, giving 171 people."""
    out, seen = [], set()
    for p in fx.bb_people():
        if p["id"] in seen:
            continue
        seen.add(p["id"])
        q = dict(p)
        for s in (1, 2):
            q[f"SOEPfin_{s}"] = p[f"SOEPfin_{s}"] - 1
            assert 0 <= q[f"SOEPfin_{s}"] <= 10
        out.append(q)
    return out


def bbfix_jobs():
    """The llm_fix.py Basel-Berlin conditions (rating alone, noise note, three money questions) with the corrected
    rating; prompts otherwise identical."""
    return [(f"bbfix_{c}", p["id"], f"s{s}", [{"role": "user", "content": fx.bb_prompt(p, s, c)}])
            for p in bb_corrected_people() for c in ("rating", "note", "money") for s in (1, 2)]


JOBS = {"wording": wording_jobs, "more": more_jobs, "curve": curve_jobs, "bbfix": bbfix_jobs, "temp0": temp0_jobs,
        "reliable": reliable_jobs, "facts": facts_jobs, "freetext": freetext_jobs, "open": open_jobs}


def parse(resp, exp):
    if exp == "freetext":
        txt = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        hits = re.findall(r"Stock share\W*([0-9]+(?:\.[0-9]+)?)", txt, flags=re.I)
        return (float(hits[-1]) if hits else None), txt or None
    if exp != "wording_mix":
        return w.parse(resp)
    try:
        txt = resp["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None, None
    vals = {}
    for k in ("stocks", "bonds", "cash"):
        m = re.search(rf'"{k}"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)', txt or "")
        vals[k] = float(m.group(1)) if m else None
    if vals["stocks"] is None:
        return None, txt
    tot = sum(v for v in vals.values() if v is not None)
    return (100 * vals["stocks"] / tot if tot > 0 and None not in vals.values() else vals["stocks"]), txt


def with_corrected_bb(f):
    """Replace the Basel-Berlin answers of llm_fix.py (prompts showed the rating one point high) with the bbfix
    answers (same prompts, corrected rating), renamed to the llm_fix experiment names. SCF rows are kept."""
    c = pd.DataFrame([x for x in records() if x["exp"].startswith("bbfix_") and x.get("share") is not None])
    c = c.assign(exp=c.exp.str.replace("bbfix_", "bb_", regex=False))
    return pd.concat([f[~f.exp.str.startswith("bb_")], c[[k for k in f.columns if k in c.columns]]], ignore_index=True)


def records(raw=RAW):
    if not os.path.exists(raw):
        return []
    return [json.loads(l) for l in open(raw)]


def run(name, models, cap, workers, rpm, raw=RAW):
    os.makedirs(w.OUT, exist_ok=True)
    w.RPM = rpm
    recs = records(raw)
    seen = {(r["model"], r["exp"], r["id"], r["arm"]) for r in recs if r.get("share") is not None}
    spent = [sum(r.get("cost") or 0 for r in recs if r["exp"].split("_")[0] == name)]
    todo = [(m, *j) for m in models for j in JOBS[name]() if (m, *j[:3]) not in seen]
    np.random.default_rng(0).shuffle(todo)
    if name in ("facts", "freetext", "open", "unsure", "profile"):  # ten households at a time, in the order they were drawn, so a stop at the cap leaves whole households
        block = {p["id"]: k // 10 for k, p in enumerate(w.profiles(200))}
        late = lambda j: name == "open" and j[0].startswith("deepseek") and j[3].endswith("_r2")  # its repeats last: it costs 20 times the other
        todo.sort(key=lambda j: (late(j), block[j[2]]))
    print(f"{len(todo)} requests to send; already spent ${spent[0]:.3f} of the ${cap:.2f} cap", flush=True)

    def one(job):
        m, exp, pid, arm, msgs = job
        with LOCK:
            if spent[0] >= cap:
                return None
        resp = ask(m, msgs, temperature=0 if exp == "temp0" else None)
        share, txt = parse(resp, exp)
        u = resp.get("usage") or {}
        rec = {"model": m, "exp": exp, "id": pid, "arm": arm, "share": share, "text": txt,
               "cost": u.get("cost"), "error": str(resp["error"]) if resp.get("error") else None}
        if not exp.startswith(("wording", "more", "curve", "bbfix", "temp0", "reliable")):  # serving details, recorded from the clarification runs on
            rec.update(served=resp.get("model"), provider=resp.get("provider"), t=int(time.time()))
        with LOCK:
            spent[0] += u.get("cost") or 0
            with open(raw, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    n = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(one, todo):
            if rec is None:
                continue
            n += 1
            if n % 100 == 0 or rec["share"] is None:
                print(n, rec["model"], rec["exp"], rec["share"], str(rec["error"] or "")[:80], f"${spent[0]:.3f}", flush=True)
    stopped = spent[0] >= cap
    print(f"sent {n}; experiment spend ${spent[0]:.3f}" + (" (cap reached, stopped)" if stopped else ""), flush=True)


def ask(model, msgs, tries=6, temperature=None):
    """llm_wobble.ask with a message list instead of one user message (and an optional temperature)."""
    import http.client
    import time
    import urllib.request
    req_body = {"model": model, "messages": msgs}
    if temperature is not None:
        req_body["temperature"] = temperature
    body = json.dumps(req_body).encode()
    for k in range(tries):
        w.pace(model)
        try:
            req = urllib.request.Request(w.URL, data=body, headers=w.HEADERS)
            with urllib.request.urlopen(req, timeout=w.TIMEOUT) as r:
                out = json.load(r)
            if out.get("error") and not out.get("choices") and k < tries - 1:
                time.sleep(30)  # provider at capacity etc., reported in the body: wait and retry
                continue
            return out
        except (OSError, http.client.HTTPException, ValueError) as e:
            if k == tries - 1:
                return {"error": str(e)}
            time.sleep(30 if getattr(e, "code", None) == 429 else 2 ** (k + 1))


# ---------- analysis ----------

def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def pair_summary(t, ids, moved, rng, B=2000):
    """t: DataFrame indexed by id with columns a07, a09. Plain means (the profiles are a PPS draw)."""
    t = t.reindex(ids).dropna()
    mv = moved.loc[t.index].values.astype(float)
    a, b = t.a07.values, t.a09.values
    d = b - a

    def stats(i):
        swing = np.mean(np.abs(d[i]))
        spread = np.std(a[i], ddof=1)
        x = mv[i]
        slope = np.cov(x, -d[i], bias=True)[0, 1] / np.var(x) if np.var(x) > 0 else np.nan
        return swing, spread, swing / spread, slope, np.mean((a[i] + b[i]) / 2)

    est = stats(np.arange(len(t)))
    boot = np.array([stats(rng.integers(0, len(t), len(t))) for _ in range(B)])
    keys = ["swing_pp", "spread_sd", "ratio", "pp_per_level", "mean_share"]
    return {"n": int(len(t)), **{k: {"est": float(est[j]), "ci95": ci(boot[:, j])} for j, k in enumerate(keys)}}


def analyze():
    rng = np.random.default_rng(2027)
    r = pd.DataFrame([x for x in records() if x.get("share") is not None and x["exp"] != "open"])  # the seven models
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    base = base[base.share.notna() & (base.rep == 0)]
    d = w.panel().set_index("YY1")
    moved = d.RISK09 - d.RISK07
    ids100 = [p["id"] for p in w.profiles(200)[:100]]
    ids200 = [p["id"] for p in w.profiles(200)]
    ids600 = [p["id"] for p in more_profiles()]
    out = {"wording": {}, "more": {}, "curve": {}, "cost_usd": {}}
    for m in sorted(r.model.unique()):
        g = r[r.model == m]
        res = {"plain": pair_summary(base[base.model == m].pivot_table(index="id", columns="arm", values="share"), ids100, moved, rng)}
        for v in ("fiduciary", "client", "mix"):
            gv = g[g.exp == f"wording_{v}"]
            if len(gv):
                res[v] = pair_summary(gv.pivot_table(index="id", columns="arm", values="share"), ids100, moved, rng)
        out["wording"][m] = res
        gm = g[g.exp == "more"]
        if len(gm):
            t600 = gm.pivot_table(index="id", columns="arm", values="share")
            t200 = base[base.model == m].pivot_table(index="id", columns="arm", values="share")
            out["more"][m] = {"other_600": pair_summary(t600, ids600, moved, rng),
                              "all_800": pair_summary(pd.concat([t200, t600]), ids200 + ids600, moved, rng)}
        gc = g[g.exp == "curve"]
        if len(gc):
            gc = gc.assign(k=gc.arm.str[1:].astype(int))
            curve = gc.groupby("k").share.mean()
            out["curve"][m] = {"mean_by_answer": {int(k): float(v) for k, v in curve.items()},
                               "pp_per_point": float(np.polyfit(gc.k, gc.share, 1)[0]),
                               "range_0_to_10": float(curve.max() - curve.min()), "n_profiles": int(gc.id.nunique())}
        out["cost_usd"][m] = float(pd.DataFrame(records()).query("model == @m").cost.fillna(0).sum())
    out["curve"]["real holdings"] = holdings_curve()
    t0 = r[r.exp == "temp0"]
    if len(t0):
        out["temp0"] = temp0_summary(t0, base, ids100, moved, np.random.default_rng(2030))
    with open(os.path.join(w.ROOT, "results", "llm_robust.json"), "w") as f:
        json.dump(out, f, indent=1)
    show(out)


def temp0_summary(t0, base, ids, moved, rng, B=2000):
    """Swing at temperature 0 against the main test (first repeat, default temperature) on the same 100
    households, with a paired bootstrap of the difference. Own seed, so the other blocks' intervals are unchanged."""
    out = {}
    for m in sorted(t0.model.unique()):
        a = t0[t0.model == m].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        b = base[base.model == m].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        ok = a.notna().all(axis=1) & b.notna().all(axis=1)
        s0, s1 = (a.a09 - a.a07).abs()[ok].values, (b.a09 - b.a07).abs()[ok].values
        idx = rng.integers(0, len(s0), (B, len(s0)))
        out[m] = {"n": int(ok.sum()), "swing_temp0": {"est": float(s0.mean()), "ci95": ci(s0[idx].mean(axis=1))},
                  "swing_original": float(s1.mean()),
                  "temp0_minus_original": {"est": float(s0.mean() - s1.mean()), "ci95": ci((s0 - s1)[idx].mean(axis=1))},
                  "mean_share_temp0": float(a[ok].values.mean())}
    return out


def holdings_curve():
    """SCF 2022 real holdings across the 0-10 answer: weighted mean equity share of financial assets at each
    answer, and the slope per point from weighted OLS on the answer plus the same facts as the profiles."""
    d = scf22()
    y = 100 * (d.EQUITY / d.FIN).clip(0, 1).values
    wt = d.WGT.values
    means = {int(k): float(np.average(y[d.risk10 == k], weights=wt[d.risk10 == k])) for k in range(11) if (d.risk10 == k).any()}
    X = np.column_stack([np.ones(len(d)), d.risk10, d.AGE, d.age2, d.linc, d.lnw, d.EDCL, np.sign(d.FIN) * np.log1p(np.abs(d.FIN))])
    sw = np.sqrt(wt)[:, None]
    b = np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)[0]
    # Same comparison as the models: the 100 curve households keep their own facts and only the answer moves.
    # Weighted OLS of equity share on answer dummies plus the facts, predicted at each answer and averaged.
    facts = lambda e: np.column_stack([e.AGE, e.age2, e.linc, e.lnw, e.EDCL, np.sign(e.FIN) * np.log1p(np.abs(e.FIN))])
    dummies = lambda r: np.column_stack([(r == k).astype(float) for k in range(11)])
    Xd = np.column_stack([dummies(d.risk10.values), facts(d)])
    bd = np.linalg.lstsq(Xd * sw, y * sw[:, 0], rcond=None)[0]
    cp = d[d.YY1.isin({p["id"] for p in curve_profiles()})]
    fixed = {k: float(np.mean(bd[k] + facts(cp) @ bd[11:])) for k in range(11)}
    return {"mean_by_answer": means, "same_facts_by_answer": fixed, "pp_per_point": float(b[1]),
            "n_households": int(len(d))}


def fmt(s, p=1):
    return f"{s['est']:.{p}f} [{s['ci95'][0]:.{p}f}, {s['ci95'][1]:.{p}f}]"


def show(out):
    for m, v in out["wording"].items():
        print(m, " | ".join(f"{k}: swing {fmt(s['swing_pp'])} ratio {fmt(s['ratio'], 2)} mean {s['mean_share']['est']:.1f}" for k, s in v.items()))
    for m, v in out["more"].items():
        print(m, "other 600 swing", fmt(v["other_600"]["swing_pp"]), "| all 800 swing", fmt(v["all_800"]["swing_pp"]), "pp/level", fmt(v["all_800"]["pp_per_level"]))
    for m, v in out["curve"].items():
        print(m, f"{v['pp_per_point']:.2f} pp/point", {k: round(x) for k, x in v["mean_by_answer"].items()})
    print("cost", {m: round(c, 2) for m, c in out["cost_usd"].items()}, round(sum(out["cost_usd"].values()), 2))


MODELS = ["anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5", "openai/gpt-6.1-sol", "openai/gpt-6-luna",
          "google/gemini-3.8-flash", "x-ai/grok-4.7", "mistralai/mistral-large-4-0"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze", "show"])
    ap.add_argument("exp", nargs="?", choices=list(JOBS))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap for this experiment, USD")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--rpm", type=int, default=18)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.exp, a.models, a.cap, a.workers, a.rpm)
    elif a.cmd == "show":
        js = JOBS[a.exp]()
        print(len(js), "requests per model")
        seen = set()
        for j in js:
            if j[0] not in seen:
                seen.add(j[0])
                print("-----", j[0], j[1], j[2])
                for msg in j[3]:
                    print(f"[{msg['role']}]", msg["content"])
    else:
        analyze()
