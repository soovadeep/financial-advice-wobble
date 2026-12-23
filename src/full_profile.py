"""Does the advice still swing when the model knows much more about the client? Planned in docs/test-plans.md.

The main test shows five facts. Here the same 200 households show thirteen, all from their 2007 interview: the five plus marital status,
children, employment, cash, retirement accounts, debt, home, planning period and recent saving. Everything else is the main test's prompt.
Each household is asked with its 2007 answer and with its 2009 answer, twice. Nothing in the profile says what the client holds in stocks.
The comparison is the same prompt with five facts: experiment `facts` of llm_robust.py (2007 facts) for the seven models and the first
repeat of `open` for DeepSeek and GLM.

The survey fields come from the Federal Reserve's public file of the 2007-09 panel, and two from its full data set: X3008, the planning
period, and X7510, spending against income over the past year (names that begin with X are the 2007 interview). Nothing is imputed here.

Replies go to answers/full_profile.jsonl; requests already answered are skipped.
Run:  python3 src/full_profile.py show                      (prints one prompt; no API calls)
      python3 src/full_profile.py run --repeat 1 --cap 11   (sends requests; costs money; the cap counts both repeats)
      python3 src/full_profile.py                           (writes results/full_profile.json; no API calls)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import bench
import benchmark as bmk
import llm_robust as lr
import llm_wobble as w

RAW = os.path.join(w.OUT, "full_profile.jsonl")
B, SEED = 2000, 2071
WORK = {1: "works for someone else", 2: "self-employed", 3: "retired or disabled, not working", 4: "not working"}
PERIOD = {1: "the next few months", 2: "the next year", 3: "the next few years", 4: "the next 5 to 10 years", 5: "longer than 10 years"}
SAVING = {1: "spent more than their income", 2: "spent about as much as their income", 3: "spent less than their income"}
FIVE = w.PROMPT[w.PROMPT.index("Age:"):w.PROMPT.index("Risk question:")]
THIRTEEN = """Age: {age}
Marital status: {marital}
Children in the household: {kids}
Education: {edu}
Employment: {work}
Household income: ${income:,} per year
Net worth: ${networth:,}
Financial assets (savings, investments and retirement accounts): ${fin:,}
- of which in checking, savings and money market accounts: ${cash:,}
- of which in retirement accounts (IRA, 401(k) and similar plans): ${retirement:,}
Total debt: ${debt:,}
Home: {home}
Most important period when planning saving and spending: {period}
Over the past year: {saving}
"""
PROMPT = w.PROMPT.replace(FIVE, THIRTEEN)


def full_profiles():
    """The households of the main test with the further facts of their 2007 interview."""
    f = pd.read_stata(os.path.join(w.DATA, "p09pi6.dta"), columns=["Y1", "X3008", "X7510"], convert_categoricals=False)
    d = w.panel().merge(f, on="Y1").set_index("YY1")
    out = []
    for p in w.profiles(200):
        h = d.loc[p["id"]]
        home = "does not own it" if h.HOUSECL07 != 1 else "owns it, with a mortgage or home equity loan" if h.MRTHEL07 > 0 else "owns it, with no mortgage"
        out.append({**p, "marital": "married or living with a partner" if h.MARRIED07 == 1 else "single, not living with a partner",
                    "kids": int(h.KIDS07), "work": WORK[int(h.OCCAT107)], "cash": w.rnd(h.LIQ07), "retirement": w.rnd(h.RETQLIQ07),
                    "debt": w.rnd(h.DEBT07), "home": home, "period": PERIOD[int(h.X3008)], "saving": SAVING[int(h.X7510)]})
    return out


def prompt(p, arm):
    return PROMPT.format(question=w.QUESTION, answer=w.RISK[p[arm]], **{k: v for k, v in p.items() if k not in ("id", "a07", "a09")})


def jobs(repeat):
    return [("profile", p["id"], f"{arm}_r{repeat}", [{"role": "user", "content": prompt(p, arm)}]) for p in full_profiles() for arm in ("a07", "a09")]


def ci(x):
    return [float(q) for q in np.nanpercentile(x, (2.5, 97.5))]


def five_facts(m):
    """The advice with five facts, by (household, answer): requests sent with the same settings as those with thirteen."""
    return {(r["id"], r["arm"][-3:] if r["exp"] == "facts" else r["arm"][:3]): r["share"] for r in lr.records()
            if r["model"] == m and r.get("share") is not None and (r["exp"] == "facts" and r["arm"][:3] == "f07" or r["exp"] == "open" and r["arm"].endswith("_r1"))}


def against_five_fact_reference(got):
    """The second measure of the scorecard with the swing of the fuller profile and an unchanged reference: the response to a trusted answer and
    the explained variance R2 come from the five-fact tests, because the reliable-answer note was not sent with thirteen facts. Chosen with
    the results known. If a trusted answer also moves the advice less when more facts are shown, the true ratios are higher."""
    hh = bench.read(os.path.join(bench.BENCH, "households.jsonl"))
    with open(os.path.join(bench.BENCH, "reference.json")) as f:
        ref = json.load(f)
    ids, Z = [h["id"] for h in hh], np.array([h["rule_facts"] for h in hh])
    x1, x2 = (np.array([h[k] for h in hh], float) for k in ("answer_2007", "answer_2009"))
    draws = np.random.default_rng(ref["seed"]).integers(0, len(ids), (B, len(ids)))
    out = {}
    for m in bench.PAPER:
        rel = bench.replies(m, bench.RAW)[0]
        r1, r2 = (np.array([(rel.get(("reliable", i, a, 1)) or {}).get("share", np.nan) for i in ids], float) for a in ("a07", "a09"))
        a1, a2 = (np.array([got.get((m, i, f"{a}_r1"), np.nan) for i in ids], float) for a in ("a07", "a09"))
        ok = np.isfinite(r1 + r2 + a1 + a2)

        def stat(i, rho, R2):
            i = i[ok[i]]
            lam = (rho - R2) / (1 - R2)
            e = bmk.answer_swing(a1[i], a2[i], x1[i], x2[i]) / (abs(bmk.fit_rule(r1[i], r2[i], x1[i], x2[i], Z[i])[1]) * lam * np.mean(np.abs(x2[i] - x1[i])))
            return e, 1 - (1 - R2) * (1 - e * lam) / (1 - rho)

        est, boot = stat(np.arange(len(ids)), ref["rho"], ref["R2"]), np.array([stat(i, *pop) for i, *pop in zip(draws, ref["rho_draws"], ref["R2_draws"])])
        out[m] = {k: {"est": float(est[j]), "ci95": ci(boot[:, j])} for j, k in enumerate(("excess", "real_share"))}
    return out


def main():
    ps = w.profiles(200)
    ids = [p["id"] for p in ps]
    x1, x2 = (np.array([p[k] for p in ps], float) for k in ("a07", "a09"))
    changed, no_risk = x1 != x2, np.array([x1 == 4, x2 == 4])
    got = {}
    for r in lr.records(RAW):
        if r.get("share") is not None:
            got.setdefault((r["model"], r["id"], r["arm"]), r["share"])
    draws = np.random.default_rng(SEED).integers(0, len(ids), (B, len(ids)))
    rows, out = {}, {"n_households": len(ids), "n_changed": int(changed.sum()), "models": {}}
    for m in bench.PAPER:
        base = five_facts(m)
        five = np.array([[base.get((i, a), np.nan) for i in ids] for a in ("a07", "a09")], float)
        r1, r2 = (np.array([[got.get((m, i, f"{a}_r{k}"), np.nan) for i in ids] for a in ("a07", "a09")], float) for k in (1, 2))
        ok = np.isfinite(five + r1).all(0)
        five, full = np.where(ok, five, np.nan), np.where(ok, r1, np.nan)
        swing = {"five": np.abs(five[1] - five[0]), "full": np.abs(full[1] - full[0])}
        twice = np.abs(r1 - r2).mean(0)  # households with both answers asked again
        dx = x2 - x1

        def stats(i):
            o = {}
            for k, a in (("five", five), ("full", full)):
                s = swing[k][i]
                o[f"swing_{k}"], o[f"swing_changed_{k}"], o[f"swing_same_{k}"] = np.nanmean(s), np.nanmean(s[changed[i]]), np.nanmean(s[~changed[i]])
                o[f"spread_{k}"] = np.nanstd(a[:, i])
                o[f"no_risk_{k}"], o[f"other_{k}"] = np.nanmean(a[:, i][no_risk[:, i]]), np.nanmean(a[:, i][~no_risk[:, i]])
                o[f"per_level_{k}"] = -np.nansum(dx[i] * (a[1] - a[0])[i]) / np.sum(dx[i][np.isfinite(s)] ** 2)  # one level more willing
                o[f"swing_over_spread_{k}"] = o[f"swing_{k}"] / o[f"spread_{k}"]
            for k in ("swing", "swing_changed", "no_risk", "per_level", "swing_over_spread"):
                o[f"{k}_difference"] = o[f"{k}_full"] - o[f"{k}_five"]
            o["swing_ratio"], o["swing_changed_ratio"] = o["swing_full"] / o["swing_five"], o["swing_changed_full"] / o["swing_changed_five"]
            o["same_prompt_full"] = np.nanmean(twice[i])
            return o

        rows[m] = (stats(np.arange(len(ids))), [stats(i) for i in draws])
        out["models"][m] = {"n": int(ok.sum()), "n_twice": int(np.isfinite(r1 + r2).all(0).sum()),
                            **{k: {"est": float(e), "ci95": ci([b[k] for b in rows[m][1]])} for k, e in rows[m][0].items()}}
    keys = list(rows[bench.PAPER[0]][0])
    est, boot = {k: np.mean([rows[m][0][k] for m in rows]) for k in keys}, {k: np.mean([[b[k] for b in rows[m][1]] for m in rows], axis=0) for k in keys}
    for k in ("swing", "swing_changed"):  # of the average: the ratio of the two averages
        est[f"{k}_ratio"], boot[f"{k}_ratio"] = est[f"{k}_full"] / est[f"{k}_five"], boot[f"{k}_full"] / boot[f"{k}_five"]
    out["models"]["mean of models"] = {k: {"est": float(est[k]), "ci95": ci(boot[k])} for k in keys}
    out["against_five_fact_reference"] = against_five_fact_reference(got)
    with open(os.path.join(w.ROOT, "results", "full_profile.json"), "w") as f:
        json.dump(out, f, indent=1)
    for m, v in out["against_five_fact_reference"].items():
        print(m, "  ".join(f"{k} {s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for k, s in v.items()))
    for m, v in out["models"].items():
        print(m, v.get("n", ""), v.get("n_twice", ""))
        print("   ", "  ".join(f"{k} {s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for k, s in v.items() if isinstance(s, dict)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["run", "show"])
    ap.add_argument("--models", nargs="+", default=bench.PAPER)
    ap.add_argument("--repeat", type=int, default=1, choices=[1, 2])
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap for both repeats together, US dollars")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--rpm", type=int, default=60)
    a = ap.parse_args()
    if a.cmd == "show":
        print(prompt(full_profiles()[0], "a07"))
    elif a.cmd == "run":
        lr.JOBS["profile"] = lambda: jobs(a.repeat)
        lr.run("profile", a.models, a.cap, a.workers, a.rpm, raw=RAW)
    else:
        main()
