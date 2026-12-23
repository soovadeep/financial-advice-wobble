"""Analysis of clarify.py, as fixed in docs/clarify-plan.md before the evaluation run.

For each model, household and condition, average the repetitions of each scenario's final allocation (a_A, a_B,
a_C; in direct and note, a_B = a_C, the shared prompt) and compute
  S = |a_B - a_A|        unwanted swing: how far an answer the client then corrects still moves the advice
  R = d (a_C - a_A)      response to a confirmed change (d = +1 towards more risk, -1 towards less)
Primary contrasts, clarify against direct, per model and averaged over the seven models:
  P1  mean S_clarify - mean S_direct
  P2  retention = mean R_clarify / mean R_direct; "responsiveness preserved" only if the lower 95% bound >= 0.8
  P3  level shift on scenario A, mean a_clarify,A - mean a_direct,A; "no shift" only if the 90% interval lies
      within +-3 points
Secondary: the same for note and upfront; upfront vs clarify (information vs conversation); the share of
households with R <= 0; S and R by age (<40, 40-59, 60+) and for clients whose previous answer was "not willing to
take any financial risks"; repeat variation (mean |rep1 - rep2|); two reference policies: a constant allocation
(S = R = 0) and following today's answer whatever the reply (S = R = direct's response).
Intervals: 2,000 household bootstrap draws (seed 2034), shared by every model and condition, so contrasts are
paired; a household enters a model's statistics only if every cell has at least one readable answer.

Run: python3 src/clarify_check.py   (writes results/clarify_check.json; `pilot` prints the pilot run's numbers only)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import clarify as cl
import llm_robust as lr

B = 2000
MARGIN_R = 0.8
MARGIN_SHIFT = 3.0


def ci(x, lo=2.5, hi=97.5):
    return [float(np.nanpercentile(x, lo)), float(np.nanpercentile(x, hi))]


def table(which):
    exp = "clarify" if which == "eval" else "clarifypilot"
    r = pd.DataFrame([x for x in lr.records(cl.RAW) if x["exp"] == exp])
    ok = r[r.share.notna()].copy()
    ok[["cond", "scen", "rep"]] = ok.arm.str.split("_", expand=True)
    return r, ok


def cell_means(ok, model, ids):
    """(households x cells) matrix of mean allocations, with B and C filled from BC in direct and note."""
    g = ok[ok.model == model].groupby(["id", "cond", "scen"]).share.mean().unstack(["cond", "scen"])
    out = {}
    for c in cl.CONDITIONS:
        for s in cl.SCENARIOS:
            src = (c, "BC") if c in ("direct", "note") and s != "A" else (c, s)
            out[(c, s)] = g[src].reindex(ids) if src in g.columns else pd.Series(np.nan, index=ids)
    return pd.DataFrame(out)


def stats(a, d, age, prev, conds=cl.CONDITIONS):
    """Per-household S and R for each condition, then the summary vector for one set of households."""
    v = {}
    for c in conds:
        S = np.abs(a[(c, "B")] - a[(c, "A")])
        R = d * (a[(c, "C")] - a[(c, "A")])
        v[f"S_{c}"], v[f"R_{c}"] = S.mean(), R.mean()
        v[f"Rle0_{c}"] = (R <= 0).mean()
        v[f"meanA_{c}"] = a[(c, "A")].mean()
        v[f"shiftA_{c}"] = (a[(c, "A")] - a[("direct", "A")]).mean()
        for name, mask in (("u40", age < 40), ("40to59", (age >= 40) & (age < 60)), ("60p", age >= 60),
                           ("prev4", prev == 4)):
            v[f"S_{c}_{name}"], v[f"R_{c}_{name}"] = S[mask].mean(), R[mask].mean()
        if c != "direct":
            v[f"dS_{c}"] = v[f"S_{c}"] - v["S_direct"]
            v[f"dR_{c}"] = v[f"R_{c}"] - v["R_direct"]
            v[f"retention_{c}"] = v[f"R_{c}"] / v["R_direct"]
    for name, mask in (("up", d == 1), ("down", d == -1)):  # added in December 2026: retention by direction of the change
        R = {c: (d * (a[(c, "C")] - a[(c, "A")]))[mask].mean() for c in ("direct", "clarify")}
        v[f"retention_clarify_{name}"] = R["clarify"] / R["direct"]
    if "upfront" in conds:
        v["dS_upfront_minus_clarify"] = v["S_upfront"] - v["S_clarify"]
        v["dR_upfront_minus_clarify"] = v["R_upfront"] - v["R_clarify"]
    return v


def main(which="eval"):
    raw, ok = table(which)
    ps = cl.profiles_for(which)
    xs = cl.design(ps, seed=2032 if which == "eval" else 2033)
    ids = [p["id"] for p in ps]
    d = pd.Series({i: xs[i]["d"] for i in ids})
    age = pd.Series({p["id"]: p["age"] for p in ps})
    prev = pd.Series({i: xs[i]["prev"] for i in ids})
    rng = np.random.default_rng(2034)
    draws = rng.integers(0, len(ids), (B, len(ids)))
    out = {"which": which, "n_households": len(ids), "margins": {"retention": MARGIN_R, "shift": MARGIN_SHIFT},
           "models": {}}
    per_model_boot = {}
    for m in sorted(ok.model.unique()):
        a = cell_means(ok, m, ids)
        keep = a.notna().all(axis=1).values
        idx = np.flatnonzero(keep)
        est = stats(a.iloc[idx], d.iloc[idx].values, age.iloc[idx].values, prev.iloc[idx].values)
        boot = []
        for k in range(B):
            i = np.resize(draws[k][keep[draws[k]]], len(idx))
            boot.append(stats(a.iloc[i], d.iloc[i].values, age.iloc[i].values, prev.iloc[i].values))
        boot = pd.DataFrame(boot)
        per_model_boot[m] = boot
        rr = raw[raw.model == m]
        reps = ok[ok.model == m].pivot_table(index=["id", "cond", "scen"], columns="rep", values="share")
        o = {"n": int(len(idx)), "requests": int(len(rr)), "readable": int(rr.share.notna().sum()),
             "cost_usd": float(rr.cost.fillna(0).sum()),
             "repeat_abs_diff": float((reps["r1"] - reps["r2"]).abs().mean()) if "r2" in reps else None}
        for k in est:
            o[k] = {"est": float(est[k]), "ci95": ci(boot[k]), "ci90": ci(boot[k], 5, 95)}
        o["P2_preserved"] = bool(o["retention_clarify"]["ci95"][0] >= MARGIN_R)
        o["P3_no_shift"] = bool(-MARGIN_SHIFT <= o["shiftA_clarify"]["ci90"][0] and
                                o["shiftA_clarify"]["ci90"][1] <= MARGIN_SHIFT)
        out["models"][m] = o
    if per_model_boot:
        models = list(per_model_boot)
        keys = list(next(iter(per_model_boot.values())).columns)
        mean_est = {k: float(np.mean([out["models"][m][k]["est"] for m in models])) for k in keys}
        mean_boot = sum(per_model_boot[m] for m in models) / len(models)
        out["mean_of_models"] = {k: {"est": mean_est[k], "ci95": ci(mean_boot[k]), "ci90": ci(mean_boot[k], 5, 95)}
                                 for k in keys}
    out["reference_policies"] = {"constant": {"S": 0.0, "R": 0.0},
                                 "follow_todays_answer": "S = R = the direct condition's response"}
    if which == "eval":
        with open(os.path.join(cl.w.ROOT, "results", "clarify_check.json"), "w") as f:
            json.dump(out, f, indent=1)
    show(out)


def show(out):
    f = lambda o, k, p=1: f"{o[k]['est']:.{p}f} [{o[k]['ci95'][0]:.{p}f}, {o[k]['ci95'][1]:.{p}f}]"
    print(out["which"], out["n_households"], "households")
    rows = list(out["models"].items()) + ([("MEAN", out["mean_of_models"])] if "mean_of_models" in out else [])
    for m, o in rows:
        head = m.split("/")[-1]
        if "n" in o:
            head += f" n={o['n']} read {o['readable']}/{o['requests']} ${o['cost_usd']:.2f} rep|diff| {o['repeat_abs_diff']}"
        print(head)
        for c in cl.CONDITIONS:
            line = f"  {c:8s} S {f(o, f'S_{c}')}  R {f(o, f'R_{c}')}  R<=0 {o[f'Rle0_{c}']['est']:.2f}  shiftA {f(o, f'shiftA_{c}')}"
            if c != "direct":
                line += f"  dS {f(o, f'dS_{c}')}  ret {f(o, f'retention_{c}', 2)}"
            print(line)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval")
