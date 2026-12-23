"""Two checks on the reliability benchmark, from the recorded answers (no API calls).

by_age    The benchmark uses one reliability for everybody. Here rho, R2, m(Z) and each model's advice rule are
          estimated separately for each age group (rho, R2, m(Z): all 2,859 eligible panel households; the rule: the
          group's households among the 800 audited), giving the group's own discount lambda and the observed swing over
          the group's benchmark swing (mean over the seven models of each model's ratio).
unusual   Discounting the answer pulls a client towards what people with similar facts say, so it moves the clients
          whose answer is unusual for their facts the most. For every audited household's 2007 answer, the pull is the
          benchmark's advice minus the advice of the model's own fitted rule, averaged over the models: overall, in the
          quarter of households whose answer is furthest from the one their facts predict and in the closest quarter,
          and among clients who said they would take no financial risk (with the advice they got and the advice the
          benchmark would give).

Both use the rule fitted to the plain-prompt answers (the original benchmark), which exists for all 800 households.
Exploratory: chosen after the main results were known. Intervals: 2,000 bootstrap draws (seed 2043), households
and, independently, the panel households behind rho, R2 and m(Z).

Run: python3 src/benchmark_checks.py   (writes results/benchmark_checks.json)
"""
import json
import os

import numpy as np
import pandas as pd

import benchmark as bmk
import llm_robust as lr
import llm_wobble as w

B = 2000
SEED = 2043
AGES = {"under 40": (0, 39), "40 to 59": (40, 59), "60 and over": (60, 200)}


def advice(ids):
    """First-repeat advice for the 800 households: array (model, household, answer), 2007 answer first."""
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    more = pd.DataFrame([x for x in lr.records() if x["exp"] == "more"])
    r = pd.concat([base[base.rep == 0], more])[["model", "id", "arm", "share"]].dropna()
    t = r.pivot_table(index="id", columns=["model", "arm"], values="share").reindex(ids)
    models = sorted(r.model.unique())
    return models, np.array([[t[m, a].values for a in ("a07", "a09")] for m in models]).transpose(0, 2, 1)


def rule(A, x, Z, i):
    """One model's advice rule on the households i with both answers."""
    ok = i[~np.isnan(A[i]).any(axis=1)]
    return ok, bmk.fit_rule(A[ok, 0], A[ok, 1], x[ok, 0], x[ok, 1], Z[ok])


def age_block(pop_i, i, D):
    rho, R2, bm = bmk.scf_population(pop_i)
    lam = (rho - R2) / (1 - R2)
    excess = []
    for A in D["A"]:
        ok, (_, b, _) = rule(A, D["x"], D["Z"], i)
        gap = np.abs(D["x"][ok, 1] - D["x"][ok, 0]).mean()
        excess.append(bmk.answer_swing(A[ok, 0], A[ok, 1], D["x"][ok, 0], D["x"][ok, 1]) / (lam * abs(b) * gap))
    return np.array([rho, R2, lam, np.mean(excess)])


def unusual_block(pop_i, i, D):
    rho, R2, bm = bmk.scf_population(pop_i)
    lam = (rho - R2) / (1 - R2)
    x, m = D["x"][i, 0], D["Zfull"][i] @ bm
    pull, plain = np.zeros(len(i)), np.zeros(len(i))
    for A in D["A"]:
        _, (c, b, g) = rule(A, D["x"], D["Z"], i)
        pull += b * (1 - lam) * (m - x) / len(D["A"])
        plain += (c + D["Z"][i] @ g + b * x) / len(D["A"])
    dist = np.abs(x - m)
    lo, hi = np.quantile(dist, [.25, .75])
    none = x == 4
    size = np.abs(pull)
    return np.array([size.mean(), size[dist <= lo].mean(), size[dist >= hi].mean(), dist[dist <= lo].mean(),
                     dist[dist >= hi].mean(), none.mean(), pull[none].mean(), (plain + pull)[none].mean(),
                     np.nanmean(D["A"][:, i[none], 0])])


def boots(f, pop, members, D, rng):
    """f on the full samples and over the draws; members are the audited households the block uses."""
    draws = np.array([f(pop.iloc[rng.integers(0, len(pop), len(pop))], rng.choice(members, len(members)), D)
                      for _ in range(B)])
    return f(pop, members, D), draws


def pack(names, est, draws):
    return {k: {"est": float(est[j]), "ci95": bmk.ci(draws[:, j])} for j, k in enumerate(names)}


def main():
    rng = np.random.default_rng(SEED)
    pop = w.panel()
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    d = pop.set_index("YY1").loc[ids]
    models, A = advice(ids)
    Zfull = bmk.scf_facts(d)
    D = {"A": A, "x": d[["RISK07", "RISK09"]].values.astype(float), "Zfull": Zfull, "Z": Zfull[:, 1:]}
    out = {"n_households": len(ids), "models": models, "by_age": {}}
    for name, (lo, hi) in AGES.items():
        p = pop[pop.AGE07.between(lo, hi)]
        members = np.flatnonzero(d.AGE07.between(lo, hi).values)
        est, draws = boots(age_block, p, members, D, rng)
        out["by_age"][name] = {"n_panel": int(len(p)), "n_audited": int(len(members)),
                               **pack(["rho", "R2", "lam", "excess"], est, draws)}
    est, draws = boots(unusual_block, pop, np.arange(len(ids)), D, rng)
    out["unusual"] = pack(["pull_all", "pull_closest_quarter", "pull_furthest_quarter", "distance_closest_quarter",
                           "distance_furthest_quarter", "share_no_risk", "pull_no_risk", "benchmark_advice_no_risk",
                           "actual_advice_no_risk"], est, draws)
    with open(os.path.join(w.ROOT, "results", "benchmark_checks.json"), "w") as f:
        json.dump(out, f, indent=1)
    for name, v in out["by_age"].items():
        print(f"{name:12s} n {v['n_panel']}/{v['n_audited']}  " + "  ".join(f"{k} {bmk.fmt(v[k], 2)}" for k in ("rho", "R2", "lam", "excess")))
    for k, v in out["unusual"].items():
        print(f"{k:28s} {bmk.fmt(v, 2)}")


if __name__ == "__main__":
    main()
