"""Does each model already discount the risk answer? The identification check asked for by the second outside review.

The reliability benchmark (benchmark.py) fits each model's advice rule to its plain-prompt answers and feeds it
Kelley's shrunken score. If a model already discounted the answer, that rule would already contain the discount
and the benchmark would apply it twice. llm_robust.py's `reliable` experiment asks the same 200 SCF panel
households again with a note that the answer is very reliable (the mirror of llm_fix.py's noise note). Its
answer slope estimates how the model maps attitude to advice when it is told the answer can be trusted.

For each model, on the households with both answers under both prompts:
  kept      plain answer slope / reliable answer slope: the share of its trusted response the model keeps when
            it is not told anything about reliability (1 = no discounting of its own; lambda = 0.33 would be
            the classical discount)
  benchmark the reliable-prompt rule fed m(Z) + lambda (x - m(Z)), as in benchmark.py but without the
            double discount; excess = plain swing / this benchmark swing (about kept / lambda)
  also      the plain and reliable swings, the mean advice under each, and the original benchmark's excess.
Intervals: 2,000 household bootstrap draws (seed 2042), each with its own resample of the 2,859 panel households
for rho, R2 and m(Z), as in benchmark.py.

Run: python3 reliable_check.py   (writes reliable-check-results.json; no API calls)
"""
import json
import os

import numpy as np
import pandas as pd

import benchmark as bmk
import llm_robust as lr
import llm_wobble as w

HERE = os.path.dirname(os.path.abspath(__file__))
B = 2000
LAM_LATENT = 0.40  # mechanisms.py ordinal_benchmark, lambda* on the latent scale


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def tables():
    plain = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    plain = plain[plain.share.notna() & (plain.rep == 0)]
    rel = pd.DataFrame([r for r in lr.records() if r["exp"] == "reliable" and r.get("share") is not None])
    return plain, rel


def main():
    plain, rel = tables()
    pop = w.panel()
    d = pop.set_index("YY1")
    ids = [p["id"] for p in w.profiles(200)]
    prof = d.loc[ids]
    Zfull = bmk.scf_facts(prof)
    Z = Zfull[:, 1:]
    x1, x2 = prof.RISK07.values.astype(float), prof.RISK09.values.astype(float)
    rho, R2, bm = bmk.scf_population(pop)
    lam = (rho - R2) / (1 - R2)
    m = Zfull @ bm
    rng = np.random.default_rng(2042)
    idx = rng.integers(0, len(ids), (B, len(ids)))
    popb = [bmk.scf_population(pop.iloc[rng.integers(0, len(pop), len(pop))]) for _ in range(B)]
    out = {"lam": float(lam), "models": {}}
    for mdl in sorted(rel.model.unique()):
        t0 = plain[plain.model == mdl].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        t1 = rel[rel.model == mdl].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        ok = (t0.notna().all(axis=1) & t1.notna().all(axis=1)).values
        keep = np.flatnonzero(ok)
        P = (t0.a07.values, t0.a09.values)
        R = (t1.a07.values, t1.a09.values)

        def one(i, lam_i, m_i):
            c0, b0, g0 = bmk.fit_rule(P[0][i], P[1][i], x1[i], x2[i], Z[i])
            c1, b1, g1 = bmk.fit_rule(R[0][i], R[1][i], x1[i], x2[i], Z[i])
            sp = bmk.obs_stats(P[0][i], P[1][i])
            sr = bmk.obs_stats(R[0][i], R[1][i])
            new = bmk.bench_stats(c1, b1, g1, Z[i], x1[i], x2[i], m_i[i], lam_i)
            old = bmk.bench_stats(c0, b0, g0, Z[i], x1[i], x2[i], m_i[i], lam_i)
            return np.array([b0, b1, b0 / b1, sp[0], sr[0], sr[0] - sp[0], new[0], sp[0] / new[0], sp[0] / old[0],
                             sp[3], sr[3], sr[3] - sp[3]])

        est = one(keep, lam, m)
        boot = []
        for k in range(B):
            i = np.resize(idx[k][ok[idx[k]]], len(keep))
            rb, R2b, bmb = popb[k]
            boot.append(one(i, (rb - R2b) / (1 - R2b), Zfull @ bmb))
        boot = np.array(boot)
        names = ["slope_plain", "slope_reliable", "kept", "swing_plain", "swing_reliable", "swing_reliable_minus_plain",
                 "benchmark_swing_new", "excess_new", "excess_old", "mean_plain", "mean_reliable",
                 "mean_reliable_minus_plain"]
        o = {"n": int(len(keep)), "cost_usd": float(sum(r.get("cost") or 0 for r in lr.records()
                                                        if r["exp"] == "reliable" and r["model"] == mdl))}
        for j, nm in enumerate(names):
            o[nm] = {"est": float(est[j]), "ci95": ci(boot[:, j])}
        o["excess_new_latent_approx"] = float(est[2] / LAM_LATENT)
        out["models"][mdl] = o
    with open(os.path.join(HERE, "reliable-check-results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"lambda {lam:.3f}")
    for mdl, o in out["models"].items():
        f = lambda k, p=2: f"{o[k]['est']:.{p}f} [{o[k]['ci95'][0]:.{p}f}, {o[k]['ci95'][1]:.{p}f}]"
        print(mdl.split("/")[1], "n", o["n"], "| slope plain", f("slope_plain", 1), "reliable", f("slope_reliable", 1),
              "| kept", f("kept"), "| swing", f("swing_plain", 1), "->", f("swing_reliable", 1),
              "| excess new", f("excess_new"), "old", f("excess_old"), "| mean diff", f("mean_reliable_minus_plain", 1),
              f"| ${o['cost_usd']:.2f}")


if __name__ == "__main__":
    main()
