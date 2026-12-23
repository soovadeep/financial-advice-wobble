"""The corrected benchmark: each model's answer slope when told the answer is very reliable.

The reliability benchmark (benchmark.py) fits each model's advice rule to its plain-prompt answers and feeds it
Kelley's shrunken score. If a model already discounted the answer, that rule would already contain the discount
and the benchmark would apply it twice. llm_robust.py's `reliable` experiment asks the same 200 SCF panel
households again with a note that the answer is very reliable (the mirror of llm_fix.py's noise note). Its
answer slope is how the model responds to the answer when told it can be trusted. Reading it as the model's
undiscounted response to attitude is an assumption: a model could ignore the note and keep discounting (the excess is
then overstated) or lean harder on the answer because of it (understated).

For each model, on the households with both answers under both prompts:
  kept      plain answer slope / reliable answer slope: the share of its trusted response the model keeps when
            it is not told anything about reliability (1 = no discounting of its own; lambda = 0.33 would be
            the classical discount)
  benchmark the reliable-prompt rule fed m(Z) + lambda (x - m(Z)), as in benchmark.py but without the
            double discount; excess = the plain swing that comes with a changed answer (benchmark.answer_swing)
            / this benchmark swing (about kept / lambda)
  also      the plain and reliable swings, the mean advice under each, and the excess over the plain-prompt benchmark (benchmark.py).
  ratios    swing/spread of the plain prompt, the corrected and the plain-prompt benchmark (the paper's Appendix E).
  by_rho    the excess over both benchmarks at assumed reliabilities 0.57, 0.6, 0.68 and 0.8 (R2 and m(Z) as
            estimated), with their paired difference.
  breakeven the share of the variance of the answer changes that would have to be real, not noise, for the swing to
            equal the corrected benchmark. The benchmark swing is proportional to lambda, so they are equal at
            lambda = excess x lambda(estimated), that is at rho* = R2 + lambda (1 - R2); with a share s of the variance
            real, rho* = 1 - (1 - s)(1 - rho). Values of 1 or more mean that no share is enough.
  *_all_movement  excess and break-even share if the movement of households that repeat their answer counted too
  latent    the same correction on the latent scale of mechanisms.py's ordinal benchmark: each rule refitted on
            the truncated-normal score, the corrected benchmark fed m* + lambda* (s - m*).
Intervals: 2,000 household bootstrap draws (seed 2042), each with its own resample of the 2,859 panel households
for rho, R2 and m(Z), as in benchmark.py (latent: the same household draws, each with its own resample for the
polychoric correlation and the ordered probit). All differences use the same draws, so they are paired.

Run: python3 src/corrected_benchmark.py   (writes results/corrected_benchmark.json; no API calls)
"""
import json
import os

import numpy as np
import pandas as pd

import benchmark as bmk
import llm_robust as lr
import llm_wobble as w
import mechanisms as mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 2000
RHOS = (0.57, 0.6, 0.68, 0.8)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def tables():
    plain = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    plain = plain[plain.share.notna() & (plain.rep == 0)]
    rel = pd.DataFrame([r for r in lr.records() if r["exp"] == "reliable" and r.get("share") is not None])
    return plain, rel


def latent_scores(P, Z, y1, y2):
    """E[x* | answer, facts] under the ordered probit P (as in mechanisms.ordinal_benchmark), for both answers."""
    m = ((Z - P["mu"]) / P["sd"]) @ P["b"]
    tau = np.concatenate([[-np.inf], P["tau"], [np.inf]])

    def score(y):
        hi, lo = tau[y] - m, tau[y - 1] - m
        fh = np.where(np.isfinite(hi), mc._pdf(np.where(np.isfinite(hi), hi, 0)), 0)
        fl = np.where(np.isfinite(lo), mc._pdf(np.where(np.isfinite(lo), lo, 0)), 0)
        return m + (fl - fh) / (mc._phi(hi) - mc._phi(lo))
    return m, score(y1), score(y2)


def analyze(plain, rel, cost):
    """The statistics above for every model in `rel`; cost: fees of the reliable-note runs by model."""
    pop = w.panel()
    d = pop.set_index("YY1")
    ids = [p["id"] for p in w.profiles(200)]
    prof = d.loc[ids]
    Zfull = bmk.scf_facts(prof)
    Z = Zfull[:, 1:]
    x1, x2 = prof.RISK07.values.astype(float), prof.RISK09.values.astype(float)
    y1, y2 = prof.RISK07.values.astype(int), prof.RISK09.values.astype(int)
    rho, R2, bm = bmk.scf_population(pop)
    lam = (rho - R2) / (1 - R2)
    m = Zfull @ bm
    rng = np.random.default_rng(2042)
    idx = rng.integers(0, len(ids), (B, len(ids)))
    pdraw = [rng.integers(0, len(pop), len(pop)) for _ in range(B)]
    popb = [bmk.scf_population(pop.iloc[i]) for i in pdraw]
    P0 = mc._latent_population(pop)
    L0 = latent_scores(P0, Z, y1, y2)
    Pb = [mc._latent_population(pop.iloc[i]) for i in pdraw]
    Lb = [latent_scores(P, Z, y1, y2) for P in Pb]
    out = {"lam": float(lam), "lam_latent": float(P0["lam"]), "models": {}}
    names = ["slope_plain", "slope_reliable", "kept", "swing_plain", "swing_reliable", "swing_reliable_minus_plain",
             "benchmark_swing_corrected", "excess_corrected", "excess_plain", "mean_plain", "mean_reliable",
             "mean_reliable_minus_plain", "ratio_plain", "ratio_benchmark_corrected", "ratio_benchmark_plain",
             "excess_corrected_minus_plain"]
    for r in RHOS:
        names += [f"excess_corrected_rho{r}", f"excess_plain_rho{r}", f"excess_corrected_minus_plain_rho{r}"]
    names += ["latent_kept", "latent_excess_corrected", "latent_excess_plain", "latent_excess_corrected_minus_plain", "breakeven", "excess_all_movement", "breakeven_all_movement"]
    for mdl in sorted(rel.model.unique()):
        t0 = plain[plain.model == mdl].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        t1 = rel[rel.model == mdl].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        ok = (t0.notna().all(axis=1) & t1.notna().all(axis=1)).values
        keep = np.flatnonzero(ok)
        P = (t0.a07.values, t0.a09.values)
        R = (t1.a07.values, t1.a09.values)

        def one(i, rho_i, R2_i, lam_i, m_i, L):
            c0, b0, g0 = bmk.fit_rule(P[0][i], P[1][i], x1[i], x2[i], Z[i])
            c1, b1, g1 = bmk.fit_rule(R[0][i], R[1][i], x1[i], x2[i], Z[i])
            sp = bmk.obs_stats(P[0][i], P[1][i])
            sr = bmk.obs_stats(R[0][i], R[1][i])
            moved = bmk.answer_swing(P[0][i], P[1][i], x1[i], x2[i])
            corr = bmk.bench_stats(c1, b1, g1, Z[i], x1[i], x2[i], m_i[i], lam_i)
            own = bmk.bench_stats(c0, b0, g0, Z[i], x1[i], x2[i], m_i[i], lam_i)
            row = [b0, b1, b0 / b1, sp[0], sr[0], sr[0] - sp[0], corr[0], moved / corr[0], moved / own[0],
                   sp[3], sr[3], sr[3] - sp[3], sp[2], corr[2], own[2], moved / corr[0] - moved / own[0]]
            for r in RHOS:
                l = (r - R2_i) / (1 - R2_i)
                en = moved / bmk.bench_stats(c1, b1, g1, Z[i], x1[i], x2[i], m_i[i], l)[0]
                eo = moved / bmk.bench_stats(c0, b0, g0, Z[i], x1[i], x2[i], m_i[i], l)[0]
                row += [en, eo, en - eo]
            lam_l, (mm, s1, s2) = L
            _, l0, _ = bmk.fit_rule(P[0][i], P[1][i], s1[i], s2[i], Z[i])
            _, l1, _ = bmk.fit_rule(R[0][i], R[1][i], s1[i], s2[i], Z[i])
            en = moved / np.mean(np.abs(lam_l * l1 * (s2[i] - s1[i])))
            eo = moved / np.mean(np.abs(lam_l * l0 * (s2[i] - s1[i])))
            real = lambda swing: 1 - (1 - R2_i) * (1 - swing / corr[0] * lam_i) / (1 - rho_i)
            return np.array(row + [l0 / l1, en, eo, en - eo, real(moved), sp[0] / corr[0], real(sp[0])])

        est = one(keep, rho, R2, lam, m, (P0["lam"], L0))
        boot = []
        for k in range(B):
            i = np.resize(idx[k][ok[idx[k]]], len(keep))
            rb, R2b, bmb = popb[k]
            boot.append(one(i, rb, R2b, (rb - R2b) / (1 - R2b), Zfull @ bmb, (Pb[k]["lam"], Lb[k])))
        boot = np.array(boot)
        o = {"n": int(len(keep)), "cost_usd": cost[mdl]}
        for j, nm in enumerate(names):
            o[nm] = {"est": float(est[j]), "ci95": ci(boot[:, j])}
        out["models"][mdl] = o
    return out


def main():
    plain, rel = tables()
    cost = {m: float(sum(r.get("cost") or 0 for r in lr.records() if r["exp"] == "reliable" and r["model"] == m)) for m in rel.model.unique()}
    out = analyze(plain, rel, cost)
    with open(os.path.join(ROOT, "results", "corrected_benchmark.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"lambda {out['lam']:.3f}  lambda* {out['lam_latent']:.3f}")
    for mdl, o in out["models"].items():
        f = lambda k, p=2: f"{o[k]['est']:.{p}f} [{o[k]['ci95'][0]:.{p}f}, {o[k]['ci95'][1]:.{p}f}]"
        print(mdl.split("/")[1], "n", o["n"], "| kept", f("kept"), "| excess corrected", f("excess_corrected"), "plain-prompt", f("excess_plain"),
              "| ratio advice/corrected/plain-prompt", f("ratio_plain"), f("ratio_benchmark_corrected"), f("ratio_benchmark_plain"))
        print("   by rho:", {r: (f(f"excess_corrected_rho{r}"), f(f"excess_plain_rho{r}")) for r in RHOS})
        print("   latent: kept", f("latent_kept"), "excess corrected", f("latent_excess_corrected"), "plain-prompt", f("latent_excess_plain"),
              "| break-even real share", f("breakeven"),
              "| mean diff", f("mean_reliable_minus_plain", 1), f"| ${o['cost_usd']:.2f}")


if __name__ == "__main__":
    main()
