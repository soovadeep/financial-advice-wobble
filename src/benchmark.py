"""How much should advice move when the same person gives a different risk answer? A reliability benchmark,
computed from the recorded answers (no API calls).

Measurement model. The stated answer x is the person's true attitude t plus answer noise e, with e
independent of t and of the steady facts Z in the profile (age, education, income, wealth). The answer's
reliability is rho = var(t) / var(x), estimated by its retest correlation. The facts predict the answer with
R2 = var(E[x|Z]) / var(x). The best linear guess of the attitude from the answer and the facts is

    E[t | x, Z] = m(Z) + lam * (x - m(Z)),   m(Z) = E[x | Z],   lam = (rho - R2) / (1 - R2)

(lam is the reliability of the answer once the facts are known). Benchmark adviser: take each model's own
advice rule, a linear fit a = c + b*x + g*Z of its plain-prompt advice over the profiles, and feed it the
best guess E[t | x, Z] instead of the raw answer. That adviser keeps the model's own view of how stock share
should depend on attitude and facts, and only treats the answer as the noisy signal it is. Its swing
between a person's two answers is lam times the fitted rule's swing, and its spread across people shrinks
less than that, because the part of advice that comes from the facts stays.

Reported per model, for the SCF panel profiles (2007 vs 2009 answer; m(Z), rho and R2 estimated on all
2,859 panel households with the panel weights) and the Basel-Berlin retest people (two sessions six months
apart; m(Z) and R2 from all 1,507 main-session people, rho from the 171 retest people):
  actual      swing, spread (SD of advice across people at the first answer) and swing/spread ratio of the
              plain prompt, and of the prompt with the "this answer is noisy" note
  benchmark   the same three numbers for the benchmark adviser, and its mean advice
  excess      actual swing / benchmark swing, for the plain prompt (only the movement that comes with a changed
              answer, see answer_swing) and for the note (all movement). For the plain prompt this
              is close to 1 / lam by construction (the fitted rule takes the answer at face value), so the
              informative comparisons are the note against the benchmark, and the swing/spread ratios.

Caveats. The SCF answers are two years apart and straddle the 2008 crisis, so some of the change is real and
rho = retest r understates reliability; the benchmark at rho = 0.47 is the strict end, and a looser one
(rho = 0.6) is reported next to it. The rule is linear in the four SCF answer levels. The Basel-Berlin
answers are those of the corrected rerun (llm_robust.py bbfix): the scores file codes the 0-10 rating as 1-11,
and llm_fix.py's prompts showed every rating one point high.

95% intervals: B = 2000 bootstrap draws, resampling the profiled households or people and, independently, the
households or people used for rho, R2 and m(Z).

Run: python3 src/benchmark.py   (writes results/benchmark.json)
"""
import json
import os

import numpy as np
import pandas as pd

import llm_fix as fx
import llm_robust as lr
import llm_wobble as w

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 2000
SEED = 2027
RHO_LOOSE = 0.6


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def wls(X, y, wt):
    sw = np.sqrt(wt)[:, None]
    return np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)[0]


def wcorr(a, b, wt):
    ma, mb = np.average(a, weights=wt), np.average(b, weights=wt)
    return np.average((a - ma) * (b - mb), weights=wt) / np.sqrt(
        np.average((a - ma) ** 2, weights=wt) * np.average((b - mb) ** 2, weights=wt))


def r2(X, y, wt):
    b = wls(X, y, wt)
    f = X @ b
    return 1 - np.average((y - f) ** 2, weights=wt) / np.average((y - np.average(y, weights=wt)) ** 2, weights=wt), b


# ---------- SCF panel ----------

def scf_facts(d):
    return np.column_stack([np.ones(len(d)), d.AGE07, d.AGE07 ** 2, slog(d.INCOME07), slog(d.NETWORTH07),
                            slog(d.FIN07), d.EDCL07])


def scf_population(d):
    """rho, R2 and the coefficients of m(Z) on the panel households d."""
    wt = d.WGT09.values
    rho = wcorr(d.RISK07.values, d.RISK09.values, wt)
    R2, bm = r2(scf_facts(d), d.RISK07.values.astype(float), wt)
    return rho, R2, bm


def bench_stats(c, b, g, Z, x1, x2, m, lam):
    """Actual fitted rule vs benchmark rule on the same people. Returns benchmark swing, spread, ratio, mean."""
    base = c + Z @ g
    a1 = base + b * (m + lam * (x1 - m))
    a2 = base + b * (m + lam * (x2 - m))
    swing = np.mean(np.abs(a2 - a1))
    spread = np.std(a1, ddof=1)
    return swing, spread, swing / spread, (a1.mean() + a2.mean()) / 2


def obs_stats(a1, a2):
    swing = np.mean(np.abs(a2 - a1))
    spread = np.std(a1, ddof=1)
    return swing, spread, swing / spread, (a1.mean() + a2.mean()) / 2


def answer_swing(a1, a2, x1, x2):
    """The part of the swing that comes with a changed answer. A household that repeats its answer gets the same prompt
    twice, so its movement is sampling noise, which no reliability could justify; it stays in the average as 0."""
    return np.mean(np.abs(a2 - a1) * (x1 != x2))


def fit_rule(a1, a2, x1, x2, Z):
    """OLS of advice on the answer and the facts, over both answers of every person (unweighted: the SCF
    profiles were drawn with probability proportional to the weight)."""
    X = np.vstack([np.column_stack([x1, Z]), np.column_stack([x2, Z])])
    y = np.concatenate([a1, a2])
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
    return coef[0], coef[1], coef[2:]


def scf(r, f, rng):
    pop = w.panel()
    d = pop.set_index("YY1")
    ids = [p["id"] for p in w.profiles(200)]
    prof = d.loc[ids]
    Zfull = scf_facts(prof)
    Z = Zfull[:, 1:]  # facts without the constant, for the advice rule
    x1, x2 = prof.RISK07.values.astype(float), prof.RISK09.values.astype(float)
    rho, R2, bm = scf_population(pop)
    m = Zfull @ bm
    idx = rng.integers(0, len(ids), (B, len(ids)))
    pidx = [rng.integers(0, len(pop), len(pop)) for _ in range(B)]
    popb = [scf_population(pop.iloc[i]) for i in pidx]
    lam = (rho - R2) / (1 - R2)
    lam_loose = (RHO_LOOSE - R2) / (1 - R2)
    lam_b = np.array([(p[0] - p[1]) / (1 - p[1]) for p in popb])
    out = {"population": {"n_households": int(len(pop)), "rho": float(rho), "R2_facts": float(R2),
                          "lam": float(lam), "lam_rho_0.6": float(lam_loose),
                          "rho_ci95": ci([p[0] for p in popb]), "R2_ci95": ci([p[1] for p in popb]),
                          "lam_ci95": ci(lam_b)}, "models": {}}
    plain = r[r.rep == 0]
    note = f[f.exp == "scf_note"]
    for mdl in sorted(r.model.unique()):
        t0 = plain[plain.model == mdl].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        t1 = note[note.model == mdl].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        ok = (t0.notna().all(axis=1) & t1.notna().all(axis=1)).values
        keep = np.flatnonzero(ok)
        A = (t0.a07.values, t0.a09.values)
        N = (t1.a07.values, t1.a09.values)

        def one(i, lam_i, m_i):
            c, b, g = fit_rule(A[0][i], A[1][i], x1[i], x2[i], Z[i])
            act = obs_stats(A[0][i], A[1][i])
            nt = obs_stats(N[0][i], N[1][i])
            bn = bench_stats(c, b, g, Z[i], x1[i], x2[i], m_i[i], lam_i)
            fitted = bench_stats(c, b, g, Z[i], x1[i], x2[i], m_i[i], 1.0)
            return np.array([*act, *nt, *bn, answer_swing(A[0][i], A[1][i], x1[i], x2[i]) / bn[0], b, fitted[0]])

        est = one(keep, lam, m)
        loose = one(keep, lam_loose, m)
        boot = []
        for k in range(B):
            i = np.resize(idx[k][ok[idx[k]]], len(keep))  # drop draws of households missing an answer
            rb, R2b, bmb = popb[k]
            boot.append(one(i, (rb - R2b) / (1 - R2b), Zfull @ bmb))
        boot = np.array(boot)
        out["models"][mdl] = pack(est, boot, loose, len(keep))
    return out


def scf_800(r, rng):
    """Plain-prompt benchmark on 800 panel households: the 200 (first repeat) plus the 600 drawn the same way by
    llm_robust.py. No note condition exists for the 600, so only the plain prompt and the benchmark are compared.
    Population quantities (rho, R2, m(Z)) are the same as in scf(); their bootstrap is redrawn here."""
    pop = w.panel()
    d = pop.set_index("YY1")
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    prof = d.loc[ids]
    Zfull = scf_facts(prof)
    Z = Zfull[:, 1:]
    x1, x2 = prof.RISK07.values.astype(float), prof.RISK09.values.astype(float)
    rho, R2, bm = scf_population(pop)
    m = Zfull @ bm
    lam, lam_loose = (rho - R2) / (1 - R2), (RHO_LOOSE - R2) / (1 - R2)
    idx = rng.integers(0, len(ids), (B, len(ids)))
    popb = [scf_population(pop.iloc[rng.integers(0, len(pop), len(pop))]) for _ in range(B)]
    m6 = pd.DataFrame([x for x in lr.records() if x["exp"] == "more" and x.get("share") is not None])
    allr = pd.concat([r[r.rep == 0][["model", "id", "arm", "share"]], m6[["model", "id", "arm", "share"]]])
    out = {"n_households": len(ids), "models": {}}
    for mdl, g in allr.groupby("model"):
        t = g.pivot_table(index="id", columns="arm", values="share").reindex(ids)
        ok = t.notna().all(axis=1).values
        keep = np.flatnonzero(ok)
        A = (t.a07.values, t.a09.values)

        def one(i, lam_i, m_i):
            c, b, gg = fit_rule(A[0][i], A[1][i], x1[i], x2[i], Z[i])
            act = obs_stats(A[0][i], A[1][i])
            bn = bench_stats(c, b, gg, Z[i], x1[i], x2[i], m_i[i], lam_i)
            return np.array([*act, *bn, answer_swing(A[0][i], A[1][i], x1[i], x2[i]) / bn[0]])

        est, loose = one(keep, lam, m), one(keep, lam_loose, m)
        boot = []
        for k in range(B):
            i = np.resize(idx[k][ok[idx[k]]], len(keep))
            rb, R2b, bmb = popb[k]
            boot.append(one(i, (rb - R2b) / (1 - R2b), Zfull @ bmb))
        boot = np.array(boot)
        blk = lambda o: {k: {"est": float(est[o + j]), "ci95": ci(boot[:, o + j])} for j, k in enumerate(NAMES)}
        out["models"][mdl] = {"n": int(len(keep)), "actual_plain": blk(0), "benchmark": blk(4),
                              "excess_swing_plain_over_benchmark": {"est": float(est[8]), "ci95": ci(boot[:, 8])},
                              "benchmark_rho_0.6": {k: float(loose[4 + j]) for j, k in enumerate(NAMES)}}
    return out


# ---------- Basel-Berlin ----------

def bb_facts(loc, edu):
    return np.column_stack([np.ones(len(loc)), (np.asarray(loc) == "Basel").astype(float), np.asarray(edu, float)])


def bb(f, rng):
    main = pd.read_csv(os.path.join(w.DATA, "quest_scores.csv"))[["partid", "location", "edu", "SOEPfin"]].dropna()
    people = {}
    for p in fx.bb_people():  # one id appears twice in the main files; its two copies are averaged
        people.setdefault(p["id"], []).append(p)
    ids = list(people)
    first = [v[0] for v in people.values()]
    x1 = np.array([np.mean([q["SOEPfin_1"] for q in people[i]]) for i in ids]) - 1  # back to 0-10
    x2 = np.array([np.mean([q["SOEPfin_2"] for q in people[i]]) for i in ids]) - 1
    Zfull = bb_facts([p["loc"] for p in first], [p["edu"] for p in first])
    Z = Zfull[:, 1:]
    ones = np.ones(len(main))

    def population(i_main, i_people):
        R2, bm = r2(bb_facts(main.location.values[i_main], main.edu.values[i_main]),
                    main.SOEPfin.values[i_main].astype(float) - 1, ones[i_main])
        rho = np.corrcoef(x1[i_people], x2[i_people])[0, 1]
        return rho, R2, bm

    rho, R2, bm = population(np.arange(len(main)), np.arange(len(ids)))
    lam = (rho - R2) / (1 - R2)
    lam_loose = (RHO_LOOSE - R2) / (1 - R2)
    idx = rng.integers(0, len(ids), (B, len(ids)))
    popb = [population(rng.integers(0, len(main), len(main)), rng.integers(0, len(ids), len(ids))) for _ in range(B)]
    lam_b = np.array([(p[0] - p[1]) / (1 - p[1]) for p in popb])
    out = {"population": {"n_main": int(len(main)), "n_retest": int(len(ids)), "rho": float(rho), "R2_facts": float(R2),
                          "lam": float(lam), "lam_rho_0.6": float(lam_loose), "lam_ci95": ci(lam_b)}, "models": {}}
    for mdl in sorted(f.model.unique()):
        t = {c: f[(f.model == mdl) & (f.exp == f"bb_{c}")].pivot_table(index="id", columns="arm", values="share").reindex(ids)
             for c in ("rating", "note")}
        ok = np.all([t[c].notna().all(axis=1).values for c in t], axis=0)
        keep = np.flatnonzero(ok)
        A = (t["rating"].s1.values, t["rating"].s2.values)
        N = (t["note"].s1.values, t["note"].s2.values)

        def one(i, lam_i, m_i):
            c, b, g = fit_rule(A[0][i], A[1][i], x1[i], x2[i], Z[i])
            act = obs_stats(A[0][i], A[1][i])
            nt = obs_stats(N[0][i], N[1][i])
            bn = bench_stats(c, b, g, Z[i], x1[i], x2[i], m_i[i], lam_i)
            fitted = bench_stats(c, b, g, Z[i], x1[i], x2[i], m_i[i], 1.0)
            return np.array([*act, *nt, *bn, answer_swing(A[0][i], A[1][i], x1[i], x2[i]) / bn[0], b, fitted[0]])

        m = Zfull @ bm
        est = one(keep, lam, m)
        loose = one(keep, lam_loose, m)
        boot = []
        for k in range(B):
            i = np.resize(idx[k][ok[idx[k]]], len(keep))
            rb, R2b, bmb = popb[k]
            boot.append(one(i, (rb - R2b) / (1 - R2b), Zfull @ bmb))
        out["models"][mdl] = pack(est, np.array(boot), loose, len(keep))
    return out


NAMES = ["swing", "spread", "ratio", "mean"]


def pack(est, boot, loose, n):
    def blk(o):
        return {k: {"est": float(est[o + j]), "ci95": ci(boot[:, o + j])} for j, k in enumerate(NAMES)}
    return {"n": int(n), "actual_plain": blk(0), "actual_note": blk(4), "benchmark": blk(8),
            "excess_swing_plain_over_benchmark": {"est": float(est[12]), "ci95": ci(boot[:, 12])},
            "excess_swing_note_over_benchmark": {"est": float(est[4] / est[8]), "ci95": ci(boot[:, 4] / boot[:, 8])},
            "rule_pp_per_answer_unit": {"est": float(est[13]), "ci95": ci(boot[:, 13])},
            "fitted_rule_swing": {"est": float(est[14]), "ci95": ci(boot[:, 14])},
            "benchmark_rho_0.6": {k: float(loose[8 + j]) for j, k in enumerate(NAMES)}}


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def fmt(s, p=1):
    return f"{s['est']:.{p}f} [{s['ci95'][0]:.{p}f}, {s['ci95'][1]:.{p}f}]"


def show(out):
    for name, blk in out.items():
        if name in ("bootstrap_draws", "seed"):
            continue
        if name == "scf_800":
            print(f"\nscf_800 ({blk['n_households']} households, plain prompt only)")
            for m, v in blk["models"].items():
                print(f"{m:30s} swing {fmt(v['actual_plain']['swing'])} bench {fmt(v['benchmark']['swing'])} "
                      f"(rho 0.6: {v['benchmark_rho_0.6']['swing']:.1f}) ratio {fmt(v['actual_plain']['ratio'], 2)} "
                      f"bench {fmt(v['benchmark']['ratio'], 2)} excess {fmt(v['excess_swing_plain_over_benchmark'], 2)}")
            continue
        p = blk["population"]
        print(f"\n{name}: rho {p['rho']:.3f}, R2 of facts {p['R2_facts']:.3f}, lam {p['lam']:.3f} {p['lam_ci95']}, "
              f"lam at rho 0.6 {p['lam_rho_0.6']:.3f}")
        print(f"{'model':30s} {'swing plain':18s} {'swing note':18s} {'swing bench':18s} {'excess':16s} "
              f"{'ratio plain':18s} {'ratio note':18s} {'ratio bench':18s} {'mean pl/note/bench'}")
        for m, v in blk["models"].items():
            print(f"{m:30s} {fmt(v['actual_plain']['swing']):18s} {fmt(v['actual_note']['swing']):18s} "
                  f"{fmt(v['benchmark']['swing']):18s} {fmt(v['excess_swing_plain_over_benchmark'], 2):16s} "
                  f"{fmt(v['actual_plain']['ratio'], 2):18s} {fmt(v['actual_note']['ratio'], 2):18s} "
                  f"{fmt(v['benchmark']['ratio'], 2):18s} "
                  f"{v['actual_plain']['mean']['est']:.1f}/{v['actual_note']['mean']['est']:.1f}/{v['benchmark']['mean']['est']:.1f}")


def main():
    rng = np.random.default_rng(SEED)
    r = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    r = r[r.share.notna()]
    f = pd.DataFrame([json.loads(l) for l in open(fx.RAW)])
    f = lr.with_corrected_bb(f[f.share.notna()])
    out = {"bootstrap_draws": B, "seed": SEED, "scf": scf(r, f, rng), "basel_berlin": bb(f, rng),
           "scf_800": scf_800(r, np.random.default_rng(SEED + 800))}
    with open(os.path.join(ROOT, "results", "benchmark.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    show(out)


if __name__ == "__main__":
    main()
