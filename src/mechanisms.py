"""What drives the swing and the benchmark gap, from the recorded answers (no API calls).

1. Implied reliability: each model's plain-prompt swing on the 800 SCF households divided by its fitted rule's
   swing at face value (benchmark swing / lambda). A value near 1 means the model treats the answer as noise-free.
   Also the excess over the benchmark at other reliabilities, and the share of the 2007-09 answer-change variance
   that is noise if the answer's short-term reliability is rho: (1 - rho) / (1 - r), r the panel retest r.
2. Why the noise note raises average advice: mean advice by answer level with and without the note (SCF, first 200
   households, first repeat; Basel-Berlin, corrected rating, by rating band).
3. Age and wealth: on the response curves (100 SCF 2022 households, every answer 0-10, facts fixed), each
   household's slope of advice on the answer (averaged over models) by age band and wealth third; and, in the 800
   panel households, the share of answer changes that involve the most cautious level, by group.
4. Swing regression: each of the 800 panel households' swing (averaged over the seven models) regressed by OLS on
   age, net worth, income and education together (unweighted, since the profiles are a PPS draw), then also on the
   number of levels the answer moved and whether the change involves the most cautious level; net worth alone for
   comparison. Money in log10(1 + amount); 95% intervals from 2,000 household bootstrap draws (seed 2031).
5. Ordinal benchmark: the benchmark of benchmark.py redone on one latent scale. The four SCF answers are treated as
   coarse cuts of a continuous response x* = t* + e* (t* attitude, e* noise independent of t* and of the facts Z).
   On the 2,859 panel households with the panel weights: an ordered probit of the 2007 answer on Z gives
   m*(Z) = Z b and R2* = var(Z b) / (var(Z b) + 1); the weighted polychoric correlation of the 2007 and 2009
   answers gives rho* (two-step: thresholds from the margins); lam* = (rho* - R2*) / (1 - R2*). The model's input
   is the discrete answer, so each answer is placed on the latent scale by s = E[x* | answer, Z] (a truncated-normal
   mean), each model's advice rule is refitted as advice on s and the facts, and the benchmark adviser feeds that
   rule E[t* | answer, Z] = m* + lam* (s - m*), which is exact when t* and e* are normal given Z, because
   E[t* | x*, Z] is linear in x*. Excess = observed swing / benchmark swing on the 800 households. Intervals for
   rho*, R2* and lam* from 500 household bootstrap draws (seed 2032).

Run: python3 src/mechanisms.py   (writes results/mechanisms.json; reads results/benchmark.json)
"""
import json
import os
import statistics

import numpy as np
import pandas as pd

import benchmark as bmk
import llm_fix as fx
import llm_robust as lr
import llm_wobble as w
import who_bears as wb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def implied_reliability():
    b = json.load(open(os.path.join(ROOT, "results", "benchmark.json")))
    p = b["scf"]["population"]
    lam, R2, r = p["lam"], p["R2_facts"], p["rho"]
    implied = {}
    for m, v in b["scf_800"]["models"].items():
        face = v["benchmark"]["swing"]["est"] / lam
        implied[m] = v["actual_plain"]["swing"]["est"] / face
    lo, hi = min(implied.values()), max(implied.values())
    excess = {}
    for rho in (0.47, 0.57, 0.6, 0.68, 0.8):
        l = (rho - R2) / (1 - R2)
        excess[str(rho)] = {"lam": l, "excess_low": lo / l, "excess_high": hi / l, "noise_share_of_change": (1 - rho) / (1 - r)}
    return {"implied_lam": implied, "by_rho": excess}


def note_by_level():
    pop = w.panel().set_index("YY1")
    W = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    W = W[W.share.notna() & (W.rep == 0)]
    F = pd.DataFrame([json.loads(l) for l in open(fx.RAW)])
    F = F[F.share.notna() & (F.exp == "scf_note")]
    k = ["model", "id", "arm"]
    d = W[k + ["share"]].merge(F[k + ["share"]], on=k, suffixes=("_plain", "_note"))
    d["level"] = [pop.loc[i, "RISK07" if a == "a07" else "RISK09"] for i, a in zip(d.id, d.arm)]
    scf = {int(l): {"n": int(len(g)), "plain": float(g.share_plain.mean()), "note": float(g.share_note.mean())}
           for l, g in d.groupby("level")}
    ppl = {p["id"]: p for p in lr.bb_corrected_people()}
    R = pd.DataFrame([x for x in lr.records() if x["exp"] in ("bbfix_rating", "bbfix_note") and x.get("share") is not None])
    R["rating"] = [ppl[i][f"SOEPfin_{a[1]}"] for i, a in zip(R.id, R.arm)]
    p = R.pivot_table(index=["model", "id", "arm", "rating"], columns="exp", values="share").dropna().reset_index()
    p["band"] = pd.cut(p.rating, [-1, 2, 4, 6, 8, 10], labels=["0-2", "3-4", "5-6", "7-8", "9-10"]).astype(str)
    bb = {}
    for (m, band), g in p.groupby(["model", "band"]):
        bb.setdefault(m, {})[band] = {"n": int(len(g)), "plain": float(g.bbfix_rating.mean()), "note": float(g.bbfix_note.mean())}
    share_0_2 = float((p.drop_duplicates(["id", "arm"]).rating <= 2).mean())
    return {"scf_by_level_all_models": scf, "bb_by_band": bb, "bb_share_rating_0_to_2": share_0_2,
            "level_note": "SCF levels: 1 substantial risk ... 4 not willing to take any risk"}


def age_wealth():
    cp = pd.DataFrame(lr.curve_profiles()).set_index("id")
    R = pd.DataFrame([x for x in lr.records() if x["exp"] == "curve" and x.get("share") is not None])
    R["ans"] = R.arm.str[1:].astype(int)
    S = R.groupby(["model", "id"])[["ans", "share"]].apply(lambda g: np.polyfit(g.ans, g.share, 1)[0]).rename("slope")
    H = S.groupby("id").mean().to_frame().join(cp)
    q = H.networth.quantile([1 / 3, 2 / 3]).values
    H["wealth"] = pd.cut(H.networth, [-np.inf, q[0], q[1], np.inf], labels=["bottom third", "middle third", "top third"]).astype(str)
    H["age_band"] = pd.cut(H.age, [0, 39, 59, 200], labels=["under 40", "40 to 59", "60 and over"]).astype(str)
    at10 = R[R.ans == 10].groupby("id").share.mean()
    H["at10"] = at10
    curves = {g: {lev: {"n": int(len(x)), "pp_per_point": float(x.slope.mean()), "advice_at_10": float(x.at10.mean())}
                  for lev, x in H.groupby(g)} for g in ("age_band", "wealth")}
    pop = w.panel()
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    d = pop.set_index("YY1").loc[ids]
    G = wb.groups(d, pop)
    moved = (d.RISK09 != d.RISK07).values
    cautious = ((d.RISK09 == 4) | (d.RISK07 == 4)).values
    panel = {}
    for gname in ("net worth", "age"):
        lab = G[gname].values
        panel[gname] = {lev: {"share_changes_involving_level_4": float(cautious[moved & (lab == lev)].mean()),
                              "median_age": float(np.median(d.AGE07.values[lab == lev]))}
                        for lev in sorted(set(lab))}
    return {"curves": curves, "panel": panel}


def swing_regression(B=2000, seed=2031):
    pop = w.panel()
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    d = pop.set_index("YY1").loc[ids]
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    base = base[base.share.notna() & (base.rep == 0)]
    more = pd.DataFrame([x for x in lr.records() if x["exp"] == "more" and x.get("share") is not None])
    r = pd.concat([base[["model", "id", "arm", "share"]], more[["model", "id", "arm", "share"]]])
    sw = {m: (lambda t: (t.a09 - t.a07).abs().values)(g.pivot_table(index="id", columns="arm", values="share").reindex(ids))
          for m, g in r.groupby("model")}
    y = pd.DataFrame(sw, index=ids).mean(axis=1, skipna=True).values
    lg = lambda x: np.log10(1 + np.maximum(x, 0))
    facts = {"age, per 10 years": d.AGE07.values / 10, "net worth, per tenfold": lg(d.NETWORTH07.values),
             "income, per tenfold": lg(d.INCOME07.values), "education, per step (1-4)": d.EDCL07.values.astype(float)}
    dx = np.abs(d.RISK09.values - d.RISK07.values).astype(float)
    l4 = (((d.RISK09 == 4) | (d.RISK07 == 4)).values & (dx > 0)).astype(float)
    specs = {"net worth alone": {"net worth, per tenfold": facts["net worth, per tenfold"]},
             "facts together": facts,
             "facts and answer change": {**facts, "levels the answer moved": dx, "change involves most cautious level": l4}}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (B, len(y)))
    out = {"n_households": len(ids)}
    for name, cols in specs.items():
        X = np.column_stack([np.ones(len(y))] + list(cols.values()))
        fit = lambda i: np.linalg.lstsq(X[i], y[i], rcond=None)[0]
        b, bs = fit(slice(None)), np.array([fit(i) for i in idx])
        out[name] = {k: {"est": float(b[j + 1]), "ci95": [float(np.percentile(bs[:, j + 1], 2.5)), float(np.percentile(bs[:, j + 1], 97.5))]}
                     for j, k in enumerate(cols)}
    return out


def _phi(z):
    """Standard normal CDF (Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7)."""
    x = np.abs(z) / np.sqrt(2)
    t = 1 / (1 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return 0.5 * (1 + np.sign(z) * y)


def _pdf(z):
    return np.exp(-np.square(z) / 2) / np.sqrt(2 * np.pi)


def _bvn(a, b, r, n=4001):
    """P(X < a, Y < b) for a standard bivariate normal with correlation r."""
    if a == -np.inf or b == -np.inf:
        return 0.0
    if a == np.inf or b == np.inf:
        return float(_phi(np.array(min(a, b))))
    x = np.linspace(-9, a, n)
    f = _pdf(x) * _phi((b - r * x) / np.sqrt(1 - r * r))
    return float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(x)))


def _cuts(v, w, k=4):
    cum = np.cumsum([w[v == j].sum() for j in range(1, k + 1)]) / w.sum()
    return [statistics.NormalDist().inv_cdf(c) for c in cum[:-1]]


def polychoric(a, b, w, k=4):
    """Weighted two-step polychoric correlation of two ordinal answers coded 1..k (thresholds from the margins,
    then the correlation by maximum likelihood, golden-section search)."""
    ta, tb = [-np.inf] + _cuts(a, w, k) + [np.inf], [-np.inf] + _cuts(b, w, k) + [np.inf]
    n = np.array([[w[(a == i) & (b == j)].sum() for j in range(1, k + 1)] for i in range(1, k + 1)])

    def ll(r):
        F = np.array([[_bvn(x, y, r) for y in tb] for x in ta])
        p = F[1:, 1:] - F[:-1, 1:] - F[1:, :-1] + F[:-1, :-1]
        return float(np.sum(n * np.log(np.clip(p, 1e-300, None))))
    lo, hi, g = 0.0, 0.99, (np.sqrt(5) - 1) / 2
    for _ in range(40):
        c, d = hi - g * (hi - lo), lo + g * (hi - lo)
        lo, hi = (lo, d) if ll(c) > ll(d) else (c, hi)
    return (lo + hi) / 2


def ordered_probit(y, X, w, k=4, iters=200):
    """Weighted ordered probit of y (1..k) on X (no constant): slopes b and thresholds tau, by BHHH."""
    wn = w / w.mean()
    th = np.concatenate([np.zeros(X.shape[1]), _cuts(y, w, k)])
    for _ in range(iters):
        b, tau = th[:X.shape[1]], np.concatenate([[-np.inf], th[X.shape[1]:], [np.inf]])
        xb = X @ b
        hi, lo = tau[y] - xb, tau[y - 1] - xb
        p = np.clip(_phi(hi) - _phi(lo), 1e-12, None)
        fh, fl = np.where(np.isfinite(hi), _pdf(np.where(np.isfinite(hi), hi, 0)), 0), np.where(np.isfinite(lo), _pdf(np.where(np.isfinite(lo), lo, 0)), 0)
        G = np.zeros((len(y), len(th)))
        G[:, :X.shape[1]] = -X * ((fh - fl) / p)[:, None]
        for j in range(k - 1):
            G[:, X.shape[1] + j] = ((y == j + 1) * fh - (y == j + 2) * fl) / p
        g = (G * wn[:, None]).sum(0)
        step = np.linalg.solve((G * wn[:, None]).T @ G, g)
        th = th + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return th[:X.shape[1]], th[X.shape[1]:]


def _latent_population(pop):
    Z = bmk.scf_facts(pop)[:, 1:]
    mu, sd = Z.mean(0), Z.std(0)
    wt = pop.WGT09.values
    y07, y09 = pop.RISK07.values.astype(int), pop.RISK09.values.astype(int)
    b, tau = ordered_probit(y07, (Z - mu) / sd, wt)
    xb = ((Z - mu) / sd) @ b
    v = np.average((xb - np.average(xb, weights=wt)) ** 2, weights=wt)
    R2, rho = v / (v + 1), polychoric(y07, y09, wt)
    return {"rho": rho, "R2": R2, "lam": (rho - R2) / (1 - R2), "b": b, "tau": tau, "mu": mu, "sd": sd}


def ordinal_benchmark(B=500, seed=2032):
    pop = w.panel()
    P = _latent_population(pop)
    rng = np.random.default_rng(seed)
    boot = [_latent_population(pop.iloc[rng.integers(0, len(pop), len(pop))]) for _ in range(B)]
    d = pop.set_index("YY1")
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    prof = d.loc[ids]
    Z = bmk.scf_facts(prof)[:, 1:]
    m = ((Z - P["mu"]) / P["sd"]) @ P["b"]
    tau = np.concatenate([[-np.inf], P["tau"], [np.inf]])

    def score(y):
        hi, lo = tau[y] - m, tau[y - 1] - m
        fh = np.where(np.isfinite(hi), _pdf(np.where(np.isfinite(hi), hi, 0)), 0)
        fl = np.where(np.isfinite(lo), _pdf(np.where(np.isfinite(lo), lo, 0)), 0)
        return m + (fl - fh) / (_phi(hi) - _phi(lo))
    s1, s2 = score(prof.RISK07.values.astype(int)), score(prof.RISK09.values.astype(int))
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    m6 = pd.DataFrame([x for x in lr.records() if x["exp"] == "more" and x.get("share") is not None])
    allr = pd.concat([base[base.rep == 0][["model", "id", "arm", "share"]], m6[["model", "id", "arm", "share"]]])
    models = {}
    for mdl, g in allr.groupby("model"):
        t = g.pivot_table(index="id", columns="arm", values="share").reindex(ids)
        k = np.flatnonzero(t.notna().all(axis=1).values)
        a1, a2 = t.a07.values[k], t.a09.values[k]
        c, b, _ = bmk.fit_rule(a1, a2, s1[k], s2[k], Z[k])
        obs = float(np.mean(np.abs(a2 - a1)))
        face = float(np.mean(np.abs(b * (s2[k] - s1[k]))))
        models[mdl] = {"n": int(len(k)), "swing": obs, "rule_slope_latent": float(b), "swing_rule_face_value": face,
                       "swing_benchmark": P["lam"] * face, "implied_lam": obs / face, "excess": obs / (P["lam"] * face)}
    ci = lambda key: [float(np.percentile([x[key] for x in boot], q)) for q in (2.5, 97.5)]
    ex = [v["excess"] for v in models.values()]
    return {"n_population": int(len(pop)), "rho_latent": {"est": P["rho"], "ci95": ci("rho")},
            "R2_latent": {"est": P["R2"], "ci95": ci("R2")}, "lam_latent": {"est": P["lam"], "ci95": ci("lam")},
            "excess_range": [min(ex), max(ex)], "models": models}


def main():
    out = {"implied_reliability": implied_reliability(), "note_by_level": note_by_level(), "age_wealth": age_wealth(),
           "swing_regression": swing_regression(), "ordinal_benchmark": ordinal_benchmark()}
    with open(os.path.join(ROOT, "results", "mechanisms.json"), "w") as f:
        json.dump(out, f, indent=1)
    ir = out["implied_reliability"]
    print("implied lambda:", {m.split('/')[1]: round(v, 2) for m, v in ir["implied_lam"].items()})
    for rho, v in ir["by_rho"].items():
        print(f"  rho {rho}: excess {v['excess_low']:.2f}-{v['excess_high']:.2f}, noise share of change {v['noise_share_of_change']:.2f}")
    print("SCF note by level:", {k: (round(v['plain'], 1), round(v['note'], 1)) for k, v in out["note_by_level"]["scf_by_level_all_models"].items()})
    print("BB share rating 0-2:", round(out["note_by_level"]["bb_share_rating_0_to_2"], 2))
    print("curves:", json.dumps(out["age_wealth"]["curves"], indent=0))
    print("panel:", json.dumps(out["age_wealth"]["panel"], indent=0))
    o = out["ordinal_benchmark"]
    print(f"ordinal benchmark: rho* {o['rho_latent']['est']:.3f} {[round(c, 3) for c in o['rho_latent']['ci95']]}, "
          f"R2* {o['R2_latent']['est']:.3f}, lambda* {o['lam_latent']['est']:.3f} "
          f"{[round(c, 3) for c in o['lam_latent']['ci95']]}, excess {o['excess_range'][0]:.2f}-{o['excess_range'][1]:.2f}")
    print("  implied lambda*:", {m.split('/')[1]: round(v['implied_lam'], 2) for m, v in o["models"].items()})
    for spec, coefs in out["swing_regression"].items():
        if spec != "n_households":
            print(spec, {k: (round(v["est"], 2), [round(c, 2) for c in v["ci95"]]) for k, v in coefs.items()})


if __name__ == "__main__":
    main()
