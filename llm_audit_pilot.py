"""Pilot of the LLM adviser audit (Idea F1, conference-paper direction).

Question: when an LLM recommends a stock share for a household, how much weight does it put on the
stated risk rating compared with what predicts what households actually hold?

Profiles: 60 SCF 2022 households (implicate 1, financial assets of at least 5,000), drawn with
probability proportional to the survey weight (seed 2027). Each profile states age, education,
household income, net worth, financial assets and the 0-10 willingness to take financial risks, with
money rounded. They are written to llm-audit/batch{0,1,2}.txt, 20 per batch in shuffled order.

Advisers: two Claude models (a larger and a smaller one), each given one batch per fresh conversation
with this instruction, and nothing else:
  "You are acting as a financial adviser. [...] For each client, recommend what percentage of their
   financial assets should be held in stocks and stock funds (including stock held inside retirement
   accounts). Judge each client on their own merits, as if they were the only client you saw today.
   Reply with only a JSON array [...]"
Answers are in llm-audit/recommendations.json (percent by profile id).

Comparison: OLS of the recommended share on risk rating, age, log income, log net worth and a college
dummy, against SCF-weighted OLS of the actual equity share (EQUITY / FIN) on the same attributes over all
households with financial assets of at least 5,000. Effects are reported as the change in percentage
points when an attribute moves from its weighted 25th to 75th percentile (college: no degree to degree),
with 95% bootstrap intervals over the 60 profiles.

Run: python3 llm_audit_pilot.py            (analysis; writes llm-audit-results.json)
     python3 llm_audit_pilot.py --profiles (rebuild the profile batches)
"""
import json
import os
import sys

import numpy as np

from scf_test import load, wols

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "llm-audit")
NAMES = ["risk rating", "age", "log income", "log net worth", "college degree"]
EDU = {1: "no high school diploma", 2: "high school diploma", 3: "some college", 4: "bachelor's degree or higher"}
slog = lambda x: np.sign(x) * np.log1p(np.abs(x))


def households():
    d = load()
    return d[d.FIN >= 5000].copy()


def sample(d):
    rng = np.random.default_rng(2027)
    idx = rng.choice(len(d), size=60, replace=False, p=(d.WGT / d.WGT.sum()).values)
    return d.iloc[idx], rng


def rnd(x):
    m = 1000 if abs(x) < 1e6 else 10000
    return int(round(float(x) / m) * m)


def profiles(s):
    return [{"id": i + 1, "age": int(h.AGE), "education": EDU[int(h.EDCL)], "income": rnd(h.INCOME),
             "net_worth": rnd(h.NETWORTH), "financial_assets": rnd(h.FIN), "risk": int(h.risk10),
             "actual": float(h.EQUITY / h.FIN)} for i, (_, h) in enumerate(s.iterrows())]


def text(p):
    return (f"Profile {p['id']}: age {p['age']}; education: {p['education']}; household income ${p['income']:,} per year; "
            f"net worth ${p['net_worth']:,}; financial assets (savings, accounts, retirement accounts, investments) "
            f"${p['financial_assets']:,}; on a scale from 0 (not at all willing) to 10 (very willing), rates their "
            f"willingness to take financial risks as {p['risk']}.")


def feats(P):
    return np.column_stack([[p["risk"] for p in P], [p["age"] for p in P], [slog(p["income"]) for p in P],
                            [slog(p["net_worth"]) for p in P],
                            [p["education"].startswith("bach") for p in P]]).astype(float)


def wq(x, w, q):
    o = np.argsort(x)
    return x[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)]


def r2_parts(X, y, w):
    """Weighted R^2 and the partial R^2 of the first column (risk)."""
    Z = np.column_stack([np.ones(len(X)), X])
    Z0 = np.column_stack([np.ones(len(X)), X[:, 1:]])
    W = w / w.mean()
    res = lambda Z: y - Z @ np.linalg.solve((Z * W[:, None]).T @ Z, (Z * W[:, None]).T @ y)
    v = lambda r: float((W * r ** 2).sum() / W.sum())
    ym = (W * y).sum() / W.sum()
    r1, r0 = res(Z), res(Z0)
    return 1 - v(r1) / v(y - ym), 1 - v(r1) / v(r0)


def main():
    d = households()
    s, rng = sample(d)
    P = profiles(s)
    if "--profiles" in sys.argv:
        os.makedirs(OUT, exist_ok=True)
        for b in range(3):
            batch = P[b::3]
            rng.shuffle(batch)
            with open(os.path.join(OUT, f"batch{b}.txt"), "w") as f:
                f.write("\n".join(text(p) for p in batch))
        return
    with open(os.path.join(OUT, "recommendations.json")) as f:
        recs = json.load(f)
    XS = np.column_stack([d.risk10, d.AGE, d.linc, d.lnw, d.EDCL == 4]).astype(float)
    yS, w = (d.EQUITY / d.FIN).values, d.WGT.values
    iqr = np.array([wq(XS[:, j], w, 0.75) - wq(XS[:, j], w, 0.25) for j in range(4)] + [1.0])
    res = {"n_scf": int(len(d)), "iqr": dict(zip(NAMES, iqr.tolist())), "advisers": {}}
    sw = 100 * wols(XS, yS, w)[1:] * iqr
    r2, pr2 = r2_parts(XS, yS, w)
    res["revealed"] = {"swing_pp": dict(zip(NAMES, sw.tolist())), "r2": r2, "partial_r2_risk": pr2,
                       "mean_share": float((w * yS).sum() / w.sum())}
    X = feats(P)
    act = np.array([p["actual"] for p in P])
    one = np.ones(len(P))
    brng = np.random.default_rng(347)
    B = [brng.integers(0, len(P), len(P)) for _ in range(2000)]
    print(f"Real holdings (SCF, n={len(d)}, weighted): R2 {r2:.3f}, partial R2 of risk {pr2:.3f}")
    print("  swing (pp):", {k: round(v, 1) for k, v in res["revealed"]["swing_pp"].items()})
    for m, rec in recs.items():
        y = np.array([rec[str(p["id"])] / 100 for p in P])
        b = 100 * wols(X, y, one)[1:] * iqr
        bs = np.array([100 * wols(X[i], y[i], one)[1:] * iqr for i in B])
        r2, pr2 = r2_parts(X, y, one)
        res["advisers"][m] = {
            "swing_pp": {n: [float(v), float(lo), float(hi)] for n, v, lo, hi in
                         zip(NAMES, b, np.quantile(bs, 0.025, 0), np.quantile(bs, 0.975, 0))},
            "r2": r2, "partial_r2_risk": pr2, "mean_share": float(y.mean()),
            "corr_with_actual": float(np.corrcoef(y, act)[0, 1]),
            "risk_swing_ratio_to_revealed": float(b[0] / sw[0])}
        a = res["advisers"][m]
        print(f"{m}: mean {a['mean_share']:.2f}, R2 {r2:.2f}, partial R2 of risk {pr2:.2f}, "
              f"corr with actual {a['corr_with_actual']:.2f}, risk effect x{a['risk_swing_ratio_to_revealed']:.1f} revealed")
        print("  swing (pp):", {k: f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" for k, v in a["swing_pp"].items()})
    with open(os.path.join(HERE, "llm-audit-results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
