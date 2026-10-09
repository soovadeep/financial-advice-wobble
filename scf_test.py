"""Survey of Consumer Finances test: does stated risk willingness track what households hold?

Data: Federal Reserve SCF 2022 public files (downloaded into ./data on first run, not committed):
  scfp2022excel.zip  summary extract (holdings, demographics, weights)
  scf2022s.zip       full public data, read only for the two risk questions
Self-report: X7557, willingness to take financial risks on 0-10 (SCF codes 0 as -1), and X3014, the
older four-level question (1 = substantial risk for substantial returns ... 4 = not willing).
Outcomes: owns stocks directly (HSTOCKS); owns any equity, including retirement accounts (HEQUITY);
equity share of financial assets (EQUITY / FIN) among households with financial assets.
Predictor sets: demo (age, age squared, log income, log net worth, education), self (the two risk
questions), demo+self. Implicate 1 only; 5-fold cross-fitting by household; all fits and metrics use
the SCF weights. Binary outcomes: weighted AUC; share: weighted out-of-sample R^2. 95% bootstrap
intervals over households for the gain from adding the self-report to demographics.

Run: python3 scf_test.py   (writes scf-results.json)
"""
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BASE = "https://www.federalreserve.gov/econres/files/"


def fetch():
    os.makedirs(DATA, exist_ok=True)
    for z in ("scfp2022excel.zip", "scf2022s.zip"):
        path = os.path.join(DATA, z)
        if not os.path.exists(path):
            urllib.request.urlretrieve(BASE + z, path)
            with zipfile.ZipFile(path) as f:
                f.extractall(DATA)


def load():
    s = pd.read_csv(os.path.join(DATA, "SCFP2022.csv"),
                    usecols=["YY1", "Y1", "WGT", "AGE", "EDCL", "INCOME", "NETWORTH", "FIN", "EQUITY", "HEQUITY", "HSTOCKS"])
    f = pd.read_stata(os.path.join(DATA, "p22i6.dta"), columns=["y1", "x7557", "x3014"], convert_categoricals=False)
    d = s.merge(f, left_on="Y1", right_on="y1")
    d = d[d.Y1 % 10 == 1].copy()  # implicate 1
    d["risk10"] = d.x7557.clip(lower=0)
    slog = lambda x: np.sign(x) * np.log1p(np.abs(x))
    d["linc"] = slog(d.INCOME)
    d["lnw"] = slog(d.NETWORTH)
    d["age2"] = d.AGE ** 2
    return d


def wlogit(X, y, w, lam=1e-3):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    w = w / w.mean()
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        g = X.T @ (w * (p - y)) + lam * np.r_[0, b[1:]]
        H = (X * (w * p * (1 - p))[:, None]).T @ X + lam * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-9:
            break
    return b


def wols(X, y, w):
    X = np.column_stack([np.ones(len(X)), X])
    W = w / w.mean()
    return np.linalg.solve((X * W[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]), (X * W[:, None]).T @ y)


def wauc(y, p, w):
    o = np.argsort(p)
    y, p, w = y[o], p[o], w[o]
    pos, neg = w * y, w * (1 - y)
    cneg = np.cumsum(neg) - neg  # negative weight strictly below (ties handled approximately)
    return float((pos * (cneg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def wr2(y, yhat, w):
    m = np.average(y, weights=w)
    return float(1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - m) ** 2))


def design(d, cols):
    parts = []
    for c in cols:
        if c in ("EDCL", "x3014"):
            parts.append(pd.get_dummies(d[c], prefix=c, drop_first=True).astype(float).values)
        else:
            v = d[c].values.astype(float)
            parts.append(((v - v.mean()) / v.std())[:, None])
    return np.column_stack(parts)


def main():
    fetch()
    d = load()
    rng = np.random.default_rng(329)
    sets = {"demo": ["AGE", "age2", "linc", "lnw", "EDCL"], "self": ["risk10", "x3014"],
            "demo+self": ["AGE", "age2", "linc", "lnw", "EDCL", "risk10", "x3014"],
            "risk10 only": ["risk10"]}
    res = {"n_households": int(len(d)),
           "weighted_mean_risk10": float(np.average(d.risk10, weights=d.WGT))}
    outcomes = {"owns_stocks": ("HSTOCKS", None), "owns_equity": ("HEQUITY", None), "equity_share": ("share", d.FIN > 0)}
    d["share"] = np.where(d.FIN > 0, d.EQUITY / d.FIN.where(d.FIN > 0, 1), np.nan)
    for name, (col, mask) in outcomes.items():
        dd = d if mask is None else d[mask.values]
        y = dd[col].values.astype(float)
        w = dd.WGT.values
        fold = rng.permutation(len(dd)) % 5
        preds = {}
        for s, cols in sets.items():
            X = design(dd, cols)
            p = np.zeros(len(y))
            for f in range(5):
                tr, te = fold != f, fold == f
                if name == "equity_share":
                    p[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ wols(X[tr], y[tr], w[tr])
                else:
                    b = wlogit(X[tr], y[tr], w[tr])
                    p[te] = 1 / (1 + np.exp(-np.column_stack([np.ones(te.sum()), X[te]]) @ b))
            preds[s] = p
        metric = wr2 if name == "equity_share" else wauc
        r = {"n": int(len(y)), "weighted_mean": float(np.average(y, weights=w)),
             "metric": "weighted R2" if name == "equity_share" else "weighted AUC",
             "scores": {s: metric(y, p, w) for s, p in preds.items()}}
        gains = []
        for _ in range(1000):
            b = rng.integers(0, len(y), len(y))
            gains.append(metric(y[b], preds["demo+self"][b], w[b]) - metric(y[b], preds["demo"][b], w[b]))
        r["gain_self_over_demo"] = [r["scores"]["demo+self"] - r["scores"]["demo"],
                                    float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))]
        res[name] = r
        print(name, f"n={r['n']} mean={r['weighted_mean']:.3f}", {k: round(v, 3) for k, v in r["scores"].items()},
              "gain", [round(x, 3) for x in r["gain_self_over_demo"]])
    with open(os.path.join(HERE, "scf-results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
