"""How stable is a household's stated risk willingness when the same person is asked again two years later?

Data: Federal Reserve SCF 2007-09 panel, public Stata file scf2009ps.zip (downloaded into data/ by
fetch_data.py, not committed). The four-level question (1 = substantial risk for substantial returns ... 4 = not
willing to take any financial risk) was asked in 2007 (X3014) and again in 2009 (P3014). Kept: implicate 1,
the same person answering both times (P9002 = 1), both answers valid. All statistics use the panel weight
P42001; 95% bootstrap intervals over households. Answers are recoded so that higher means more risk.

Caveat: the two interviews straddle the 2008 financial crisis, so part of any change can be a real change
in attitude rather than answer noise. The weighted mean barely moves, so most of the change is churn.

Run: python3 src/scf_panel_retest.py   (writes results/scf_panel_retest.json)
"""
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
URL = "https://www.federalreserve.gov/econres/files/scf2009ps.zip"


def fetch():
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "scf2009ps.zip")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
        with zipfile.ZipFile(path) as f:
            f.extractall(DATA)


def load():
    cols = ["Y1", "X3014", "P3014", "P9002", "P42001"]  # X: 2007 interview, P: 2009 interview
    d = pd.read_stata(os.path.join(DATA, "p09pi6.dta"), columns=cols, convert_categoricals=False)
    d = d[(d.Y1 % 10 == 1) & (d.P9002 == 1) & d.X3014.between(1, 4) & d.P3014.between(1, 4)]
    return 5 - d.X3014.values, 5 - d.P3014.values, d.P42001.values


def stats(a, b, w):
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    cov = np.average((a - ma) * (b - mb), weights=w)
    r = cov / np.sqrt(np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w))
    moved = np.abs(b - a)
    return {"retest_r": r, "mean_2007": ma, "mean_2009": mb,
            "share_changed": np.average(moved >= 1, weights=w), "share_moved_2plus": np.average(moved >= 2, weights=w)}


def main():
    fetch()
    a, b, w = load()
    est = stats(a, b, w)
    rng = np.random.default_rng(2027)
    boot = [stats(a[i], b[i], w[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(1000))]
    out = {"n": int(len(a)), "scale": "1 (not willing) to 4 (substantial risk)"}
    for k, v in est.items():
        out[k] = {"est": float(v), "ci95": [float(np.percentile([x[k] for x in boot], q)) for q in (2.5, 97.5)]}
    out["crosstab_2007_rows_2009_cols"] = pd.crosstab(a, b).values.tolist()
    with open(os.path.join(ROOT, "results", "scf_panel_retest.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k in est:
        print(f"{k:18s} {out[k]['est']:.3f}  [{out[k]['ci95'][0]:.3f}, {out[k]['ci95'][1]:.3f}]")
    print("n =", out["n"])


if __name__ == "__main__":
    main()
