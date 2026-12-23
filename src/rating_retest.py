"""How noisy is the 0-10 financial risk rating when the same person rates themself again six months later?

Data: the Berlin retest subsample of the Basel-Berlin Risk Study (OSF rce7g, downloaded into data/retest_berlin
by fetch_data.py), and the Berlin and Basel retests pooled (the 171 people the audit uses). Retest ids are the
main-session id plus one.
Measures: retest correlation of the SOEP financial and general risk ratings and of the three investing
money questions (growth fund, conservative stock, government bonds), and how far the financial rating moves
between sessions.

Run: python3 src/rating_retest.py   (writes results/rating_retest.json)
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RETEST = os.path.join(DATA, "retest_berlin")
FILES = {"quest_scores.csv": "https://osf.io/download/a72nk/", "quest_raw.csv": "https://osf.io/download/786rx/"}
MONEY = ["DOSPERT_7", "DOSPERT_24", "DOSPERT_30"]


def fetch():
    os.makedirs(RETEST, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(RETEST, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)


def load(folder, shift):
    s = pd.read_csv(os.path.join(folder, "quest_scores.csv"))[["partid", "SOEPfin", "SOEP"]]
    r = pd.read_csv(os.path.join(folder, "quest_raw.csv"), usecols=["partid"] + MONEY)
    d = s.merge(r, on="partid")
    d["partid"] = d.partid - shift
    return d.apply(pd.to_numeric, errors="coerce")


def pooled():
    """The Basel and Berlin retests together: the 171 people the audit and the benchmark use (one person appears
    twice in the main files; their two copies are averaged, as in benchmark.py). Ratings stored 1-11, so
    differences and correlations are unaffected."""
    import llm_fix as fx
    people = {}
    for p in fx.bb_people():
        people.setdefault(p["id"], []).append(p)
    x1 = np.array([np.mean([q["SOEPfin_1"] for q in v]) for v in people.values()])
    x2 = np.array([np.mean([q["SOEPfin_2"] for q in v]) for v in people.values()])
    d = np.abs(x2 - x1)
    return {"n": len(people), "retest_r": float(np.corrcoef(x1, x2)[0, 1]),
            "share_changed": float((d >= 1).mean()), "share_2plus": float((d >= 2).mean()), "share_3plus": float((d >= 3).mean())}


def main():
    fetch()
    a, b = load(DATA, 0), load(RETEST, 1)
    m = a.merge(b, on="partid", suffixes=("_1", "_2")).dropna()
    res = {"n": int(len(m)), "retest_r": {}}
    for c in ["SOEPfin", "SOEP"] + MONEY:
        res["retest_r"][c] = float(np.corrcoef(m[c + "_1"], m[c + "_2"])[0, 1])
    z = lambda k, ks: sum((m[c + k] - a[c].mean()) / a[c].std() for c in ks) / len(ks)
    for name, ks in {"money3": MONEY, "fin_rating+money3": ["SOEPfin"] + MONEY}.items():
        res["retest_r"][name] = float(np.corrcoef(z("_1", ks), z("_2", ks))[0, 1])
    d = (m.SOEPfin_2 - m.SOEPfin_1).abs()
    res["fin_rating_change"] = {"mean_abs": float(d.mean()), "share_2plus": float((d >= 2).mean()),
                                "share_3plus": float((d >= 3).mean())}
    res["pooled_basel_berlin"] = pooled()
    print(json.dumps(res, indent=1))
    with open(os.path.join(ROOT, "results", "rating_retest.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
