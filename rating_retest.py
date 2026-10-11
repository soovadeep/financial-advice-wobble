"""How noisy is the risk rating, and how much would that noise move LLM advice?

Data: the Berlin retest subsample of the Basel-Berlin Risk Study (OSF rce7g, data/retest_berlin/quest,
downloaded into data/retest_berlin on first run), and the Berlin and Basel retests pooled (the 171 people the
audit uses). Retest ids are the main-session id plus one.
Measures: retest correlation of the SOEP financial and general risk ratings and of the three investing
money questions (growth fund, conservative stock, government bonds); how far the financial rating moves
between sessions; and, using the LLM advisers' sensitivity from llm_audit_pilot.py (percentage points of
stock share per rating point), how far the advice for the same person would move from that change alone.

Run: python3 rating_retest.py   (writes rating-retest-results.json)
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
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
            "share_2plus": float((d >= 2).mean()), "share_3plus": float((d >= 3).mean())}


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
    with open(os.path.join(HERE, "llm-audit-results.json")) as f:
        audit = json.load(f)
    res["advice_change_pp"] = {}
    for who, slope in [(k, v["swing_pp"]["risk rating"][0] / 3) for k, v in audit["advisers"].items()] + \
                      [("real holdings", audit["revealed"]["swing_pp"]["risk rating"] / 3)]:
        ch = slope * d
        res["advice_change_pp"][who] = {"pp_per_point": float(slope), "mean": float(ch.mean()),
                                        "share_10pp_plus": float((ch >= 10).mean()),
                                        "p90": float(np.quantile(ch, 0.9))}
    print(json.dumps(res, indent=1))
    with open(os.path.join(HERE, "rating-retest-results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
