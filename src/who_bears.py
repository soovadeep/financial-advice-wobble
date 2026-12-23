"""Who bears the wobble: advice swing by household group, from the recorded answers (no API calls).

Exposure: the share of panel households (weighted by the panel weight, all 2,859) whose risk answer changed
between 2007 and 2009, by group. Consequence: the mean change in recommended stock share between a household's
two answers (the swing; for all models also in dollars of the household's financial assets), on the 800 profiles (llm_wobble.py's 200, first repeat, plus llm_robust.py's 600), by
group; plain means, since the profiles are a PPS draw. "All models" averages each household's swing over the
seven models. Groups use 2007 values: net worth and income terciles (weighted cut points on the panel), age
band, education. Intervals: 2,000 household bootstrap draws (seed 2027); the panel exposure is bootstrapped
over the 2,859 households.

Run: python3 src/who_bears.py   (writes results/who_bears.json)
"""
import json
import os

import numpy as np
import pandas as pd

import llm_robust as lr
import llm_wobble as w

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 2000
SEED = 2027
EDU = {1: "no high school diploma", 2: "high school diploma", 3: "some college", 4: "bachelor's degree or higher"}


def wq(x, wt, qs):
    o = np.argsort(x)
    c = np.cumsum(wt[o]) / wt.sum()
    return [x[o][np.searchsorted(c, q)] for q in qs]


def groups(d, pop):
    out = {}
    for col, name in (("NETWORTH07", "net worth"), ("INCOME07", "income")):
        lo, hi = wq(pop[col].values, pop.WGT09.values, [1 / 3, 2 / 3])
        out[name] = pd.cut(d[col], [-np.inf, lo, hi, np.inf], labels=["bottom third", "middle third", "top third"]).astype(str)
    out["age"] = pd.cut(d.AGE07, [0, 39, 59, 200], labels=["under 40", "40 to 59", "60 and over"]).astype(str)
    out["education"] = d.EDCL07.map(EDU)
    return out


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    rng = np.random.default_rng(SEED)
    pop = w.panel()
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    d = pop.set_index("YY1").loc[ids]
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    base = base[base.share.notna() & (base.rep == 0)]
    more = pd.DataFrame([x for x in lr.records() if x["exp"] == "more" and x.get("share") is not None])
    r = pd.concat([base[["model", "id", "arm", "share"]], more[["model", "id", "arm", "share"]]])
    sw = {}
    for m, g in r.groupby("model"):
        t = g.pivot_table(index="id", columns="arm", values="share").reindex(ids)
        sw[m] = (t.a09 - t.a07).abs().values
    S = pd.DataFrame(sw, index=ids)
    S["all models"] = S.mean(axis=1, skipna=True)
    moved = (d.RISK09 != d.RISK07).values
    dollars = S["all models"].values / 100 * np.array([w.rnd(x) for x in d.FIN07])
    G, Gp = groups(d, pop), groups(pop.set_index("YY1"), pop)
    wt, chg = pop.WGT09.values, (pop.RISK09 != pop.RISK07).values
    idx = rng.integers(0, len(ids), (B, len(ids)))
    pidx = rng.integers(0, len(pop), (B, len(pop)))
    out = {"n_households": len(ids), "groups": {}}
    for gname, lab in G.items():
        labp = Gp[gname].values
        res = {}
        for level in sorted(set(lab.dropna())):
            inn = (lab == level).values
            innp = labp == level
            row = {"n_profiles": int(inn.sum()),
                   "share_answer_changed": {"est": float(np.average(chg[innp], weights=wt[innp])),
                                            "ci95": ci([np.average(chg[i][innp[i]], weights=wt[i][innp[i]]) for i in pidx])}}
            for col in S.columns:
                v = S[col].values
                ok = inn & ~np.isnan(v)
                okc = ok & moved
                bs = [np.nanmean(np.where(ok[i], v[i], np.nan)) for i in idx]
                row[col] = {"swing_pp": {"est": float(v[ok].mean()), "ci95": ci(bs)},
                            "swing_if_changed_pp": float(v[okc].mean())}
            row["all models"]["swing_usd"] = {"est": float(dollars[inn].mean()), "ci95": ci([dollars[i][inn[i]].mean() for i in idx])}
            res[level] = row
        out["groups"][gname] = res
    with open(os.path.join(ROOT, "results", "who_bears.json"), "w") as f:
        json.dump(out, f, indent=1)
    for gname, res in out["groups"].items():
        print(f"\n{gname}")
        for level, row in res.items():
            a = row["all models"]
            print(f"  {level:28s} n {row['n_profiles']:3d}  changed {100 * row['share_answer_changed']['est']:4.1f}%  "
                  f"swing {a['swing_pp']['est']:5.1f} [{a['swing_pp']['ci95'][0]:.1f}, {a['swing_pp']['ci95'][1]:.1f}]  "
                  f"if changed {a['swing_if_changed_pp']:5.1f}  range across models "
                  f"{min(row[m]['swing_pp']['est'] for m in sw):.1f}-{max(row[m]['swing_pp']['est'] for m in sw):.1f}")


if __name__ == "__main__":
    main()
