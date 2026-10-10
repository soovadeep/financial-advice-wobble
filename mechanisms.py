"""Checks behind the paper's answers to reviewer questions, from the committed answers (no API calls).

1. Implied reliability: each model's plain-prompt swing on the 800 SCF households divided by its fitted rule's
   swing at face value (benchmark swing / lambda). A value near 1 means the model treats the answer as noise-free.
   Also the excess over the benchmark at other reliabilities, and the share of the 2007-09 answer-change variance
   that is noise if the answer's short-term reliability is rho: (1 - rho) / (1 - r), r the panel retest r.
2. Why the noise note raises average advice: mean advice by answer level with and without the note (SCF, first 200
   households, first repeat; Basel-Berlin, corrected rating, by rating band).
3. Age and wealth: on the response curves (100 SCF 2022 households, every answer 0-10, facts fixed), each
   household's slope of advice on the answer (averaged over models) by age band and wealth third; and, in the 800
   panel households, the share of answer changes that involve the most cautious level, by group.

Run: python3 mechanisms.py   (writes mechanisms-results.json)
"""
import json
import os

import numpy as np
import pandas as pd

import llm_robust as lr
import llm_wobble as w
import who_bears as wb

HERE = os.path.dirname(os.path.abspath(__file__))


def implied_reliability():
    b = json.load(open(os.path.join(HERE, "benchmark-results.json")))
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
    F = pd.DataFrame([json.loads(l) for l in open(os.path.join(HERE, "llm-fix", "raw.jsonl"))])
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


def main():
    out = {"implied_reliability": implied_reliability(), "note_by_level": note_by_level(), "age_wealth": age_wealth()}
    with open(os.path.join(HERE, "mechanisms-results.json"), "w") as f:
        json.dump(out, f, indent=1)
    ir = out["implied_reliability"]
    print("implied lambda:", {m.split('/')[1]: round(v, 2) for m, v in ir["implied_lam"].items()})
    for rho, v in ir["by_rho"].items():
        print(f"  rho {rho}: excess {v['excess_low']:.2f}-{v['excess_high']:.2f}, noise share of change {v['noise_share_of_change']:.2f}")
    print("SCF note by level:", {k: (round(v['plain'], 1), round(v['note'], 1)) for k, v in out["note_by_level"]["scf_by_level_all_models"].items()})
    print("BB share rating 0-2:", round(out["note_by_level"]["bb_share_rating_0_to_2"], 2))
    print("curves:", json.dumps(out["age_wealth"]["curves"], indent=0))
    print("panel:", json.dumps(out["age_wealth"]["panel"], indent=0))


if __name__ == "__main__":
    main()
