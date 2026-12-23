"""How much of the change in answers is real? The same four-statement question in panels that ask it again and again.

Response error does not grow with the time between two interviews; real change does. So the correlation of a person's
answers, followed back to a gap of zero, is the reliability of the answer without real change, and what the correlation
loses from there to two years is real change:

  real share over two years = 1 - (1 - r(0)) / (1 - r(2)),

the share of the variance of the answer changes that is not response error. A change of mind that is reversed within
a year looks like response error here.

Data: retest correlations by pair of waves that Bagaini et al. (2025, Nature Human Behaviour) computed and published
(github.com/cdsbasel/temprisk, commit in fetch_data.py):
  HILDA   Australia, 18 waves between 2001 and 2021, all adults: 153 pairs of waves, 1 to 20 years apart (the main estimate)
  SHARE   Europe, people aged 50 and over: countries with at least 100 people about two and about six years apart
  PHF     Germany, three waves, 3 and 6 years apart
The curve is theirs too: r(t) = rel (change (stab^t - 1) + 1), here fitted by least squares weighted by the number of
people. Intervals: jackknife over waves, because the pairs share people and waves.

Run: python3 src/same_question_panels.py   (writes results/same_question_panels.json)
"""
import csv
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(ROOT, "data", "temprisk")
OUT = os.path.join(ROOT, "results", "same_question_panels.json")
QUESTION = "RISK_FIN_ORD4A"  # which statement comes closest to the financial risk you are willing to take: none, average, above average, substantial
MIN_N = 100


def pairs(name):
    """One row per pair of waves for one panel and country: all ages and genders together."""
    with open(os.path.join(FOLDER, f"{name}_retest_data.csv"), newline="") as f:
        rows = {(r["wave_id_t1"], r["wave_id_t2"]): dict(waves=(r["wave_id_t1"], r["wave_id_t2"]), years=(int(r["wave_year_t1"]), int(r["wave_year_t2"])),
                                                         gap=float(r["time_diff_mean"]), r=float(r["cor_pearson"]), n=int(r["n"]))
                for r in csv.DictReader(f) if r["varcode"] == QUESTION and r["gender_group"] == "all" and r["age_group"] == "10-90"}
    return [p for p in rows.values() if p["n"] >= MIN_N]


def curve(rows):
    """r(t) = a + b s^t with the smallest weighted squared error, over a grid of s; returns r(0), r(2) and (a, b, s)."""
    t, r, n = (np.array([p[k] for p in rows], float) for k in ("gap", "r", "n"))
    best = None
    for s in np.linspace(0.3, 0.995, 140):
        X = np.column_stack([np.ones_like(t), s ** t]) * np.sqrt(n)[:, None]
        c = np.linalg.lstsq(X, r * np.sqrt(n), rcond=None)[0]
        loss = float(((X @ c - r * np.sqrt(n)) ** 2).sum())
        if best is None or loss < best[0]:
            best = loss, s, *c
    _, s, a, b = best
    return a + b, a + b * s ** 2, (a, b, s)


def line(rows, longest):
    """The same from a straight line through the pairs up to `longest` years apart."""
    t, r, n = (np.array([p[k] for p in rows if p["gap"] <= longest], float) for k in ("gap", "r", "n"))
    slope, start = np.polyfit(t, r, 1, w=np.sqrt(n))
    return start, start + 2 * slope


def real_share(r0, r2):
    return 1 - (1 - r0) / (1 - r2)


def mean_r(rows):
    return float(np.average([p["r"] for p in rows], weights=[p["n"] for p in rows]))


def main():
    H = pairs("HILDA")
    r0, r2, fit = curve(H)
    waves = sorted({w for p in H for w in p["waves"]})
    jack = np.array([(lambda v: (v[0], real_share(v[0], v[1])))(curve([p for p in H if w not in p["waves"]])) for w in waves])
    se = np.sqrt((len(waves) - 1) / len(waves) * ((jack - jack.mean(0)) ** 2).sum(0))
    share = real_share(r0, r2)
    ci = lambda x, s: [float(x - 1.96 * s), float(x + 1.96 * s)]
    out = {"australia": {
        "n_pairs": len(H), "n_waves": len(waves), "n_min": min(p["n"] for p in H), "n_max": max(p["n"] for p in H),
        "pairs": [[p["gap"], p["r"]] for p in H], "curve": dict(zip(("a", "b", "s"), map(float, fit))),
        "r_by_gap": {str(g): {"r": mean_r(rows), "n_pairs": len(rows)} for g in range(1, 21) if (rows := [p for p in H if round(p["gap"]) == g])},
        "r0": {"est": float(r0), "ci95": ci(r0, se[0])}, "r2": float(r2), "real_share": {"est": float(share), "ci95": ci(share, se[1])},
        "real_share_from_line": {str(m): float(real_share(*line(H, m))) for m in (3.5, 5.5)},
        "two_years_by_start": {f"{a}-{b}": p["r"] for p in H for a, b in [p["years"]] if b - a == 2}}}

    # the US panel: all of the difference from the Australian correlation counted as real change
    with open(os.path.join(ROOT, "benchmark", "reference.json")) as f:
        us = json.load(f)
    with open(os.path.join(ROOT, "results", "scorecard.json")) as f:
        score = json.load(f)
    rho, R2 = us["rho"], us["R2"]
    models = [m for m in score if "real_share" in score[m] and "/" in m]
    ratio = lambda m, s: score[m]["excess"]["est"] * (rho - R2) / (1 - (1 - s) * (1 - rho) - R2)
    out["us"] = {"rho": rho, "real_share_at_most": float(real_share(r0, rho))}
    for k, s in (("at_australian_share", share), ("at_us_share", out["us"]["real_share_at_most"])):
        v = [ratio(m, s) for m in models]
        out["us"]["observed_over_benchmark_" + k] = {"min": min(v), "max": max(v), "n_models": len(v)}
    # the reliability at which each model's swing equals the benchmark's
    out["us"]["reliability_needed"] = {m: 1 - (1 - score[m]["real_share"]["est"]) * (1 - rho) for m in models}

    # other panels, two gaps each: a straight line
    europe = {}
    for path in sorted(glob.glob(os.path.join(FOLDER, "SHARE_*_retest_data.csv"))):
        name = os.path.basename(path)[:-len("_retest_data.csv")]
        rows = pairs(name)
        two, six = [p for p in rows if p["gap"] < 3], [p for p in rows if p["gap"] > 5]
        if two and six:
            europe[name[6:]] = {"two": mean_r(two), "six": mean_r(six), "gaps": [float(np.mean([p["gap"] for p in v])) for v in (two, six)], "n": [sum(p["n"] for p in v) for v in (two, six)]}
    two, six = (float(np.mean([v[k] for v in europe.values()])) for k in ("two", "six"))
    g2, g6 = np.mean([v["gaps"] for v in europe.values()], axis=0)
    slope = (six - two) / (g6 - g2)
    at = lambda t: two + slope * (t - g2)
    out["europe_50_plus"] = {"countries": europe, "two": two, "six": six, "real_share_from_line": float(real_share(at(0), at(2)))}
    G = pairs("PHF")
    out["germany"] = {"pairs": [{**p, "waves": list(p["waves"]), "years": list(p["years"])} for p in G], "real_share_from_line": float(real_share(*line(G, 99)))}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
