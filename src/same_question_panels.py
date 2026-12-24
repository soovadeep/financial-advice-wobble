"""How much of the change in answers is real? A question with the same four statements in panels that ask it again and again.

Response error does not grow with the time between two interviews; real change does. So the correlation of a person's
answers, followed back to a gap of zero, is the reliability of the answer without real change, and what the correlation
loses from there to two years is real change:

  real share over two years = 1 - (1 - r(0)) / (1 - r(2)),

the share of the variance of the answer changes that is not response error. A change of mind that is reversed within
a year looks like response error here.

Data: retest correlations by pair of waves that Bagaini et al. (2025, Nature Human Behaviour) computed and published
(github.com/cdsbasel/temprisk, commit in fetch_data.py):
  HILDA   Australia, 18 waves between 2001 and 2021: 153 pairs of waves, 1 to 20 years apart (the main estimate). Each correlation
          uses everyone aged 18 to 90 who answered in both waves, unweighted; people who never have spare cash are left out
  SHARE   Europe, people aged 50 and over: countries with at least 100 people about two and about six years apart
  PHF     Germany, three waves, 3 and 6 years apart
The curve is theirs too: r(t) = rel (change (stab^t - 1) + 1), here fitted by least squares weighted by the number of
people. Intervals: jackknife over waves, because the pairs share people and waves; the whole fit is repeated without each wave.
`other_choices` repeats the estimate with rank correlations, intraclass correlations, shorter gaps, and a term for the calendar year or
for the share of people who did not answer again.

The US share is not estimated. The script gives the share that would follow if the US answers were as reliable as the Australian ones and
all of the remaining difference were real change. Its interval combines the draws of the US retest correlation (benchmark/reference.json)
with a normal draw of r(0).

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
QUESTION = "RISK_FIN_ORD4A"  # which statement comes closest to the financial risk you are willing to take with your spare cash: none, average, above average, substantial
MIN_N = 100


def pairs(name):
    """One row per pair of waves for one panel and country: all ages and genders together."""
    with open(os.path.join(FOLDER, f"{name}_retest_data.csv"), newline="") as f:
        rows = {(r["wave_id_t1"], r["wave_id_t2"]): dict(waves=(r["wave_id_t1"], r["wave_id_t2"]), years=(int(r["wave_year_t1"]), int(r["wave_year_t2"])),
                                                         gap=float(r["time_diff_mean"]), r=float(r["cor_pearson"]), n=int(r["n"]), rank=float(r["cor_spearman"]), icc=float(r["icc2_1"]),
                                                         missing=float(r["attrition_rate"]))
                for r in csv.DictReader(f) if r["varcode"] == QUESTION and r["gender_group"] == "all" and r["age_group"] == "10-90"}
    return [p for p in rows.values() if p["n"] >= MIN_N]


def curve(rows, key="r", term=None):
    """r(t) = a + b s^t with the smallest weighted squared error, over a grid of s; returns r(0), r(2) and (a, b, s). `term` adds one
    more variable, a function of the pair, held at its mean."""
    t, r, n = (np.array([p[k] for p in rows], float) for k in ("gap", key, "n"))
    more = [] if term is None else [np.array([term(p) for p in rows], float)]
    best = None
    for s in np.linspace(0.3, 0.995, 140):
        X = np.column_stack([np.ones_like(t), s ** t, *(x - x.mean() for x in more)]) * np.sqrt(n)[:, None]
        c = np.linalg.lstsq(X, r * np.sqrt(n), rcond=None)[0]
        loss = float(((X @ c - r * np.sqrt(n)) ** 2).sum())
        if best is None or loss < best[0]:
            best = loss, s, *c
    _, s, a, b, *_ = best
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

    A = out["australia"]
    A["other_choices"] = {k: float(real_share(*v[:2])) for k, v in {
        "rank correlation": curve(H, "rank"), "intraclass correlation": curve(H, "icc"), "gaps up to 10 years": curve([p for p in H if p["gap"] < 10.5]),
        "with the calendar year": curve(H, term=lambda p: sum(p["years"]) / 2), "with the share not answering again": curve(H, term=lambda p: p["missing"])}.items()}
    A["not_answering_again"] = {str(g): [f(p["missing"] for p in H if round(p["gap"]) == g) for f in (min, max)] for g in (1, 2, 10, 20)}

    # the US panel: all of the difference from the Australian correlation counted as real change
    with open(os.path.join(ROOT, "benchmark", "reference.json")) as f:
        us = json.load(f)
    with open(os.path.join(ROOT, "results", "scorecard.json")) as f:
        score = json.load(f)
    rho, R2 = us["rho"], us["R2"]
    models = [m for m in score if "real_share" in score[m] and "/" in m]
    ratio = lambda m, s: score[m]["excess"]["est"] * (rho - R2) / (1 - (1 - s) * (1 - rho) - R2)
    draws = real_share(np.random.default_rng(2084).normal(r0, se[0], len(us["rho_draws"])), np.array(us["rho_draws"]))
    out["us"] = {"rho": rho, "real_share_if_as_reliable": {"est": float(real_share(r0, rho)), "ci95": [float(q) for q in np.percentile(draws, (2.5, 97.5))]}}
    for k, s in (("at_australian_share", share), ("at_us_share", out["us"]["real_share_if_as_reliable"]["est"])):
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
    out["germany"] = {"pairs": [{"years": list(p["years"]), "gap": p["gap"], "r": p["r"], "n": p["n"]} for p in G], "real_share_from_line": float(real_share(*line(G, 99)))}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
