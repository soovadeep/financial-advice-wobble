"""Do changes in a household's life explain why its risk answer changed? (no API calls)

Data: the 2,859 SCF 2007-09 panel households the audit draws from (llm_wobble.panel), panel weights.

1. Share of households whose answer changed, with and without each observed life change, and the mean shift of the
   answer in each group (higher = more risk).
2. How much of the change in the answer all observed changes explain together: weighted regression, in sample and
   10-fold held out (mean of five random splits).
3. Retest correlation and noise variance (1 - r) var(x) by age in 2007.

These checks are exploratory: they were chosen after the main audit's results were known. The panel's health item is
left out because it is identical in both waves for 98% of households, so it looks carried over. A change of mind that
leaves no trace in these variables cannot be seen here.

Intervals: 2,000 household bootstrap draws (seed 2027).

Run: python3 src/life_changes.py   (writes results/life_changes.json)
"""
import json
import os

import numpy as np
import pandas as pd

import llm_wobble as w

B = 2000
SEED = 2027


def wmean(x, wt):
    return float((x * wt).sum() / wt.sum())


def corr(a, b, wt):
    c = np.cov(a, b, aweights=wt)
    return float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]))


def summ(f, n, boot):
    """Estimate on all n households and its percentile interval over the bootstrap draws."""
    d = [f(i) for i in boot]
    return {"est": float(f(np.arange(n))), "ci95": [float(np.percentile(d, q)) for q in (2.5, 97.5)]}


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def events(d, income, wealth):
    """Observed changes between the two waves, one boolean per household."""
    ev = {"income moved over 25%": np.abs(income) > np.log(1.25),
          "net worth moved over 25%": np.abs(wealth) > .25,
          "marital status changed": (d.MARRIED07 != d.MARRIED09).values,
          "number of children changed": (d.KIDS07 != d.KIDS09).values,
          "work status changed": (d.OCCAT107 != d.OCCAT109).values,
          "home ownership changed": (d.HHOUSES07 != d.HHOUSES09).values}
    steady = [k for k in ev if k != "net worth moved over 25%"]
    ev["any change but net worth"] = np.any([ev[k] for k in steady], axis=0)
    ev["any change"] = ev["any change but net worth"] | ev["net worth moved over 25%"]
    ev["lost 40% or more of stock value"] = ((d.EQUITY07 > 5000) & (d.EQUITY09 < .6 * d.EQUITY07)).values
    return ev


def explained(d, income, wealth, change, changed, wt):
    """R2 of a weighted regression of the answer change on every observed change, in sample and held out."""
    x = pd.DataFrame({"income": income, "wealth": wealth, "log wealth": slog(d.NETWORTH09) - slog(d.NETWORTH07),
                      "assets": np.log(np.maximum(d.FIN09, 100) / np.maximum(d.FIN07, 100)),
                      "stock share": d.EQUITY09 / np.maximum(d.FIN09, 1) - d.EQUITY07 / np.maximum(d.FIN07, 1),
                      **{c: d[c + "09"] - d[c + "07"] for c in ("MARRIED", "KIDS", "HHOUSES", "HBUS", "LATE60", "USPELL")}})
    work = pd.get_dummies(d.OCCAT107.astype(str) + ">" + d.OCCAT109.astype(str)).astype(float)
    x = x.join(work.loc[:, work.sum() >= 25])
    n, s = len(d), np.sqrt(wt)
    z = np.c_[np.ones(n), ((x - x.mean()) / x.std()).values.astype(float)]
    fit = lambda t, y: np.linalg.lstsq(z[t] * s[t, None], y[t] * s[t], rcond=None)[0]
    r2 = lambda y, p: 1 - wmean((y - p) ** 2, wt) / wmean((y - wmean(y, wt)) ** 2, wt)
    out = {"n_variables": int(x.shape[1])}
    for name, y in (("signed change", change), ("changed at all", changed)):
        held = []
        for rep in range(5):
            order, p = np.random.default_rng(rep).permutation(n), np.zeros(n)
            for k in range(10):
                p[order[k::10]] = z[order[k::10]] @ fit(np.setdiff1d(order, order[k::10]), y)
            held.append(r2(y, p))
        out[name] = {"in_sample": float(r2(y, z @ fit(np.arange(n), y))), "held_out": float(np.mean(held))}
    return out


def by_age(d, r7, r9, wt, boot):
    age, n = d.AGE07.values, len(d)
    r = lambda i: corr(r7[i], r9[i], wt[i])
    noise = lambda i: (1 - r(i)) * float(np.cov(r7[i], aweights=wt[i]) + np.cov(r9[i], aweights=wt[i])) / 2
    out = {}
    for name, m in (("under 40", age < 40), ("40 and over", age >= 40), ("40 to 59", (age >= 40) & (age < 60)),
                    ("60 and over", age >= 60)):
        out[name] = {"n": int(m.sum()), "retest_r": summ(lambda i: r(i[m[i]]), n, boot),
                     "noise_variance": summ(lambda i: noise(i[m[i]]), n, boot)}
    y = age < 40
    out["under 40 minus 40 and over"] = {
        "retest_r": summ(lambda i: r(i[y[i]]) - r(i[~y[i]]), n, boot),
        "noise_variance": summ(lambda i: noise(i[y[i]]) - noise(i[~y[i]]), n, boot)}
    return out


def main():
    d = w.panel().reset_index(drop=True)
    n, wt = len(d), d.WGT09.values
    r7, r9 = 5 - d.RISK07.values, 5 - d.RISK09.values
    change, changed = (r9 - r7).astype(float), (r9 != r7).astype(float)
    income = np.log(np.maximum(d.INCOME09, 1000) / np.maximum(d.INCOME07, 1000)).values
    wealth = ((d.NETWORTH09 - d.NETWORTH07) / np.maximum(d.NETWORTH07.abs(), 10000)).clip(-3, 3).values
    rng = np.random.default_rng(SEED)
    boot = [rng.integers(0, n, n) for _ in range(B)]
    gap = lambda y, e: lambda i: wmean(y[i][e[i]], wt[i][e[i]]) - wmean(y[i][~e[i]], wt[i][~e[i]])
    out = {"n": n, "answer_changed": wmean(changed, wt), "events": {}}
    for k, e in events(d, income, wealth).items():
        out["events"][k] = {"share_with_event": wmean(e.astype(float), wt), "changed_with": wmean(changed[e], wt[e]),
                            "changed_without": wmean(changed[~e], wt[~e]), "gap": summ(gap(changed, e), n, boot),
                            "mean_shift": summ(gap(change, e), n, boot)}
    out["r2_all_changes"] = explained(d, income, wealth, change, changed, wt)
    out["by_age"] = by_age(d, r7, r9, wt, boot)
    with open(os.path.join(w.ROOT, "results", "life_changes.json"), "w") as f:
        json.dump(out, f, indent=1)
    show(out)


def show(out):
    f = lambda s: f"{s['est']:+.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
    print(f"n = {out['n']}; answer changed {out['answer_changed']:.3f}")
    for k, v in out["events"].items():
        print(f"{k:32s} has it {v['share_with_event']:.2f}  changed with {v['changed_with']:.3f} without "
              f"{v['changed_without']:.3f}  gap {f(v['gap'])}  mean shift {f(v['mean_shift'])}")
    print("R2 of all observed changes:", out["r2_all_changes"])
    for k, v in out["by_age"].items():
        print(f"{k:28s} n {v.get('n', '')}  r {f(v['retest_r'])}  noise {f(v['noise_variance'])}")


if __name__ == "__main__":
    main()
