"""Bootstrap 95% intervals for the LLM wobble and fix results, from the committed raw answers (no API calls).

Households (SCF panel) or people (Basel-Berlin) are resampled with replacement, B = 2000 draws, the same
draws for every model so that model-to-model and condition-to-condition differences are paired. Intervals
are percentile intervals. Real holdings are bootstrapped separately over all 2,859 panel households.

Two estimators are reported for the SCF profiles:
  committed   the estimators in llm_wobble.py / llm_fix.py: means weighted by the panel weight, the pp-per-level
              slope and the spread unweighted. Reproduces the committed result files.
  unweighted  plain means over the 200 households. The 200 were already drawn with probability
              proportional to the panel weight (llm_wobble.profiles), so the plain mean is the
              design-consistent estimate of the population mean; weighting again counts the weight twice.
              This is the estimator the paper should use.
Basel-Berlin people carry no weights, so the two estimators agree there. One Basel-Berlin id appears twice in
the main-session files (65053301, with one money answer differing); as in llm_fix.analyze, its answers are
averaged, giving 171 people. In the fix comparisons a household or person is kept only if every condition
compared has both answers (198 to 200 SCF households, 171 people), so that differences are paired; llm_fix.py
uses whatever each condition has, which moves a few estimates by under 0.1 pp.

The block wobble_scf_800 repeats the main wobble statistics on 800 panel households: the 200 above (first
repeat only, so that every household has one answer per arm) plus the 600 drawn the same way by llm_robust.py
(llm-robust/raw.jsonl, experiment "more"). It uses its own bootstrap draws, so the other blocks are unchanged.

Basel-Berlin answers: by default the corrected rerun (llm_robust.py bbfix: same prompts with the 0-10 rating,
which llm_fix.py showed one point high); --bb-original uses llm_fix.py's answers and writes nothing.

Run: python3 error_bars.py   (writes error-bars-results.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import llm_fix as fx
import llm_robust as lr
import llm_wobble as w

HERE = os.path.dirname(os.path.abspath(__file__))
BB_ORIGINAL = "--bb-original" in sys.argv  # use llm_fix.py's Basel-Berlin answers (rating shown one point high)
B = 2000
SEED = 2027


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def summ(est, boot):
    return {"est": float(est), "ci95": ci(boot)}


def wm(x, wt, axis=-1):
    return np.sum(x * wt, axis=axis) / np.sum(wt, axis=axis)


def slope(x, y, wt):
    """Weighted OLS slope of y on x (with intercept) along the last axis; matches np.polyfit when wt = 1."""
    mx, my = wm(x, wt)[..., None], wm(y, wt)[..., None]
    return wm((x - mx) * (y - my), wt) / wm((x - mx) ** 2, wt)


def load():
    r = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    r = r[r.share.notna()]
    f = pd.DataFrame([json.loads(l) for l in open(fx.RAW)])
    f = f[f.share.notna()]
    if not BB_ORIGINAL:
        f = lr.with_corrected_bb(f)
    return r, f


def wobble_arrays(r, ids):
    """Per model: mean advice per (household, arm) over the two repeats, and the repeat-to-repeat gap."""
    out = {}
    for m, g in r.groupby("model"):
        a = g.groupby(["id", "arm"]).share.mean().unstack().reindex(ids)
        rep = g.pivot_table(index=["id", "arm"], columns="rep", values="share")
        own = (rep[0] - rep[1]).abs().unstack().reindex(ids)  # NaN where a repeat is missing
        out[m] = {"a07": a.a07.values, "a09": a.a09.values, "own": own.values}
    return out


def scf_wobble(r, d, ids, idx):
    moved = (d.loc[ids, "RISK09"] - d.loc[ids, "RISK07"]).values.astype(float)
    wt = d.loc[ids, "WGT09"].values
    arrs = wobble_arrays(r, ids)
    res = {}
    for m, a in arrs.items():
        ok = ~(np.isnan(a["a07"]) | np.isnan(a["a09"]))
        diff = np.where(ok, a["a09"] - a["a07"], 0.0)
        own = a["own"]
        res[m] = {}
        one = ok.astype(float)
        for name, wv in (("committed", wt * ok), ("unweighted", one)):
            W = wv[idx]
            D, M = diff[idx], moved[idx]
            ch = (M != 0) * W
            stat = {
                "swing_pp": (wm(np.abs(diff), wv), wm(np.abs(D), W)),
                "swing_if_answer_changed_pp": (wm(np.abs(diff), wv * (moved != 0)), wm(np.abs(D), ch)),
                "share_20pp_plus": (wm(np.abs(diff) >= 20, wv), wm(np.abs(D) >= 20, W)),
                "pp_per_level": (slope(moved, -diff, one), slope(M, -D, one[idx])),
            }
            res[m][name] = {k: summ(*v) for k, v in stat.items()}
        # Same prompt asked twice: unweighted mean over (household, arm) pairs, as in llm_wobble.analyze.
        okown = ~np.isnan(own)
        o = np.where(okown, own, 0.0)
        est = o.sum() / okown.sum()
        boot = o[idx].sum(axis=(1, 2)) / okown[idx].sum(axis=(1, 2))
        res[m]["same_prompt_twice_pp"] = summ(est, boot)
    return res


def holdings_boot(rng):
    d = w.panel()
    slog = lambda x: np.sign(x) * np.log1p(np.abs(x))
    X = np.column_stack([np.ones(len(d)), d.RISK07, d.AGE07, d.AGE07 ** 2, slog(d.INCOME07), slog(d.NETWORTH07), d.EDCL07])
    y = 100 * (d.EQUITY07 / d.FIN07).clip(0, 1).values
    wt = d.WGT09.values
    moved = (d.RISK09 - d.RISK07).values

    def fit(i):
        sw = np.sqrt(wt[i])[:, None]
        b = np.linalg.lstsq(X[i] * sw, y[i] * sw[:, 0], rcond=None)[0]
        return -b[1], wm(np.abs(b[1] * moved[i]), wt[i])

    est = fit(np.arange(len(d)))
    boot = np.array([fit(rng.integers(0, len(d), len(d))) for _ in range(B)])
    return ({"pp_per_level": summ(est[0], boot[:, 0]), "swing_pp": summ(est[1], boot[:, 1]), "n_households": int(len(d))},
            boot[:, 0])


def scf_wobble_800(r, d, hold, hold_boot, rng):
    """Swing, swing if the answer changed, share moved 20 pp or more, pp per level and amplification over real
    holdings, on 800 households with one answer per arm; plain means."""
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    m6 = pd.DataFrame([x for x in lr.records() if x["exp"] == "more" and x.get("share") is not None])
    allr = pd.concat([r[r.rep == 0][["model", "id", "arm", "share"]], m6[["model", "id", "arm", "share"]]])
    moved = (d.loc[ids, "RISK09"] - d.loc[ids, "RISK07"]).values.astype(float)
    idx = rng.integers(0, len(ids), (B, len(ids)))
    res = {}
    for m, g in allr.groupby("model"):
        t = g.pivot_table(index="id", columns="arm", values="share").reindex(ids)
        ok = t.notna().all(axis=1).values
        diff = np.where(ok, t.a09.values - t.a07.values, 0.0)
        one = ok.astype(float)
        D, M, W = diff[idx], moved[idx], one[idx]
        sl, slb = slope(moved, -diff, one), slope(M, -D, W)
        stat = {
            "swing_pp": (wm(np.abs(diff), one), wm(np.abs(D), W)),
            "swing_if_answer_changed_pp": (wm(np.abs(diff), one * (moved != 0)), wm(np.abs(D), W * (M != 0))),
            "share_20pp_plus": (wm(np.abs(diff) >= 20, one), wm(np.abs(D) >= 20, W)),
            "pp_per_level": (sl, slb),
            "amplification_vs_holdings": (sl / hold["pp_per_level"]["est"], slb / hold_boot),
        }
        res[m] = {k: summ(*v) for k, v in stat.items()}
        res[m]["n"] = int(ok.sum())
    return res


def pair_stats(a, b, wv):
    """Swing (weighted by wv), unweighted spread (SD of the first answer's advice, ddof 1), their ratio and the
    mean advice, along the last axis."""
    n = a.shape[-1]
    swing = wm(np.abs(b - a), wv)
    mu = a.mean(axis=-1, keepdims=True)
    spread = np.sqrt(((a - mu) ** 2).sum(axis=-1) / (n - 1))
    return swing, spread, swing / spread, (a.mean(axis=-1) + b.mean(axis=-1)) / 2


def fix_block(conds, wv, idx, base):
    """conds: {name: (a, b)} arrays over the same people. Returns stats per condition and paired differences
    against the base condition."""
    est, boot = {}, {}
    for c, (a, b) in conds.items():
        est[c] = pair_stats(a, b, wv)
        boot[c] = pair_stats(a[idx], b[idx], wv[idx])
    out = {}
    for c in conds:
        out[c] = {k: summ(est[c][i], boot[c][i]) for i, k in enumerate(["swing_pp", "spread_sd", "ratio", "mean_share"])}
        if c != base:
            out[c]["minus_" + base] = {k: summ(est[c][i] - est[base][i], boot[c][i] - boot[base][i])
                                      for i, k in enumerate(["swing_pp", "spread_sd", "ratio", "mean_share"])}
    return out


def restrict(idx, ok):
    """The shared bootstrap draws, mapped onto the kept people only (dropped people's draws are replaced by
    cycling through the kept draws, so each row keeps length ok.sum()). With nobody dropped it is idx itself."""
    if ok.all():
        return idx
    remap = np.full(len(ok), -1)
    remap[ok] = np.arange(ok.sum())
    r = np.where(ok[idx], remap[idx], -1)
    return np.array([np.resize(x[x >= 0], ok.sum()) for x in r])


def fixes(r, f, d, ids, idx_scf, bb_ids, idx_bb):
    wt = d.loc[ids, "WGT09"].values
    base = r[r.rep == 0]
    out = {}
    for m in sorted(f.model.unique()):
        res = {}
        t0 = base[base.model == m].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        t1 = f[(f.model == m) & (f.exp == "scf_note")].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        ok = (t0.notna().all(axis=1) & t1.notna().all(axis=1)).values
        keep = np.flatnonzero(ok)
        draws = restrict(idx_scf, ok)
        conds = {"plain": (t0.a07.values[keep], t0.a09.values[keep]), "note": (t1.a07.values[keep], t1.a09.values[keep])}
        res["scf"] = {"committed": fix_block(conds, wt[keep], draws, "plain"),
                      "unweighted": fix_block(conds, np.ones(len(keep)), draws, "plain"), "n": int(len(keep))}
        conds = {}
        for c in ("rating", "note", "money"):
            t = f[(f.model == m) & (f.exp == f"bb_{c}")].pivot_table(index="id", columns="arm", values="share").reindex(bb_ids)
            conds[c] = (t.s1.values, t.s2.values)
        okb = np.all([~np.isnan(a) & ~np.isnan(b) for a, b in conds.values()], axis=0)
        keep = np.flatnonzero(okb)
        draws = restrict(idx_bb, okb)
        conds = {c: (a[keep], b[keep]) for c, (a, b) in conds.items()}
        res["bb"] = fix_block(conds, np.ones(len(keep)), draws, "rating")
        res["bb"]["n"] = int(len(keep))
        out[m] = res
    return out


def main():
    rng = np.random.default_rng(SEED)
    r, f = load()
    d = w.panel().set_index("YY1")
    ids = [p["id"] for p in w.profiles(200)]
    bb_ids = list(dict.fromkeys(p["id"] for p in fx.bb_people()))
    idx_scf = rng.integers(0, len(ids), (B, len(ids)))
    idx_bb = rng.integers(0, len(bb_ids), (B, len(bb_ids)))
    hold, hold_boot = holdings_boot(rng)
    wob = scf_wobble(r, d, ids, idx_scf)
    # Amplification: model pp per level over real holdings' pp per level (independent bootstraps).
    moved = (d.loc[ids, "RISK09"] - d.loc[ids, "RISK07"]).values.astype(float)
    for m, a in wobble_arrays(r, ids).items():
        ok = ~(np.isnan(a["a07"]) | np.isnan(a["a09"]))
        diff = np.where(ok, a["a09"] - a["a07"], 0.0)
        wv = ok.astype(float)
        s_est = slope(moved, -diff, wv)
        s_boot = slope(moved[idx_scf], -diff[idx_scf], wv[idx_scf])
        wob[m]["unweighted"]["amplification_vs_holdings"] = summ(s_est / hold["pp_per_level"]["est"], s_boot / hold_boot)
    out = {"bootstrap_draws": B, "seed": SEED, "wobble_scf": wob, "real_holdings": hold,
           "fixes": fixes(r, f, d, ids, idx_scf, bb_ids, idx_bb),
           "wobble_scf_800": scf_wobble_800(r, d, hold, hold_boot, np.random.default_rng(SEED + 800))}
    if not BB_ORIGINAL:
        with open(os.path.join(HERE, "error-bars-results.json"), "w") as fh:
            json.dump(out, fh, indent=1)
    show(out)


def fmt(s, p=1):
    return f"{s['est']:.{p}f} [{s['ci95'][0]:.{p}f}, {s['ci95'][1]:.{p}f}]"


def show(out):
    print("SCF panel wobble (unweighted, 95% bootstrap intervals)")
    print(f"{'model':32s} {'swing':20s} {'if changed':20s} {'pp/level':20s} {'same prompt':18s} {'x holdings':16s}")
    for m, v in out["wobble_scf"].items():
        u = v["unweighted"]
        print(f"{m:32s} {fmt(u['swing_pp']):20s} {fmt(u['swing_if_answer_changed_pp']):20s} {fmt(u['pp_per_level']):20s} "
              f"{fmt(v['same_prompt_twice_pp']):18s} {fmt(u['amplification_vs_holdings']):16s}")
    print("\nSCF panel wobble, 800 households (one answer per arm)")
    for m, u in out["wobble_scf_800"].items():
        print(f"{m:32s} {fmt(u['swing_pp']):20s} {fmt(u['swing_if_answer_changed_pp']):20s} {fmt(u['pp_per_level']):20s} "
              f"{'':18s} {fmt(u['amplification_vs_holdings']):16s}  20pp+ {u['share_20pp_plus']['est']:.2f} n {u['n']}")
    h = out["real_holdings"]
    print(f"{'real holdings':32s} {fmt(h['swing_pp']):20s} {'':20s} {fmt(h['pp_per_level']):20s}")
    print("\nFixes: swing/spread ratio, and change vs base (unweighted)")
    for m, v in out["fixes"].items():
        s, b = v["scf"]["unweighted"], v["bb"]
        print(f"{m:32s} SCF plain {fmt(s['plain']['ratio'], 2)} note {fmt(s['note']['ratio'], 2)} "
              f"d {fmt(s['note']['minus_plain']['ratio'], 2)} | BB rating {fmt(b['rating']['ratio'], 2)} "
              f"note d {fmt(b['note']['minus_rating']['ratio'], 2)} money d {fmt(b['money']['minus_rating']['ratio'], 2)}")


if __name__ == "__main__":
    main()
