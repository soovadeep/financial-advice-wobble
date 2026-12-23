"""Does the swing depend on the reply format or on the choice of models? (no API calls)

Follows docs/followup-tests-plan.md. Both tests repeat the main audit's prompt (llm_robust.py run freetext / open).
freetext  the model explains its reasoning in plain text before the number, against the JSON-only advice for the same
          prompts collected on 22 December 2026 (cells f07a07 and f07a09 of the changing-finances test)
open      two more models with public weights, next to the seven audited models on the same 200 households
Swing = mean |advice at the 2009 answer - advice at the 2007 answer|. The benchmark ratio is the swing over that of the
model's own linear advice rule fed the best guess of the attitude (benchmark.py's original benchmark).
Intervals: 2,000 bootstrap draws of households (seed 2051), shared by all models; for the ratio also of the panel.

Run: python3 src/format_check.py   (writes results/format_check.json)
"""
import json
import os

import numpy as np
import pandas as pd

import benchmark as bm
import dialogue_check as dc
import llm_robust as lr
import llm_wobble as w


def pairs(r, ids, first="a07", second="a09"):
    return {m: g.pivot_table(index="id", columns="arm", values="share").reindex(ids)[[first, second]].values
            for m, g in r.groupby("model")}


def whole(cells):
    return np.all([np.isfinite(v).all(axis=1) for v in cells], axis=0)


def freetext(recs, ids):
    free = pairs(recs[recs.exp == "freetext"], ids)
    js = pairs(recs[(recs.exp == "facts") & recs.arm.str.startswith("f07")], ids, "f07a07", "f07a09")
    keep = whole([free[m] for m in lr.MODELS] + [js[m] for m in lr.MODELS])
    cols = {m: {"free": np.abs(np.diff(free[m][keep])[:, 0]), "json": np.abs(np.diff(js[m][keep])[:, 0]),
                "level": free[m][keep].mean(axis=1) - js[m][keep].mean(axis=1)} for m in lr.MODELS}

    def stat(v, i):
        f, j = v["free"][i].mean(), v["json"][i].mean()
        return {"swing_free": f, "swing_json": j, "difference": f - j, "ratio": f / j, "level_difference": v["level"][i].mean()}

    return {"n_households": int(keep.sum()), "models": dc.summarize(cols, stat, int(keep.sum()))}


def open_models(recs, ids):
    r = recs[recs.exp == "open"].copy()
    r[["arm", "rep"]] = r.arm.str.split("_r", expand=True)
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    base = base[base.share.notna()].assign(rep=lambda t: (t.rep + 1).astype(str))
    allr = pd.concat([r, base[["model", "id", "arm", "rep", "share"]]])
    one, two = (pairs(allr[allr.rep == k], ids) for k in ("1", "2"))
    pop = w.panel()
    prof = pop.set_index("YY1").loc[ids]
    Zc = bm.scf_facts(prof)
    x1, x2 = prof.RISK07.values.astype(float), prof.RISK09.values.astype(float)
    rng = np.random.default_rng(dc.SEED)
    draws = rng.integers(0, len(ids), (dc.B, len(ids)))
    pops = [bm.scf_population(pop.iloc[rng.integers(0, len(pop), len(pop))]) for _ in range(dc.B)]

    def stat(m, i, p):
        twice = i[np.isfinite(one[m][i]).all(axis=1) & np.isfinite(two[m][i]).all(axis=1)]
        i = i[np.isfinite(one[m][i]).all(axis=1)]
        a, b = one[m][i].T
        rho, R2, coef = p
        c, slope, g = bm.fit_rule(a, b, x1[i], x2[i], Zc[i][:, 1:])
        bench = bm.bench_stats(c, slope, g, Zc[i][:, 1:], x1[i], x2[i], Zc[i] @ coef, (rho - R2) / (1 - R2))[0]
        swing, moved = np.mean(np.abs(b - a)), x1[i] != x2[i]
        return {"swing": swing, "swing_if_changed": np.mean(np.abs(b - a)[moved]), "same_prompt_twice": np.mean(np.abs(one[m][twice] - two[m][twice])),
                "over_benchmark": swing / bench}

    out, full = {}, bm.scf_population(pop)
    for m in one:
        est = stat(m, np.arange(len(ids)), full)
        boot = [stat(m, i, p) for i, p in zip(draws, pops)]
        out[m] = {k: {"est": float(est[k]), "ci95": dc.ci([b[k] for b in boot])} for k in est}
        out[m]["n"], out[m]["n_twice"] = int(whole([one[m]]).sum()), int(whole([one[m], two[m]]).sum())
    new = [m for m in out if m not in lr.MODELS]
    rng7 = {k: [min(out[m][k]["est"] for m in lr.MODELS), max(out[m][k]["est"] for m in lr.MODELS)] for k in est}
    return {"new_models": new, "range_of_the_seven": rng7, "models": out}


def main():
    recs = pd.DataFrame([x for x in lr.records() if x["exp"] in ("freetext", "facts", "open") and x.get("share") is not None])
    ids = [p["id"] for p in w.profiles(200)]
    out = {"freetext": freetext(recs, ids[:100]), "open": open_models(recs, ids)}
    with open(os.path.join(w.ROOT, "results", "format_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    for t in out:
        print(t, out[t].get("n_households", ""))
        for m, v in out[t]["models"].items():
            print(f"  {m:28s}", "  ".join(f"{k} {s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for k, s in v.items() if k[0] != "n"))
    print("range of the seven:", out["open"]["range_of_the_seven"])


if __name__ == "__main__":
    main()
