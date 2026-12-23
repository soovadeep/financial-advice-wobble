"""Does the swing depend on the reply format? (no API calls)

Follows docs/followup-tests-plan.md. The model explains its reasoning in plain text before the number (llm_robust.py run freetext), against the
JSON-only advice for the same prompts collected on 22 December 2026 (cells f07a07 and f07a09 of the changing-finances test).
Swing = mean |advice at the 2009 answer - advice at the 2007 answer|.
Intervals: 2,000 bootstrap draws of households (seed 2051), shared by all models.

Run: python3 src/format_check.py   (writes results/format_check.json)
"""
import json
import os

import numpy as np
import pandas as pd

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


def main():
    recs = pd.DataFrame([x for x in lr.records() if x["exp"] in ("freetext", "facts") and x.get("share") is not None])
    ids = [p["id"] for p in w.profiles(200)]
    out = {"freetext": freetext(recs, ids[:100])}
    with open(os.path.join(w.ROOT, "results", "format_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    for t in out:
        print(t, out[t].get("n_households", ""))
        for m, v in out[t]["models"].items():
            print(f"  {m:28s}", "  ".join(f"{k} {s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for k, s in v.items() if k[0] != "n"))


if __name__ == "__main__":
    main()
