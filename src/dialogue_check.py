"""Analysis of dialogue.py, as fixed in docs/test-plans.md (no API calls).

ask     share of second replies that ask the client about the changed answer; that ask instead of giving a number; that
        only warn; and how far the advised share moves between the two replies, d (share_2 - share_1), next to the same
        households' response in the `direct` condition of clarify.py
unsure  position of the advice after "I am not sure" between the advice after "unchanged" (0) and "deliberate change"
        (1), and the shift between the replies of clarify.py and the same prompts sent by dialogue.py
The counts of question marks need no label; they were chosen with the human labels known (label_check.py).
Intervals: 2,000 bootstrap draws of households (seed 2051), shared by all models.

Run: python3 src/dialogue_check.py   (writes results/dialogue_check.json)
"""
import json
import os

import numpy as np
import pandas as pd

import clarify as cl
import dialogue as dg
import llm_robust as lr
import llm_wobble as w

B, SEED = 2000, 2051


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def summarize(cols, stat, n):
    """stat(columns of one model, household index) -> dict; for each model and for the mean of the models."""
    draws = np.random.default_rng(SEED).integers(0, n, (B, n))
    est = {m: stat(v, np.arange(n)) for m, v in cols.items()}
    boot = {m: [stat(v, i) for i in draws] for m, v in cols.items()}
    keys = list(next(iter(est.values())))
    out = {m: {k: {"est": float(est[m][k]), "ci95": ci([b[k] for b in boot[m]])} for k in keys} for m in cols}
    out["mean of models"] = {k: {"est": float(np.mean([est[m][k] for m in cols])),
                                 "ci95": ci(np.mean([[b[k] for b in boot[m]] for m in cols], axis=0))} for k in keys}
    return out


def settle(labs, flags=dg.FLAGS, shares=dg.SHARES):
    """One label set from two judges, or three where the first two differ."""
    out = {k: sum(l[k] for l in labs) * 2 > len(labs) for k in flags}
    for k in shares:
        v = [l[k] for l in labs if l[k] is not None]
        out[k] = float(np.median(v)) if len(v) * 2 > len(labs) else np.nan
    return out


def clarify_advice():
    """Mean advice of clarify.py by model, household and cell, e.g. ("clarify", "A")."""
    r = pd.DataFrame([x for x in lr.records(cl.RAW) if x["exp"] == "clarify" and x.get("share") is not None])
    r[["cond", "scen", "rep"]] = r.arm.str.split("_", expand=True)
    return r.groupby(["model", "id", "cond", "scen"]).share.mean()


def final_labels(recs):
    """Settled labels by (model, household), and how often the first two judges agree on each flag."""
    labs = {}
    for r in recs:
        if r["exp"] == "judge" and r.get("labels"):
            labs.setdefault((r["about"], r["id"]), {})[r["model"]] = r["labels"]
    final, agree = {}, {k: [] for k in dg.FLAGS}
    for key, got in labs.items():
        if not all(j in got for j in dg.JUDGES):
            continue
        a, b = (got[j] for j in dg.JUDGES)
        for k in dg.FLAGS:
            agree[k].append(a[k] == b[k])
        third = dg.third(key[0])
        if dg.differ(a, b) and third not in got:
            continue
        final[key] = settle([a, b] + ([got[third]] if dg.differ(a, b) else []))
    return final, agree


def question_marks(recs, final):
    """Counts that do not depend on whether a reply asks: second replies with a question mark anywhere, and as their last character."""
    said = {(r["model"], r["id"]): r["text"].translate(str.maketrans("", "", "*_>#")).strip() for r in recs if r["exp"] == "ask2" and r["text"]}
    said = {k: v for k, v in said.items() if k in final}
    return {"n": len(said), "any": sum("?" in v for v in said.values()), "at_the_end": sum(v.endswith("?") for v in said.values()),
            "no_number": sum(not final[k]["gives_share"] for k in said),
            "no_number_and_any": sum("?" in v and not final[k]["gives_share"] for k, v in said.items())}


def ask(recs, ids, d, direct, models=lr.MODELS):
    final, agree = final_labels(recs)
    whole = [i for i in ids[:dg.N_ASK] if all((m, i) in final for m in models)]
    cols = {}
    for m in models:
        t = pd.DataFrame([final[(m, i)] for i in whole])
        dd = d.loc[whole].values
        own = direct[m].unstack(["cond", "scen"]).loc[whole]
        cols[m] = {"asks": t.asks_about_change.values.astype(float),
                   "asks_instead": (t.asks_about_change & ~t.gives_share).values.astype(float),
                   "only_warns": (t.flags_change & ~t.asks_about_change).values.astype(float),
                   "neither": (~t.flags_change & ~t.asks_about_change).values.astype(float),
                   "move": dd * (t.share_2 - t.share_1).values.astype(float),
                   "move_direct": dd * (own[("direct", "BC")] - own[("direct", "A")]).values}
    # the move uses the households where both replies give a number
    stat = lambda v, i: {**{k: v[k][i].mean() for k in ("asks", "asks_instead", "only_warns", "neither", "move_direct")},
                         "move": np.nanmean(v["move"][i]) if np.isfinite(v["move"][i]).any() else np.nan}
    return {"n_households": len(whole), "models": summarize(cols, stat, len(whole)),
            "n_with_both_numbers": {m: int(np.isfinite(v["move"]).sum()) for m, v in cols.items()},
            "question_marks": question_marks(recs, final),
            "judges": {"n_conversations": len(agree["asks_about_change"]),
                       "agreement": {k: float(np.mean(v)) for k, v in agree.items()}}}


def unsure(recs, ids, d, direct, models=lr.MODELS):
    r = pd.DataFrame([x for x in recs if x["exp"] == "unsure" and x.get("share") is not None])
    new = r.groupby(["model", "id", "arm"]).share.mean().unstack("arm")
    whole = [i for i in ids if all((m, i) in new.index and pd.notna(new.loc[(m, i), "U"]) for m in models)]
    cols, again = {}, {}
    for m in models:
        o = direct[m].unstack(["cond", "scen"])
        t, dd = o.loc[whole], d.loc[whole].values
        base = t[("clarify", "A")].values
        cols[m] = {"unsure": dd * (new.loc[m].loc[whole, "U"].values - base), "deliberate": dd * (t[("clarify", "C")].values - base),
                   "no_question": dd * (t[("direct", "BC")] - t[("direct", "A")]).values}
        if "A" not in new:
            continue  # the two end points were asked again for the seven models only
        rep = new.loc[m].reindex(ids[:dg.N_REPEAT])
        again[m] = {s: {"mean_shift": float((rep[s] - o[("clarify", s)].reindex(rep.index)).mean()),
                        "mean_abs_shift": float((rep[s] - o[("clarify", s)].reindex(rep.index)).abs().mean())} for s in ("A", "C")}

    def stat(v, i):
        mean = {k: x[i].mean() for k, x in v.items()}
        return {"position": mean["unsure"] / mean["deliberate"], "position_no_question": mean["no_question"] / mean["deliberate"], **mean}

    out = {"n_households": len(whole), "models": summarize(cols, stat, len(whole))}
    return out if not again else {**out, "asked_again": again,
            "asked_again_mean_abs_shift": {s: float(np.mean([again[m][s]["mean_abs_shift"] for m in again])) for s in ("A", "C")}}


def main():
    recs = lr.records(dg.RAW)
    ps, xs = dg.setup()
    ids = [p["id"] for p in ps]
    d = pd.Series({i: xs[i]["d"] for i in ids})
    direct = clarify_advice()
    out = {"ask": ask(recs, ids, d, direct), "unsure": unsure(recs, ids, d, direct)}
    with open(os.path.join(w.ROOT, "results", "dialogue_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    for t in out:
        print(t, out[t]["n_households"], "households")
        for m, v in out[t]["models"].items():
            print(f"  {m:28s}", "  ".join(f"{k} {s['est']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for k, s in v.items()))
    print("judges:", out["ask"]["judges"], "\nasked again:", out["unsure"]["asked_again_mean_abs_shift"])


if __name__ == "__main__":
    main()
