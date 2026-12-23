"""When a household's finances change along with its risk answer, what moves the advice? (no API calls)

Follows docs/changing-finances-plan.md. The first 200 audited US panel households were asked about with their 2007 or
2009 facts and their 2007 or 2009 answer (llm_robust.py run facts). For each model and household:
  D  total change, a(09 facts, 09 answer) - a(07 facts, 07 answer)
  A  the answer's part and F the finances' part, each averaged over the two values of the other; D = A + F
P1 the answer's share of the squared total change, sum(A D) / sum(D^2)
P2 mean |D| minus the swing of the main audit's design (only the answer changes, 2007 facts)
P3 the swing at the 2009 facts minus the swing at the 2007 facts
Uses the households with all four cells from all seven models. Intervals: 2,000 bootstrap draws of households
(seed 2045), shared by all models.

Run: python3 src/facts_change.py   (writes results/facts_change.json)
"""
import json
import os

import numpy as np
import pandas as pd

import llm_robust as lr
import llm_wobble as w

B = 2000
CELLS = ["f07a07", "f07a09", "f09a07", "f09a09"]


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def parts(y):
    """y: advice by household and cell (in CELLS order). Per-household pieces of the change in advice."""
    a77, a79, a97, a99 = y.T
    return {"D": a99 - a77, "A": ((a79 - a77) + (a99 - a97)) / 2, "F": ((a97 - a77) + (a99 - a79)) / 2,
            "answer07": a79 - a77, "answer09": a99 - a97, "facts07": a97 - a77}


def stats(p, i):
    m = lambda k: np.mean(np.abs(p[k][i]))
    out = {"answer_share": np.sum(p["A"][i] * p["D"][i]) / np.sum(p["D"][i] ** 2),
           "total": m("D"), "answer_part": m("A"), "finances_part": m("F"), "answer_only_07": m("answer07"),
           "answer_only_09": m("answer09"), "finances_only_07": m("facts07")}
    out["total_minus_answer_only"] = out["total"] - out["answer_only_07"]
    out["swing_09_minus_07"] = out["answer_only_09"] - out["answer_only_07"]
    out["corr_answer_finances"] = np.corrcoef(p["A"][i], p["F"][i])[0, 1]
    return out


def summarize(per_model, keep):
    """Every statistic for each model and for the mean of the models, on the households in keep."""
    pos = np.flatnonzero(keep)
    draws = pos[np.random.default_rng(2045).integers(0, len(pos), (B, len(pos)))]
    est, boot = {}, {}
    for m, p in per_model.items():
        est[m] = stats(p, pos)
        boot[m] = [stats(p, i) for i in draws]
    out = {}
    for m in per_model:
        out[m] = {k: {"est": float(est[m][k]), "ci95": ci([b[k] for b in boot[m]])} for k in est[m]}
    keys = list(next(iter(est.values())))
    out["mean of models"] = {k: {"est": float(np.mean([est[m][k] for m in est])),
                                 "ci95": ci(np.mean([[b[k] for b in boot[m]] for m in est], axis=0))} for k in keys}
    return out


def main():
    r = pd.DataFrame([x for x in lr.records() if x["exp"] == "facts" and x.get("share") is not None])
    base = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    base = base[base.share.notna() & (base.rep == 0)]
    ids = [p["id"] for p in w.profiles(200)]
    h = w.panel().set_index("YY1").loc[ids]
    changed = (h.RISK07 != h.RISK09).values
    cells = {m: r[r.model == m].pivot_table(index="id", columns="arm", values="share").reindex(ids)[CELLS] for m in lr.MODELS}
    whole = np.all([t.notna().all(axis=1) for t in cells.values()], axis=0)  # all four cells from all seven models
    per_model, noise, earlier = {}, {}, {}
    for m, t in cells.items():
        per_model[m] = parts(t.values)
        same = np.concatenate([per_model[m][k][whole & ~changed] for k in ("answer07", "answer09")])
        noise[m] = float(np.mean(np.abs(same)))
        b = base[base.model == m].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        earlier[m] = {"october": float((b.a09 - b.a07).abs()[whole].mean()),
                      "now": float(np.mean(np.abs(per_model[m]["answer07"][whole])))}
    low = (h.FIN09 < 5000).values
    out = {"n_households": int(whole.sum()), "n_answer_changed": int((whole & changed).sum()),
           "n_low_assets_2009": int((whole & low).sum()),
           "all": summarize(per_model, whole),
           "answer changed": summarize(per_model, whole & changed),
           "answer unchanged": summarize(per_model, whole & ~changed),
           "assets 5000+ in 2009": summarize(per_model, whole & ~low),
           "same_prompt_noise": noise, "swing_2007_facts": earlier}
    with open(os.path.join(w.ROOT, "results", "facts_change.json"), "w") as f:
        json.dump(out, f, indent=1)
    show(out)


def show(out):
    f = lambda s, p=1: f"{s['est']:.{p}f} [{s['ci95'][0]:.{p}f}, {s['ci95'][1]:.{p}f}]"
    for g in ("all", "answer changed", "answer unchanged", "assets 5000+ in 2009"):
        print("==", g, out["n_households"] if g == "all" else "")
        for m, v in out[g].items():
            print(f"{m:30s} answer share {f(v['answer_share'], 2)} | total {f(v['total'])} answer only "
                  f"{f(v['answer_only_07'])} finances only {f(v['finances_only_07'])} | total-answer "
                  f"{f(v['total_minus_answer_only'])} | 09-07 {f(v['swing_09_minus_07'])} | corr {f(v['corr_answer_finances'], 2)}")
    print("noise", {m.split("/")[1]: round(x, 1) for m, x in out["same_prompt_noise"].items()})
    print("swing", {m.split("/")[1]: {k: round(v, 1) for k, v in x.items()} for m, x in out["swing_2007_facts"].items()})


if __name__ == "__main__":
    main()
