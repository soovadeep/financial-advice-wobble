"""The two models that joined after the first analysis, DeepSeek V4.1 Flash and GLM 5.3 Flash, in the paper's appendix tables (no API calls).

They took the tests of the scorecard on the same 200 households as the seven others, so they have no Basel-Berlin replies, no rewordings,
no second repeat of the clarification test and none of its `note` and `upfront` conditions. Everything they do have is analyzed here with
the functions and the bootstrap draws of the seven models:

  corrected_benchmark   both benchmarks at every assumed reliability, and the break-even real share
  benchmark             swing over spread for the plain prompt, the warning and the original benchmark
  warning               swing and mean advice with the warning, against the plain prompt
  clarify               S and R at once and after the exchange, retention, and the shift for the stable client
  ask, unsure           what the second chat reply does about the changed answer, and the client who does not know

Run: python3 src/added_models.py   (writes results/added_models.json)
"""
import json
import os

import numpy as np
import pandas as pd

import bench
import benchmark as bmk
import clarify_check as cc
import corrected_benchmark as cb
import dialogue as dg
import dialogue_check as dc
import llm_robust as lr
import llm_wobble as w
import swing as sw

ADDED = [m for m in bench.PAPER if m not in lr.MODELS]


def table():
    """The first usable reply of each added model to every request, one row each."""
    rows = []
    for m in ADDED:
        got, _ = bench.replies(m, bench.RAW)
        rows += [{**r, "model": m, "test": t, "id": i, "arm": a, "rep": k} for (t, i, a, k), r in got.items()]
    return pd.DataFrame(rows)


def clarify(r, ids, xs, ps):
    """clarify_check.py's statistics for the two conditions these models took, one repeat."""
    ok = r[r.test == "clarify"].copy()
    ok[["cond", "scen"]] = ok.arm.str.split("_", expand=True)
    d, prev = (np.array([xs[i][k] for i in ids]) for k in ("d", "prev"))
    age = np.array([p["age"] for p in ps])
    draws = np.random.default_rng(2034).integers(0, len(ids), (cc.B, len(ids)))
    conds, out = ("direct", "clarify"), {}
    for m in ADDED:
        a = cc.cell_means(ok, m, ids)[list(conds)]
        assert a.notna().all(axis=None), "every household should have every reply"
        est = cc.stats(a, d, age, prev, conds)
        boot = pd.DataFrame([cc.stats(a.iloc[i], d[i], age[i], prev[i], conds) for i in draws])
        out[m] = {k: {"est": float(est[k]), "ci95": cc.ci(boot[k]), "ci90": cc.ci(boot[k], 5, 95)} for k in est}
    return out


def chats(r):
    """The chats, their labels and the unsure client as records of dialogue.py."""
    recs = []
    for x in r.to_dict("records"):
        if x["test"] == "chat":
            recs.append({**x, "exp": "ask" + x["arm"][-1]})
        elif x["test"] == "label":
            recs.append({**x, "exp": "judge", "about": x["model"], "model": x["arm"]})
        elif x["test"] == "unsure":
            recs.append({**x, "exp": "unsure"})
    return recs


def main():
    r = table()
    ps, xs = dg.setup()
    ids = [p["id"] for p in ps]
    plain = r[(r.test == "main") & (r.rep == 1)].assign(rep=0)
    note, reliable = r[r.test == "note"].assign(exp="scf_note"), r[r.test == "reliable"]
    draws = np.random.default_rng(sw.SEED).integers(0, len(ids), (sw.B, len(ids)))
    old = r[r.test == "clarify"].copy()
    old[["cond", "scen"]] = old.arm.str.split("_", expand=True)
    old = old.groupby(["model", "id", "cond", "scen"]).share.mean()
    d, recs = pd.Series({i: xs[i]["d"] for i in ids}), chats(r)
    out = {"models": ADDED,
           "corrected_benchmark": cb.analyze(plain, reliable, reliable.groupby("model").cost.sum().astype(float).to_dict())["models"],
           "benchmark": bmk.scf(plain, note, np.random.default_rng(bmk.SEED))["models"],
           "warning": {m: sw.scf_fix(plain[plain.model == m], note[note.model == m], ids, draws) for m in ADDED},
           "clarify": clarify(r, ids, xs, ps),
           "ask": dc.ask(recs, ids, d, old, ADDED), "unsure": dc.unsure(recs, ids, d, old, ADDED)}
    with open(os.path.join(w.ROOT, "results", "added_models.json"), "w") as f:
        json.dump(out, f, indent=1)
    f = lambda s, p=1: f"{s['est']:.{p}f} [{s['ci95'][0]:.{p}f}, {s['ci95'][1]:.{p}f}]"
    for m in ADDED:
        b, x, c = out["corrected_benchmark"][m], out["warning"][m]["unweighted"], out["clarify"][m]
        print(m, "| kept", f(b["kept"], 2), "excess", f(b["excess_new"], 2), "original", f(b["excess_old"], 2), "break-even", f(b["breakeven"], 2),
              "| swing", f(x["plain"]["swing_pp"]), "with the warning", f(x["note"]["swing_pp"]),
              "| S", f(c["S_direct"]), f(c["S_clarify"]), "R", f(c["R_direct"]), f(c["R_clarify"]), "retention", f(c["retention_clarify"], 2),
              "| asks", f(out["ask"]["models"][m]["asks"], 2), "unsure", f(out["unsure"]["models"][m]["position"], 2))


if __name__ == "__main__":
    main()
