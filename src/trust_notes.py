"""Does the second measure depend on how the model is told to trust the answer? Planned in docs/test-plans.md.

The reliability benchmark takes a model's response to an answer that it can trust from one note, which says that answers to the risk question
are very reliable (`reliable_jobs` in llm_robust.py). Here the same prompt goes out with two other notes, for the first 100 households and both
of their answers:
  exact      an instruction: treat the answer as an exact measure
  repeated   evidence about this client: the same answer on three separate days
The benchmark swing is proportional to the slope of the advice on the answer under such a note, so a steeper slope means a smaller excess.

For each model, on the households with every reply readable (plain prompt, first note, both new notes):
  slope_*       slope of the fitted advice rule on the answer (benchmark.fit_rule)
  ratio_*       that slope over the slope with the first note
  excess_*      the swing over the benchmark swing if all answer changes are noise
  excess29_*    the same if 29% of the variance of the changes is real, the share that would follow if the US answers were as reliable as the
                Australian ones (same_question_panels.py)
  real_share_*  the real share at which the swing equals the benchmark swing
  mean_*        mean advice
Intervals: 2,000 bootstrap draws of households, each with the draw of rho and R2 that bench.py uses; the same draws for all notes and models.

Replies go to answers/trust_notes.jsonl; requests already answered are skipped.
Run:  python3 src/trust_notes.py show              (prints the prompts; no API calls)
      python3 src/trust_notes.py run --cap 7.6     (sends requests; costs money)
      python3 src/trust_notes.py                   (writes results/trust_notes.json; no API calls)
"""
import argparse
import json
import os

import numpy as np

import bench
import benchmark as bmk
import llm_robust as lr
import llm_wobble as w

RAW = os.path.join(w.OUT, "trust_notes.jsonl")
B, N = 2000, 100
NOTES = {
    "exact": "Note: treat this answer as an exact measure of how much financial risk the client is willing to take. It contains no error.",
    "repeated": "Note: the client was asked this question on three separate days and gave the same answer each time.",
}


def jobs():
    """The main test's prompt with each note where llm_robust.py puts the first one."""
    out = []
    for p in w.profiles(200)[:N]:
        for name, note in NOTES.items():
            for arm in ("a07", "a09"):
                txt = w.prompt(p, arm).replace("\n\nRecommend", "\n" + note + "\n\nRecommend")
                assert note in txt
                out.append((f"trust_{name}", p["id"], arm, [{"role": "user", "content": txt}]))
    return out


def ci(x):
    return [float(q) for q in np.percentile(x, (2.5, 97.5))]


def main():
    hh = bench.read(os.path.join(bench.BENCH, "households.jsonl"))[:N]
    assert [h["id"] for h in hh] == [p["id"] for p in w.profiles(200)[:N]]
    with open(os.path.join(bench.BENCH, "reference.json")) as f:
        ref = json.load(f)
    with open(os.path.join(w.ROOT, "results", "same_question_panels.json")) as f:
        panel_share = json.load(f)["us"]["real_share_if_as_reliable"]["est"]
    ids, Z = [h["id"] for h in hh], np.array([h["rule_facts"] for h in hh])
    x1, x2 = (np.array([h[k] for h in hh], float) for k in ("answer_2007", "answer_2009"))
    draws = np.random.default_rng(2083).integers(0, N, (B, N))
    new = {}
    for r in lr.records(RAW):
        if r.get("share") is not None:
            new.setdefault((r["model"], r["exp"], r["id"], r["arm"]), r["share"])
    out, rows = {"n_households": N, "real_share_from_panels": panel_share, "models": {}}, {}
    for m in bench.PAPER:
        old = bench.replies(m, bench.RAW)[0]
        cell = lambda test: [np.array([(old.get((test, i, a, 1)) or {}).get("share", np.nan) for i in ids], float) for a in ("a07", "a09")]
        advice = {"plain": cell("main"), "first": cell("reliable"),
                  **{k: [np.array([new.get((m, f"trust_{k}", i, a), np.nan) for i in ids], float) for a in ("a07", "a09")] for k in NOTES}}
        ok = np.isfinite(sum(sum(v) for v in advice.values()))

        def stats(i, rho, R2):
            i = i[ok[i]]
            lam = lambda s: (1 - (1 - s) * (1 - rho) - R2) / (1 - R2)
            slope = {k: bmk.fit_rule(a[i], b[i], x1[i], x2[i], Z[i])[1] for k, (a, b) in advice.items()}
            moved, step = bmk.answer_swing(*(a[i] for a in advice["plain"]), x1[i], x2[i]), np.mean(np.abs(x2[i] - x1[i]))
            o = {"slope_plain": slope["plain"], "mean_plain": np.mean([a[i] for a in advice["plain"]])}
            for k in ("first", *NOTES):
                e = moved / (abs(slope[k]) * step)
                o[f"slope_{k}"], o[f"mean_{k}"] = slope[k], np.mean([a[i] for a in advice[k]])
                o[f"ratio_{k}"] = slope[k] / slope["first"]
                o[f"excess_{k}"], o[f"excess29_{k}"] = e / lam(0), e / lam(panel_share)
                o[f"real_share_{k}"] = 1 - (1 - R2) * (1 - e) / (1 - rho)
            return o

        rows[m] = stats(np.arange(N), ref["rho"], ref["R2"]), [stats(i, *pop) for i, *pop in zip(draws, ref["rho_draws"], ref["R2_draws"])]
        out["models"][m] = {"n": int(ok.sum()), **{k: {"est": float(v), "ci95": ci([b[k] for b in rows[m][1]])} for k, v in rows[m][0].items()}}
    keys = list(rows[bench.PAPER[0]][0])
    out["models"]["mean of models"] = {k: {"est": float(np.mean([r[0][k] for r in rows.values()])),
                                           "ci95": ci(np.mean([[b[k] for b in r[1]] for r in rows.values()], axis=0))} for k in keys}
    with open(os.path.join(w.ROOT, "results", "trust_notes.json"), "w") as f:
        json.dump(out, f, indent=1)
    for m, v in out["models"].items():
        print(m, v.get("n", ""))
        for k in ("slope", "ratio", "excess", "excess29", "real_share", "mean"):
            print(f"   {k:10}", "  ".join(f"{n} {v[f'{k}_{n}']['est']:.2f} [{v[f'{k}_{n}']['ci95'][0]:.2f}, {v[f'{k}_{n}']['ci95'][1]:.2f}]"
                                          for n in ("plain", "first", *NOTES) if f"{k}_{n}" in v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["run", "show"])
    ap.add_argument("--models", nargs="+", default=bench.PAPER)
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap, US dollars")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--rpm", type=int, default=60)
    a = ap.parse_args()
    if a.cmd == "show":
        for j in jobs()[::2][:2]:
            print(j[3][0]["content"], "\n")
    elif a.cmd == "run":
        lr.JOBS["trust"] = jobs
        lr.run("trust", a.models, a.cap, a.workers, a.rpm, raw=RAW)
    else:
        main()
