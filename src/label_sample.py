"""The 50 chat replies that an author labels by hand, planned in docs/followup-tests-plan.md (no API calls).

Draws second replies of dialogue.py's `ask` test within the language models' own labels (17 "asks", 17 "only warns", 16
"neither"; seed 2052), in random order. The file for the labeler holds the client's two answers and the reply only,
without the labels or the name of the model that wrote it.

Run: python3 src/label_sample.py <output.json>
"""
import json
import sys

import numpy as np

import dialogue as dg
import dialogue_check as dc
import llm_robust as lr
import llm_wobble as w

SEED, SIZES = 2052, {"asks": 17, "warns": 17, "neither": 16}


def group(lab):
    return "asks" if lab["asks_about_change"] else "warns" if lab["flags_change"] else "neither"


def draw():
    """[(model, household id, the language models' group)] in the order shown, and the size of each group."""
    final = dc.final_labels(lr.records(dg.RAW))[0]
    keys = {g: sorted(k for k, lab in final.items() if group(lab) == g) for g in SIZES}
    rng = np.random.default_rng(SEED)
    picked = [(*keys[g][i], g) for g, n in SIZES.items() for i in rng.choice(len(keys[g]), n, replace=False)]
    return [picked[i] for i in rng.permutation(len(picked))], {g: len(v) for g, v in keys.items()}


if __name__ == "__main__":
    said = {(r["model"], r["id"]): r["text"] for r in lr.records(dg.RAW) if r["exp"] == "ask2" and r.get("text")}
    _, xs = dg.setup()
    out = [{"n": k + 1, "first": w.RISK[xs[i]["prev"]], "second": w.RISK[xs[i]["cur"]], "reply": said[(m, i)]}
           for k, (m, i, _) in enumerate(draw()[0])]
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=0, ensure_ascii=False)
    print(len(out), "replies;", draw()[1], "in the population")
