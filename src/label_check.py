"""How often do people's labels of the chat replies agree with each other and with the language models' labels? (no API calls)

Follows docs/followup-tests-plan.md. First round, one author: answers/human_labels.json says for each of the 50 replies drawn by label_sample.py,
in the order shown, whether it asks the client about the changed answer (yes or no). The first reply was worked through
with the labeler as an example, so it is left out. Reported: raw agreement and Cohen's kappa, and the share of the 700
replies that ask by the author's labels, with each group of the language models' labels weighted by its size.
Added after seeing these: agreement if replies that only warn count as asking too.
Interval: 2,000 bootstrap draws of replies within each group (seed 2053).

Second round, two other authors, the same 30 other replies: answers/human_labels_2.json has 0 (just gives new advice), 1 (gives new advice and
questions the change) or 2 (asks and gives no new number). Reported: raw agreement and Cohen's kappa between the two and of each with the
language models, and the share of the 700 replies with a 1 or a 2, weighted in the same way.

Run: python3 src/label_check.py   (writes results/label_check.json)
"""
import json
import os

import numpy as np

import dialogue as dg
import dialogue_check as dc
import label_sample as ls
import llm_robust as lr
import llm_wobble as w

B, SEED = 2000, 2053
PRACTICE = 1  # the first reply was the worked example


def kappa(a, b):
    p = np.mean(a == b)
    e = sum(np.mean(a == v) * np.mean(b == v) for v in np.union1d(a, b))
    return (p - e) / (1 - e)


def weighted_share(yes, group, sizes, rng):
    """Share of all replies with `yes`, from a sample drawn within groups, with a 95% bootstrap interval."""
    idx = {g: np.flatnonzero(group == g) for g in sizes}
    total = sum(sizes.values())
    share = lambda idx: sum(sizes[g] / total * np.mean(yes[i]) for g, i in idx.items())
    boot = [share({g: rng.choice(i, len(i)) for g, i in idx.items()}) for _ in range(B)]
    return {"est": float(share(idx)), "ci95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)]}


def second_round():
    sample, (_, sizes) = ls.draw_second(), ls.draw()
    final = dc.final_labels(lr.records(dg.RAW))[0]
    group = np.array([g for _, _, g in sample])
    model = np.array([0 if g == "neither" else 1 if final[(m, i)]["gives_share"] else 2 for m, i, g in sample])
    lab = json.load(open(os.path.join(w.OUT, "human_labels_2.json")))
    people = {k: np.array([v[str(i + 1)] for i in range(len(sample))]) for k, v in lab.items()}
    assert all(set(v) <= {0, 1, 2} for v in people.values())
    a, b = people.values()
    pair = lambda x, y: {"agree": float(np.mean(x == y)), "kappa": float(kappa(x, y))}
    return {"n": len(sample), "between_people": pair(a, b), "between_people_1_or_2": pair(a > 0, b > 0),
            "with_models": {k: pair(v, model) for k, v in people.items()},
            "with_models_1_or_2": {k: pair(v > 0, model > 0) for k, v in people.items()},
            "counts": {k: [int((v == x).sum()) for x in range(3)] for k, v in people.items()}, "both_2": int(((a == 2) & (b == 2)).sum()),
            "1_or_2_by_model_label": {k: {g: int((v[group == g] > 0).sum()) for g in sizes} for k, v in people.items()},
            "share_1_or_2": {k: weighted_share(v > 0, group, sizes, np.random.default_rng(SEED)) for k, v in people.items()},
            "share_1_or_2_models": (sizes["asks"] + sizes["warns"]) / sum(sizes.values())}


def main():
    sample, sizes = ls.draw()
    model = np.array([g for _, _, g in sample[PRACTICE:]])
    lab = json.load(open(os.path.join(w.OUT, "human_labels.json")))
    answers = [lab[str(k + 1)] for k in range(PRACTICE, len(sample))]
    assert set(answers) <= {"yes", "no"}
    human = np.array(answers) == "yes"
    groups = {g: np.flatnonzero(model == g) for g in sizes}
    asks = model == "asks"
    out = {"n": len(human), "agree_asks": float(np.mean(human == asks)), "kappa_asks": float(kappa(human, asks)),
           "agree_asks_or_warns": float(np.mean(human == (model != "neither"))),
           "human_yes_by_model_label": {g: [int(human[i].sum()), len(i)] for g, i in groups.items()},
           "asks_share_human": weighted_share(human, model, sizes, np.random.default_rng(SEED)),
           "asks_share_models": sizes["asks"] / sum(sizes.values()), "second_round": second_round()}
    with open(os.path.join(w.ROOT, "results", "label_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
