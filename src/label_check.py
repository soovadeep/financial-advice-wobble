"""How often do an author's labels of the chat replies agree with the language models' labels? (no API calls)

Follows docs/followup-tests-plan.md. answers/human_labels.json holds one label (asks, warns, neither) for each of the 50
replies drawn by label_sample.py, in the order shown. Reported: raw agreement and Cohen's kappa on whether the reply asks,
agreement on the three labels, and the share of the 700 replies that ask by the author's labels, with each group of
the language models' labels weighted by its size.
Interval: 2,000 bootstrap draws of replies within each group (seed 2053).

Run: python3 src/label_check.py   (writes results/label_check.json)
"""
import json
import os

import numpy as np

import label_sample as ls
import llm_wobble as w

B, SEED = 2000, 2053


def kappa(a, b):
    p = np.mean(a == b)
    e = np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b)
    return (p - e) / (1 - e)


def main():
    sample, sizes = ls.draw()
    model = np.array([g for _, _, g in sample])
    lab = json.load(open(os.path.join(w.OUT, "human_labels.json")))
    human = np.array([lab[str(k + 1)] for k in range(len(sample))])
    total = sum(sizes.values())
    share = lambda idx: sum(sizes[g] / total * np.mean(human[i] == "asks") for g, i in idx.items())
    groups = {g: np.flatnonzero(model == g) for g in sizes}
    rng = np.random.default_rng(SEED)
    boot = [share({g: rng.choice(i, len(i)) for g, i in groups.items()}) for _ in range(B)]
    a, b = human == "asks", model == "asks"
    out = {"n": len(sample), "agree_asks": float(np.mean(a == b)), "kappa_asks": float(kappa(a, b)),
           "agree_three": float(np.mean(human == model)),
           "table": {g: {h: int(np.sum((model == g) & (human == h))) for h in sizes} for g in sizes},
           "asks_share_human": {"est": float(share(groups)), "ci95": [float(np.percentile(boot, q)) for q in (2.5, 97.5)]},
           "asks_share_models": sizes["asks"] / total}
    with open(os.path.join(w.ROOT, "results", "label_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
