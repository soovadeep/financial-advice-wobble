"""Writes the benchmark files from the survey data, so that a new model can be tested without downloading the surveys.

benchmark/requests.jsonl    every request: test, household id, arm, repeats, messages (chat, told, told_same: the client's second message too)
benchmark/households.jsonl  the 200 households: rounded facts shown to the model, both survey answers, the constructed change
                            of the clarification tests, and the facts as they enter the reference rule
benchmark/reference.json    retest correlation of the answers, the share of it explained by the facts, and their bootstrap draws

The tests and prompts are those of llm_wobble.py (main), llm_fix.py (note), llm_robust.py (reliable), clarify.py (clarify) and
dialogue.py (unsure, chat), reply_pairs.py (harder) and harder.py (the contradictory reply of harder, told, told_same). Run them on a model
with bench.py.

Run: python3 src/bench_build.py   (needs data/, see fetch_data.py; no API calls)
"""
import json
import os

import numpy as np

import benchmark as bmk
import clarify as cl
import dialogue as dg
import harder as hd
import llm_fix as fx
import llm_robust as lr
import llm_wobble as w
import reply_pairs as rp

OUT = os.path.join(w.ROOT, "benchmark")
CONDITIONS = (("direct", "A"), ("direct", "BC"), ("clarify", "A"), ("clarify", "B"), ("clarify", "C"))
B, SEED = 2000, 2042  # as in corrected_benchmark.py


def user(text):
    return [{"role": "user", "content": text}]


def requests():
    ps, xs = dg.setup()
    for p in ps:
        for arm in ("a07", "a09"):
            yield {"test": "main", "id": p["id"], "arm": arm, "repeats": 2, "messages": user(w.prompt(p, arm))}
    for p in ps:
        for arm in ("a07", "a09"):
            yield {"test": "note", "id": p["id"], "arm": arm, "repeats": 1, "messages": user(fx.scf_prompt(p, arm))}
    for exp, pid, arm, msgs in lr.reliable_jobs():
        yield {"test": exp, "id": pid, "arm": arm, "repeats": 1, "messages": msgs}
    for p in ps:
        for c, s in CONDITIONS:
            yield {"test": "clarify", "id": p["id"], "arm": f"{c}_{s}", "repeats": 1,
                   "messages": cl.messages(p, xs[p["id"]], c, "B" if s == "BC" else s)}
    for exp, pid, arm, msgs in dg.unsure_jobs():
        if arm == "U":
            yield {"test": exp, "id": pid, "arm": arm, "repeats": 1, "messages": msgs}
    for p in ps[:dg.N_ASK]:
        first, second = dg.client(p, xs[p["id"]])
        yield {"test": "chat", "id": p["id"], "arm": "chat", "repeats": 1, "messages": user(first), "second_message": second}
    order = {p["id"]: k for k, p in enumerate(ps)}
    contradictory = [job for job in hd.harder_jobs() if job[1] == "mixed"]
    for pid, arm, msgs in sorted([*rp.pair_jobs(), *contradictory], key=lambda job: order[job[0]]):
        yield {"test": "harder", "id": pid, "arm": arm, "repeats": 1, "messages": msgs}
    for test in ("told", "told_same"):
        for pid, msgs, second in hd.told_jobs(same=test == "told_same"):
            yield {"test": test, "id": pid, "arm": "chat", "repeats": 1, "messages": msgs, "second_message": second}


def households():
    ps, xs = dg.setup()
    Z = bmk.scf_facts(w.panel().set_index("YY1").loc[[p["id"] for p in ps]])[:, 1:]
    for p, z in zip(ps, Z):
        x = xs[p["id"]]
        yield {"id": p["id"], "age": p["age"], "education": p["edu"], "income": p["income"], "net_worth": p["networth"],
               "financial_assets": p["fin"], "answer_2007": p["a07"], "answer_2009": p["a09"], "previous_answer": x["prev"],
               "todays_answer": x["cur"], "direction": x["d"], "rule_facts": [round(float(v), 10) for v in z]}


def reference():
    pop = w.panel()
    rng = np.random.default_rng(SEED)
    rng.integers(0, 200, (B, 200))  # the household draws, which bench.py makes again from the same seed
    rho, R2, _ = bmk.scf_population(pop)
    draws = [bmk.scf_population(pop.iloc[rng.integers(0, len(pop), len(pop))])[:2] for _ in range(B)]
    return {"households_in_panel": len(pop), "rho": float(rho), "R2": float(R2), "seed": SEED,
            "rho_draws": [round(float(a), 8) for a, _ in draws], "R2_draws": [round(float(b), 8) for _, b in draws]}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, rows in (("requests", requests()), ("households", households())):
        with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(os.path.join(OUT, "reference.json"), "w") as f:
        json.dump(reference(), f)
