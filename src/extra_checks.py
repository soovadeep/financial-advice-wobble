"""Supporting checks and the request accounting, from the recorded answers (no API calls).

1. Paired wording differences: each rewording's swing minus the original prompt's swing on the same 100 SCF panel
   households (original = first repeat of the main test), with 95% intervals from 2,000 paired household bootstrap
   draws (seed 2041).
2. What the noise note changes in each model's advice rule (first 200 SCF households, plain prompt first repeat vs
   note): OLS of advice on the answer and the facts over both answers; the answer slope, the standard deviation
   across people of the part of advice carried by the facts and by the answer, and the share of advice variance
   the facts alone explain, and the standard deviation of each fact's part (age with its square).
3. Answer changes on the audited sample: share of the 800 audited households whose answer changed, by the groups
   of who_bears.py (unweighted, since the profiles are a PPS draw), next to who_bears.py's weighted share among
   all 2,859 eligible households.
4. Request accounting: requests, readable answers, retried attempts and cost by experiment in every answers/ file
   (the paper's accounting table).

Run: python3 src/extra_checks.py   (writes results/extra_checks.json)
"""
import json
import os

import numpy as np
import pandas as pd

import benchmark as bmk
import llm_fix as fx
import llm_robust as lr
import llm_wobble as w
import who_bears as wb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def base_plain():
    b = pd.DataFrame([json.loads(l) for l in open(w.RAW)])
    return b[b.share.notna() & (b.rep == 0)]


def wording(B=2000, seed=2041):
    rng = np.random.default_rng(seed)
    ids = [p["id"] for p in w.profiles(200)[:100]]
    idx = rng.integers(0, len(ids), (B, len(ids)))
    base = base_plain()
    r = pd.DataFrame([x for x in lr.records() if x["exp"].startswith("wording_") and x.get("share") is not None])
    out = {}
    for m in sorted(base.model.unique()):
        t0 = base[base.model == m].pivot_table(index="id", columns="arm", values="share").reindex(ids)
        s0 = (t0.a09 - t0.a07).abs().values
        res = {}
        for v in ("fiduciary", "client", "mix"):
            g = r[(r.model == m) & (r.exp == f"wording_{v}")]
            t = g.pivot_table(index="id", columns="arm", values="share").reindex(ids)
            d = (t.a09 - t.a07).abs().values - s0
            res[v] = {"minus_original_pp": {"est": float(np.nanmean(d)), "ci95": ci([np.nanmean(d[i]) for i in idx])}}
        out[m] = res
    return out


def note_rule():
    pop = w.panel().set_index("YY1")
    ids = [p["id"] for p in w.profiles(200)]
    prof = pop.loc[ids]
    Z = bmk.scf_facts(prof)[:, 1:]
    x1, x2 = prof.RISK07.values.astype(float), prof.RISK09.values.astype(float)
    base = base_plain()
    f = pd.DataFrame([json.loads(l) for l in open(fx.RAW)])
    note = f[(f.exp == "scf_note") & f.share.notna()]
    out = {}
    for m in sorted(base.model.unique()):
        res = {}
        for name, g in (("plain", base[base.model == m]), ("note", note[note.model == m])):
            t = g.pivot_table(index="id", columns="arm", values="share").reindex(ids)
            k = np.flatnonzero(t.notna().all(axis=1).values)
            a1, a2 = t.a07.values[k], t.a09.values[k]
            c, b, gg = bmk.fit_rule(a1, a2, x1[k], x2[k], Z[k])
            y = np.concatenate([a1, a2])
            Zs = np.vstack([Z[k], Z[k]])
            facts = Zs @ gg
            ans = b * np.concatenate([x1[k], x2[k]])
            X = np.column_stack([np.ones(len(y)), Zs])
            r2_facts = 1 - np.var(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) / np.var(y)
            parts = {"age": [0, 1], "income": [2], "net worth": [3], "financial assets": [4], "education": [5]}
            by_fact = {k: float(np.std(Zs[:, j] @ gg[j])) for k, j in parts.items()}
            res[name] = {"answer_slope_pp_per_level": float(b), "sd_facts_part": float(np.std(facts)), "sd_by_fact": by_fact,
                         "sd_answer_part": float(np.std(ans)), "r2_facts_alone": float(r2_facts)}
        out[m] = res
    return out


def changes_on_sample():
    pop = w.panel()
    ids = [p["id"] for p in w.profiles(200)] + [p["id"] for p in lr.more_profiles()]
    d = pop.set_index("YY1").loc[ids]
    G = wb.groups(d, pop)
    moved = (d.RISK09 != d.RISK07).values
    out = {"all": float(moved.mean())}
    for gname, lab in G.items():
        out[gname] = {lv: float(moved[(lab == lv).values].mean()) for lv in sorted(set(lab.dropna()))}
    return out


def accounting():
    """Each request is one (experiment, model, profile, arm, repeat); a request that hit a rate limit was retried, so
    it can have several rows. Count requests, those with a readable stock share, extra attempts, and all fees."""
    chat = lambda r: (r.get("exp") or r.get("test")) in ("ask1", "ask2", "chat", "told", "told_same", "delayed", "delayed_same", "contradictory", "write", "read")
    out = {}
    for f in ("llm_wobble", "llm_fix", "llm_robust", "clarify", "dialogue", "bench", "full_profile", "chat_variants", "client_replies", "trust_notes"):
        by = {}
        for l in open(os.path.join(w.OUT, f + ".jsonl")):
            r = json.loads(l)
            by.setdefault((f"{f}:{r.get('exp') or r.get('test', 'main')}", r["model"], r["id"], r.get("arm", r.get("about")), r.get("rep", r.get("repeat")), r.get("test"),
                           r.get("kind"), r.get("pair"), r.get("attempt")), []).append(r)
        for k, rs in by.items():
            o = out.setdefault(k[0], {"requests": 0, "readable": 0, "extra_attempts": 0, "cost_usd": 0.0})
            o["requests"] += 1
            # chat replies, and those of the writers and readers of client replies, count as readable if there is text, and labels if every field could be read
            o["readable"] += any(r.get("share") is not None or r.get("labels") or (chat(r) and r["text"])
                                 for r in rs)
            o["extra_attempts"] += len(rs) - 1
            o["cost_usd"] += sum(r.get("cost") or 0.0 for r in rs)
    out["total"] = {k: sum(v[k] for v in out.values()) for k in ("requests", "readable", "extra_attempts", "cost_usd")}
    return out


def main():
    out = {"wording_paired": wording(), "note_rule": note_rule(), "changes_on_audited_800": changes_on_sample(),
           "accounting": accounting()}
    with open(os.path.join(ROOT, "results", "extra_checks.json"), "w") as f:
        json.dump(out, f, indent=1)
    for m, v in out["wording_paired"].items():
        print(m.split("/")[1], {k: (round(x["minus_original_pp"]["est"], 1), [round(c, 1) for c in x["minus_original_pp"]["ci95"]]) for k, x in v.items()})
    for m, v in out["note_rule"].items():
        print(m.split("/")[1], {k: {kk: (round(vv, 2) if not isinstance(vv, dict) else {a: round(c, 1) for a, c in vv.items()}) for kk, vv in x.items()} for k, x in v.items()})
    print(json.dumps(out["changes_on_audited_800"], indent=0))
    for k, v in out["accounting"].items():
        print(k, v["requests"], v["readable"], v["extra_attempts"], round(v["cost_usd"], 2))


if __name__ == "__main__":
    main()
