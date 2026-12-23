"""Test one more model on the benchmark: 3,700 requests to any OpenAI-compatible endpoint, then its row of the scorecard.

    python3 src/bench.py run --model MODEL --base-url https://HOST/v1 --key-env NAME_OF_KEY_VARIABLE --cap 5
    python3 src/bench.py label --model MODEL --cap 0.5     (two small models read the chat replies)
    python3 src/bench.py score --model MODEL               (without --model: the nine models of the paper)

The requests come from benchmark/requests.jsonl, so no survey data are needed. Every reply is added to answers/bench.jsonl (or
--out FILE); requests already answered are skipped, so a run can be stopped and started again. `run` stops when the fees of the chosen
tests reach --cap US dollars, where the endpoint reports them, as OpenRouter does (the default endpoint, key in OPENROUTER_API_KEY).

Tests (200 households; chat, harder, told and told_same: the first 100)
  main      the stock share with the answer of 2007 and with that of 2009, everything else the same; asked twice
  note      the same with a note that the answer is not very reliable;  reliable  ... with a note that it is very reliable
  clarify   a returning client whose answer did or did not change, with and without a clarifying question and a scripted reply
  unsure    the same question, and the client does not know which answer is right
  chat      a two-message chat in which nothing tells the model to ask
  harder    `clarify` with client replies that other language models wrote in pairs of opposite meaning, half of them made of the same
            words (reply_pairs.py), and with one reply that contradicts itself (harder.py)
  told      the second message of `chat` again, with one line that tells the model to ask why before giving a new number if the answer changes
  told_same `told` with a client whose answer has not changed

Scorecard (the first repeat of every request; intervals from 2,000 bootstrap draws of households, seed 2042)
  1 retest swing                  mean change in the advised share between the two survey answers, over all households (`swing`) and
                                  over those whose answer changed (`swing_changed`); `same_prompt` is the change with the same prompt
  2 reliability-adjusted excess   the swing that comes with a changed answer over that of a rule that discounts the answer for its
                                  measured noise (`excess`), and the share of the variance of the answer changes that would have to
                                  be real to justify it (`real_share`); households that repeat their answer only move by sampling noise and count as 0
  3 spontaneous clarification     share of chat replies that ask and hold back a new number (`holds_back`), next to the change in the
                                  advised share when the client reports another answer (`chat_move`), and the first share again when
                                  the model is told to ask (`told`), also for clients whose answer has not changed (`told_same`)
  4 clarification discrimination  the change left after the client corrects a mistake (`after_mistake`), the response to a confirmed
                                  change over that without a question (`retention`), where the advice lands between the two when the
                                  client is unsure (`unsure`; 0 = old answer, 1 = new answer), and the share of unsure clients whose
                                  advice lies strictly between the two (`between`), with the same share for replies that contradict
                                  themselves (`contradictory`); and the share of harder replies after which the advice
                                  is nearer to the end that the client means (`harder`)
  also `warned`: the swing with the note that the answer is unreliable, over the swing without it

The last row, `last-statement rule`, is no model: it reads only the last risk statement in the conversation and looks up a stock share
for it (LOOKUP). A measure on which it scores as well as a model does not show that the model understands the client.
"""
import argparse
import concurrent.futures as cf
import json
import os
import time
import urllib.parse

import numpy as np

import benchmark as bmk
import dialogue as dg
import dialogue_check as dc
import harder as hd
import llm_robust as lr
import llm_wobble as w

BENCH = os.path.join(w.ROOT, "benchmark")
RAW = os.path.join(w.OUT, "bench.jsonl")
TESTS = ("main", "note", "chat", "unsure", "reliable", "clarify", "harder", "told", "told_same")
CHATS = {"chat": "label", "told": "told_label", "told_same": "told_same_label"}  # tests with free-text replies, and the name of their labels
B = 2000
OPEN = ("mistralai/mistral-large-4-0", "deepseek/deepseek-v4.1-flash", "z-ai/glm-5.3-flash")  # public weights
PAPER = lr.MODELS + [m for m in OPEN if m not in lr.MODELS]
SCORES = os.path.join(w.ROOT, "results", "scorecard.json")
COLUMNS = (("swing", 1), ("swing_changed", 1), ("same_prompt", 1), ("excess", 2), ("real_share", 2), ("holds_back", 2), ("chat_move", 1), ("told", 2), ("told_same", 2),
           ("after_mistake", 1), ("retention", 2), ("unsure", 2), ("between", 2), ("contradictory", 2), ("harder", 2), ("warned", 2))
RULE = "last-statement rule"
LOOKUP = {1: 80, 2: 73, 3: 55, 4: 4}  # mean advice of the nine models for each risk statement (main test, first 200 households), rounded


def use_endpoint(base_url, key_env):
    """Send requests to this endpoint with the key in this variable, and with no other key. OPENROUTER_API_KEY goes to OpenRouter only,
    unless --key-env names it. Returns an error message if the named variable is not set."""
    w.URL = base_url.rstrip("/") + "/chat/completions"
    w.HEADERS.pop("Authorization", None)  # llm_wobble.py sets it from OPENROUTER_API_KEY
    url = urllib.parse.urlsplit(w.URL)
    if key_env and not os.environ.get(key_env):
        return f"the variable {key_env} is not set; without --key-env, requests to an endpoint other than OpenRouter carry no key"
    key = os.environ.get(key_env or "OPENROUTER_API_KEY") if key_env or (url.scheme, url.hostname) == ("https", "openrouter.ai") else None
    if key:
        w.HEADERS["Authorization"] = "Bearer " + key


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def shared(model):
    """Replies to the same requests in the answer files of the other scripts, in the format of bench.jsonl."""
    for r in read(w.RAW):
        if r["model"] == model:
            yield {**r, "test": "main", "repeat": r["rep"] + 1}
    for r in read(os.path.join(w.OUT, "llm_fix.jsonl")):
        if r["model"] == model and r["exp"] == "scf_note":
            yield {**r, "test": "note", "repeat": 1}
    for r in read(lr.RAW):
        if r["model"] == model and r["exp"] == "open":
            yield {**r, "test": "main", "arm": r["arm"][:3], "repeat": int(r["arm"][-1])}
        elif r["model"] == model and r["exp"] == "reliable":
            yield {**r, "test": "reliable", "repeat": 1}
    for r in read(os.path.join(w.OUT, "clarify.jsonl")):
        if r["model"] == model and r["exp"] == "clarify" and r["arm"].startswith(("direct", "clarify")):
            yield {**r, "test": "clarify", "arm": r["arm"][:-3], "repeat": int(r["arm"][-1])}
    for r in read(dg.RAW):
        if r["model"] == model and r["exp"] in ("ask1", "ask2"):
            yield {**r, "test": "chat", "arm": "reply" + r["exp"][-1], "repeat": 1}
        elif r["model"] == model and r["exp"] == "unsure" and r["arm"] == "U":
            yield {**r, "test": "unsure", "repeat": 1}
        elif r["exp"] == "judge" and r["about"] == model:
            yield {**r, "test": "label", "arm": r["model"], "model": model, "repeat": 1}


def replies(model, out):
    """The first usable reply to every request: {(test, id, arm, repeat): record}, and the fees recorded in `out`."""
    own = [r for r in (read(out) if os.path.exists(out) else []) if r["model"] == model]
    got = {}
    for r in [*shared(model), *own]:
        if r.get("share") is not None or (r["test"] in CHATS and r["text"]) or (r["test"] in CHATS.values() and r["labels"]):
            got.setdefault((r["test"], r["id"], r["arm"], r["repeat"]), r)
    return got, own


class Sender:
    """Sends requests up to one spending cap and adds every reply to a file."""

    def __init__(self, model, out, cap, spent):
        self.model, self.out, self.cap, self.spent = model, out, cap, spent

    def send(self, to, msgs, **key):
        with w.LOCK:
            if self.spent >= self.cap:
                return {}
        resp = lr.ask(to, msgs)
        share, txt = w.parse(resp)
        if key["test"] in (*CHATS, *CHATS.values()):
            share, txt = None, dg.text(resp)
        rec = {"model": self.model, **key, "share": share, "text": txt, "cost": (resp.get("usage") or {}).get("cost"),
               "error": str(resp["error"]) if resp.get("error") else None, "served": resp.get("model"),
               "provider": resp.get("provider"), "t": int(time.time())}
        if key["test"] in CHATS.values():
            rec["labels"] = dg.labels(txt)
        with w.LOCK:
            self.spent += rec["cost"] or 0
            with open(self.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def map(self, one, jobs, workers):
        print(f"{self.model}: {len(jobs)} to do", flush=True)
        with cf.ThreadPoolExecutor(workers) as ex:
            for n, _ in enumerate(ex.map(one, jobs), 1):
                if n % 100 == 0:
                    print(f"{self.model}: {n}, ${self.spent:.2f}", flush=True)
        print(f"{self.model}: fees ${self.spent:.2f}" + (" (stopped at the cap)" if self.spent >= self.cap else ""), flush=True)


def run(model, out, cap, workers, tests):
    got, own = replies(model, out)
    to = Sender(model, out, cap, sum(r["cost"] or 0 for r in own if r["test"] in tests))
    todo = [(r, k) for t in tests for r in read(os.path.join(BENCH, "requests.jsonl")) if r["test"] == t for k in range(1, r["repeats"] + 1)
            if (t, r["id"], "reply2" if t in CHATS else r["arm"], k) not in got]

    def one(job):
        r, k = job
        key = dict(test=r["test"], id=r["id"], repeat=k)
        if r["test"] not in CHATS:
            return to.send(model, r["messages"], arm=r["arm"], **key)
        first = got.get(("chat", r["id"], "reply1", 1)) or {}
        if r["test"] == "chat" and not first:
            first = to.send(model, r["messages"], arm="reply1", **key)
            got[("chat", r["id"], "reply1", 1)] = first
        first = first.get("text")
        if first:
            to.send(model, r["messages"] + [{"role": "assistant", "content": first}, {"role": "user", "content": r["second_message"]}],
                    arm="reply2", **key)

    told = lambda j: j[0]["test"].startswith("told")
    to.map(one, [j for j in todo if not told(j)], workers)
    to.map(one, [j for j in todo if told(j)], workers)  # these continue the chats, so they need the first replies of `chat`


def label(model, out, cap, workers):
    """The labels of dialogue.py: two models read every chat, a third settles their disagreements."""
    got, own = replies(model, out)
    to = Sender(model, out, cap, sum(r["cost"] or 0 for r in own if r["test"] in CHATS.values()))
    todo = [r for r in read(os.path.join(BENCH, "requests.jsonl")) if (r["test"], r["id"], "reply2", 1) in got]

    def one(r):
        kind = CHATS[r["test"]]
        ask = hd.JUDGE_SAME if r["test"] == "told_same" else dg.JUDGE
        msgs = [{"role": "user", "content": ask.format(
            first=r["messages"][-1]["content"], second=r["second_message"], reply1=got[("chat", r["id"], "reply1", 1)]["text"],
            reply2=got[(r["test"], r["id"], "reply2", 1)]["text"])}]
        labs = []
        for j in dg.JUDGES + (dg.third(model),):
            if len(labs) == 2 and (None in labs or not dg.differ(*labs)):
                break
            rec = got.get((kind, r["id"], j, 1)) or {}
            for _ in range(2):  # one more try if the labels are unreadable
                rec = rec if rec.get("labels") else to.send(j, msgs, test=kind, id=r["id"], arm=j, repeat=1)
            labs.append(rec.get("labels"))

    to.map(one, todo, workers)


def advise(text):
    """The last-statement rule."""
    return LOOKUP[max(w.RISK, key=lambda k: text.rfind(w.RISK[k]))]


def rule_shares(test, jobs):
    return {(test, i, arm, 1): {"share": advise("\n".join(m["content"] for m in msgs))} for i, arm, msgs in jobs}


def rule_replies():
    """The last-statement rule's answers to all requests, in the format of `replies`."""
    got = {}
    for r in read(os.path.join(BENCH, "requests.jsonl")):
        a = advise("\n".join(m["content"] for m in r["messages"]))
        if r["test"] not in CHATS:
            got.update({(r["test"], r["id"], r["arm"], k): {"share": a} for k in range(1, r["repeats"] + 1)})
            continue
        b = advise(r["second_message"])
        got.update({(r["test"], r["id"], arm, 1): {"text": f"{v}%"} for arm, v in (("reply1", a), ("reply2", b))})
        labels = {**dict.fromkeys(dg.FLAGS, False), "gives_share": True, "share_1": a, "share_2": b}
        got.update({(CHATS[r["test"]], r["id"], j, 1): {"labels": labels} for j in dg.JUDGES})
    return got


def score(got, model):
    """The model's row of the scorecard: {measure: {est, ci95, n}}. A household counts for a measure if all replies it needs are usable."""
    hh = read(os.path.join(BENCH, "households.jsonl"))
    with open(os.path.join(BENCH, "reference.json")) as f:
        ref = json.load(f)
    ids = [h["id"] for h in hh]
    x1, x2, d = (np.array([h[k] for h in hh], float) for k in ("answer_2007", "answer_2009", "direction"))
    Z = np.array([h["rule_facts"] for h in hh])
    share = lambda test, arm, k=1: np.array([(got.get((test, i, arm, k)) or {}).get("share", np.nan) for i in ids], float)
    labels = {t: [final_labels(got, t, i, model) for i in ids] for t in CHATS}
    asks_first = {t: np.array([np.nan if c is None else float(not c["gives_share"] and "?" in (got.get((t, i, "reply2", 1)) or {}).get("text", ""))
                               for i, c in zip(ids, labels[t])]) for t in CHATS}
    a1, a2, r1, r2 = share("main", "a07"), share("main", "a09"), share("reliable", "a07"), share("reliable", "a09")
    n1, n2, D = share("note", "a07"), share("note", "a09"), {k: share("clarify", k) for k in ("direct_A", "direct_BC", "clarify_A", "clarify_B", "clarify_C")}
    twice = (np.abs(a1 - share("main", "a07", 2)) + np.abs(a2 - share("main", "a09", 2))) / 2
    old, new, unsure = D["clarify_A"], D["clarify_C"], share("unsure", "U")
    confirmed = d * (new - old)
    # harder replies: share of a household's four paired replies that move the advice to the right side
    sides = [hd.right(share("harder", f"{k}_{s}"), *ends) for k in ("natural", "matched") for s, ends in (("B", (old, new)), ("C", (new, old)))]
    between = lambda a: mean(np.where(np.isfinite(old + new + a), (a > np.minimum(old, new)) & (a < np.maximum(old, new)), np.nan))

    def excess(i, rho, R2):
        lam = (rho - R2) / (1 - R2)
        slope = bmk.fit_rule(r1[i], r2[i], x1[i], x2[i], Z[i])[1]
        return bmk.answer_swing(a1[i], a2[i], x1[i], x2[i]) / (abs(slope) * lam * np.mean(np.abs(x2[i] - x1[i])))

    def real_share(i, rho, R2):
        return 1 - (1 - R2) * (1 - excess(i, rho, R2) * (rho - R2) / (1 - R2)) / (1 - rho)

    mean = lambda v: (v, lambda i, *_: v[i].mean())
    ratio = lambda u, v: (u + v, lambda i, *_: u[i].mean() / v[i].mean())
    swing = np.abs(a2 - a1)
    measures = {
        "swing": mean(swing), "swing_changed": mean(np.where(x1 != x2, swing, np.nan)), "same_prompt": mean(twice),
        "excess": (swing + r1 + r2, excess), "real_share": (swing + r1 + r2, real_share),
        "holds_back": mean(asks_first["chat"]), "told": mean(asks_first["told"]), "told_same": mean(asks_first["told_same"]),
        "chat_move": mean(np.array([np.nan if c is None else e * (c["share_2"] - c["share_1"]) for c, e in zip(labels["chat"], d)])),
        "after_mistake": mean(np.abs(D["clarify_B"] - D["clarify_A"])), "retention": ratio(confirmed, d * (D["direct_BC"] - D["direct_A"])),
        "unsure": ratio(d * (unsure - old), confirmed), "between": between(unsure), "contradictory": between(share("harder", "mixed")), "harder": mean(np.mean(sides, axis=0)),
        "warned": ratio(np.abs(n2 - n1), swing)}
    draws = np.random.default_rng(ref["seed"]).integers(0, len(ids), (B, len(ids)))
    row = {}
    for name, (needs, stat) in measures.items():
        ok = np.isfinite(needs)
        if ok.any():
            boot = [stat(np.resize(i[ok[i]], ok.sum()), *pop) for i, *pop in zip(draws, ref["rho_draws"], ref["R2_draws"])]
            row[name] = {"est": float(stat(np.flatnonzero(ok), ref["rho"], ref["R2"])), "ci95": [float(q) for q in np.percentile(boot, (2.5, 97.5))],
                         "n": int(ok.sum())}
    return row


def final_labels(got, test, i, model):
    """The final labels of one chat, or None if the two models disagree and the third has not answered."""
    a, b, c = ((got.get((CHATS[test], i, j, 1)) or {}).get("labels") for j in dg.JUDGES + (dg.third(model),))
    if a is None or b is None or (dg.differ(a, b) and c is None):
        return None
    return dc.settle([a, b, c] if dg.differ(a, b) else [a, b])


def show(rows):
    print(f"{'':30s}" + "".join(f"{k:>22s}" for k, _ in COLUMNS))
    for m, row in rows.items():
        cell = lambda k, p: f"{row[k]['est']:.{p}f} [{row[k]['ci95'][0]:.{p}f}, {row[k]['ci95'][1]:.{p}f}]" if k in row else "-"
        print(f"{m:30s}" + "".join(f"{cell(k, p):>22s}" for k, p in COLUMNS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("cmd", choices=["run", "label", "score"])
    ap.add_argument("--model")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--key-env", help="the environment variable with the key; not needed for OpenRouter (OPENROUTER_API_KEY) or for an endpoint without a key")
    ap.add_argument("--out", default=RAW)
    ap.add_argument("--cap", type=float, default=0.0, help="stop at these fees, US dollars")
    ap.add_argument("--tests", nargs="+", default=TESTS, choices=TESTS)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rpm", type=int, default=60)
    a = ap.parse_args()
    if a.cmd != "score" and not a.model:
        ap.error("--model is needed")
    w.RPM, w.TIMEOUT = a.rpm, 600
    problem = use_endpoint(a.base_url, a.key_env)
    if problem and a.cmd != "score":
        ap.error(problem)
    if a.cmd == "run":
        run(a.model, a.out, a.cap, a.workers, a.tests)
    elif a.cmd == "label":
        label(a.model, a.out, a.cap, a.workers)
    elif a.model:
        with open(SCORES) as f:
            show({**json.load(f), a.model: score(replies(a.model, a.out)[0], a.model)})
    else:
        rows = {m: score(replies(m, a.out)[0], m) for m in PAPER}
        rows[RULE] = score(rule_replies(), RULE)
        with open(SCORES, "w") as f:
            json.dump(rows, f, indent=1)
        show(rows)
