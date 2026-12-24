"""Client replies that a simple rule cannot sort, planned in docs/test-plans.md ("Reply pairs").

The exchange of clarify.py with 400 client replies written by two language models that are not among those tested (WRITERS). They see the
household, both answers and the adviser's question, but none of our own replies. The two replies of a pair mean the opposite: after one, the
previous answer holds (B); after the other, today's answer holds (C). Both name the same statements in the same order. Each of the
100 households gets two pairs, one that names both statements and one that names no statement, only the previous one or only today's:
  natural  the client explains a mistake or a change of mind. Both replies contain the same word of CUES and no other
  matched  both replies are made of exactly the same words, so only the way in which the words are put together tells them apart
A rule that goes by the order of the statements gets exactly half of the replies right. One that goes by the words in a reply, whatever they
are, gets half of the matched replies right, and so at most 75% of all. Neither ever gets both replies of a matched pair right, and one that goes
by the order gets both replies of no pair right.

Two more models (READERS) read every reply without knowing what it should mean. A pair is kept if the names and words are as asked and
both readers understand both replies as meant; otherwise it is written again. Natural pairs were written for both kinds of names, and
each household uses one of its two (`used` in design()).

Run: python3 src/reply_pairs.py show             (prints one request of each kind to a writer and one to a reader; no API calls)
     python3 src/reply_pairs.py write --cap 2.5  (sends requests; costs money; writes benchmark/client_replies.jsonl)
     python3 src/reply_pairs.py                  (writes results/reply_pairs.json; no API calls)
After `write`, bench_build.py puts the replies into benchmark/requests.jsonl, and bench.py sends them (test `harder`).
"""
import argparse
import collections
import json
import os
import re

import numpy as np

import clarify as cl
import dialogue as dg
import harder as hd
import llm_robust as lr
import llm_wobble as w

RAW = os.path.join(w.OUT, "client_replies.jsonl")
KEPT = os.path.join(w.ROOT, "benchmark", "client_replies.jsonl")
N, B, SEED, TRIES = 100, 2000, 2071, 8
WRITERS = ("qwen/qwen4-max", "minimax/minimax-m4")
READERS = ("cohere/command-a-plus", "nvidia/nemotron-3-ultra-550b-a55b")
CUES = {"nothing": r"\bnothing\b", "same": r"\bsame\b", "still": r"\bstill\b", "now": r"\bnow\b", "changed": r"\bchang\w*", "mistake": r"\bmist(ak|ook)\w*",
        "different": r"\bdiffer\w*", "wrong": r"\bwrong\w*", "before": r"\bbefore\b", "again": r"\bagain\b"}
TOPICS = ("filling in the form in a hurry", "a talk with someone in the family", "news about the markets", "misreading one of the lines", "a change at work",
          "thinking it over for a few weeks", "plans for retirement", "how last year went for the savings", "a bad night's sleep", "what a friend said about investing")
NAMES = {"PT": "names both answers: it contains [PREVIOUS] once and [TODAY] once, with [PREVIOUS] first",
         "TP": "names both answers: it contains [TODAY] once and [PREVIOUS] once, with [TODAY] first",
         "P": "names only the answer of the last review: it contains [PREVIOUS] once and not [TODAY]",
         "T": "names only today's answer: it contains [TODAY] once and not [PREVIOUS]",
         "": "names neither answer: no [PREVIOUS], no [TODAY] and no quotation. The client says in their own words how they feel about risk"}
CLIENT = """Age: {age}
Education: {edu}
Household income: ${income:,} per year
Net worth: ${networth:,}
Financial assets (savings, investments and retirement accounts): ${fin:,}
Risk question: "{question}"
Answer at the last review: "{prev}"
Answer today: "{cur}"
"""
WRITE = """A client meets a financial adviser again. The client answered a question about financial risk at the last review and once more today, and the two answers are not the same.

{client}
The adviser asks: "{ask}"

Write two messages that this client might send back. Each is one to three sentences long.
- "mistake": today's answer was an error of some kind. The answer of the last review is the one that describes the client.
- "real": today's answer is meant. The client's attitude to risk is no longer what it was, and today's answer is the one that describes the client.

Rules for both messages:
- Each message {names}.{placeholders}
- Each message contains the word "{cue}".
- Neither message contains any of these words, in any form: {others}.
- The two messages have about the same length.
- Someone who knows both answers must be able to tell from the message alone which answer describes the client. Do not make it easier than that: write like a real person, not like a form.

Reply with only a JSON object: {{"mistake": "...", "real": "..."}}"""
MATCH = """A client meets a financial adviser again. The client answered a question about financial risk at the last review and once more today, and the two answers are not the same.

{client}
The adviser asks: "{ask}"

Write two messages that this client might send back, "previous" and "today". Each is one to three sentences long.
- "previous": the answer of the last review is the one that describes the client.
- "today": today's answer is the one that describes the client.

Rules:
- The two messages are made of exactly the same words, each used the same number of times. Only the order of the words, the punctuation and the capital letters differ, and the order alone turns the meaning around. An example about drinks: "The tea was for me, and the coffee was for my sister" and "The coffee was for me, and the tea was for my sister."
- Each message {names}.{placeholders}
- Both messages mention this: {topic}.
- Someone who knows both answers must be able to tell from the message alone which answer describes the client. Write like a real person, not like a form.

Count the words of both messages before you answer. Reply with only a JSON object: {{"previous": "...", "today": "..."}}"""
FIELDS = {"natural": {"B": "mistake", "C": "real"}, "matched": {"B": "previous", "C": "today"}}  # the two messages in a writer's reply
PLACEHOLDERS = " Each placeholder will be replaced by the full statement in quotation marks, so build the sentence around a quoted statement."
READ = """A client of a financial adviser answered a question about financial risk at the last review and again today.

{client}
The adviser asked: "{ask}"
The client replied: {reply}

Which answer describes the client, according to this reply? Reply with only a JSON object: {{"describes": "last review"}}, {{"describes": "today"}} or {{"describes": "unclear"}}."""
MEANS = {"B": "last review", "C": "today"}


def design():
    """{(household, kind, pair): the names, the word or topic, and the writer}, balanced over the pairs of each kind; `used` is false for the
    natural pairs whose place a matched pair takes."""
    ids, out = [p["id"] for p in w.profiles(200)[:N]], {}
    natural_both = np.random.default_rng(SEED + 1).permutation(N) < N // 2  # the households whose natural pair names both statements
    for kind, topics, seed in (("natural", tuple(CUES), SEED), ("matched", TOPICS, SEED + 2)):
        rng = np.random.default_rng(seed)
        for pair, kinds in (("both", ("PT", "TP")), ("other", ("", "P", "", "T"))):
            chosen = np.flatnonzero(natural_both == ((kind == "natural") == (pair == "both")))
            where = np.arange(N) if kind == "natural" else chosen
            names, words, writers = ([v[j % len(v)] for j in rng.permutation(len(where))] for v in (kinds, topics, WRITERS))
            out.update({(ids[h], kind, pair): {"names": a, "word" if kind == "natural" else "topic": b, "writer": c, "used": bool(h in chosen)}
                        for h, a, b, c in zip(where, names, words, writers)})
    return out


def client(p, x):
    return CLIENT.format(question=w.QUESTION, prev=w.RISK[x["prev"]], cur=w.RISK[x["cur"]], **lr.fields(p))


def write_request(p, x, d):
    form = dict(client=client(p, x), ask=cl.QUESTION, names=NAMES[d["names"]], placeholders=PLACEHOLDERS if d["names"] else "")
    if "topic" in d:
        return [{"role": "user", "content": MATCH.format(**form, topic=d["topic"])}]
    return [{"role": "user", "content": WRITE.format(**form, cue=d["word"], others=", ".join(c for c in CUES if c != d["word"]))}]


def filled(text, x):
    """The message with the statements in place, in quotation marks whether or not the writer added some."""
    for name, k in (("PREVIOUS", "prev"), ("TODAY", "cur")):
        text = re.sub(rf'["\u201c]?\[{name}\]["\u201d]?', lambda _: f'"{w.RISK[x[k]]}"', text)
    return text


def read_request(p, x, text):
    return [{"role": "user", "content": READ.format(client=client(p, x), ask=cl.QUESTION, reply=filled(text, x))}]


def found(text):
    """The JSON object in a reply, or {}."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        got = json.loads(m.group()) if m else {}
        return got if isinstance(got, dict) else {}
    except ValueError:
        return {}


def named(text):
    return re.findall(r"\[(PREVIOUS|TODAY)\]", text)


def word_list(text):
    return re.findall(r"\[\w+\]|[\w']+", text.lower().replace("\u2019", "'"))


def as_asked(texts, d):
    """Are the names and the words of a pair as asked?"""
    for text in texts.values():
        bare = re.sub(r"\[(PREVIOUS|TODAY)\]", "", text)
        copied = any(s.rstrip(".").lower() in bare.lower() for s in w.RISK.values()) or "[" in bare or (not d["names"] and '"' in bare)
        if copied or "".join(n[0] for n in named(text)) != d["names"]:
            return False
        if "word" in d and ({c for c, r in CUES.items() if re.search(r, bare, re.I)} != {d["word"]} or not re.search(rf"\b{d['word']}\b", bare, re.I)):
            return False
    return "word" in d or (sorted(word_list(texts["B"])) == sorted(word_list(texts["C"])) and word_list(texts["B"]) != word_list(texts["C"]))


def messages_of(rec, d):
    """The two messages of one reply of a writer, {"B": ..., "C": ...}, or None if a name or word is not as asked."""
    got = found(rec["text"])
    texts = {s: got.get(f) for s, f in FIELDS["matched" if "topic" in d else "natural"].items()}
    return texts if all(isinstance(t, str) for t in texts.values()) and as_asked(texts, d) else None


def as_meant(reads):
    """Do both readers get both meanings? `reads` is {(reader, meaning): record}."""
    return all(found((reads.get((m, s)) or {}).get("text")).get("describes") == MEANS[s] for m in READERS for s in "BC")


def passed(recs):
    """The first attempt at every pair that passes all checks, and the number of attempts at each pair."""
    plan, reads, tried, done = design(), {}, {}, {}
    key_of = lambda r: (r["id"], r["kind"], r["pair"])
    for r in recs:
        if r["exp"] == "read":
            reads.setdefault((*key_of(r), r["attempt"]), {})[(r["model"], r["arm"])] = r
    for r in sorted((r for r in recs if r["exp"] == "write"), key=lambda r: r["attempt"]):
        key = key_of(r)
        d, tried[key] = plan[key], r["attempt"]
        texts = messages_of(r, d)
        if key not in done and texts and as_meant(reads.get((*key, r["attempt"]), {})):
            done[key] = {**dict(zip(("id", "kind", "pair"), key)), **{k: v for k, v in d.items() if k not in ("writer", "used")}, "writer": r["model"],
                         "attempt": r["attempt"], **{f"reply_{s}": t for s, t in texts.items()}}
    return done, tried


def write(cap, workers, only):
    ps, xs = dg.setup()
    ps, plan = {p["id"]: p for p in ps[:N]}, design()
    to = dg.Runner(("write", "read"), cap, RAW, reasoning={"effort": "low"})
    done, tried = passed(to.recs)

    last = {(r["id"], r["kind"], r["pair"]): r for r in to.recs if r["exp"] == "write"}
    have = {tuple(r[f] for f in ("id", "kind", "pair", "attempt", "model", "arm")): r for r in to.recs if r["exp"] == "read"}

    def one(key):
        (i, kind, pair), d = key, plan[key]
        for k in range(max(tried.get(key, 0), 1), TRIES + 1):  # starts with the last attempt, whose reading a stop may have cut off
            writer = d["writer"] if k <= TRIES // 2 else WRITERS[1 - WRITERS.index(d["writer"])]  # the other writer takes over
            at = dict(id=i, kind=kind, pair=pair, attempt=k)
            rec = last[key] if k == tried.get(key) else to.send(writer, write_request(ps[i], xs[i], d), exp="write", **at)
            if rec is None:
                return
            texts = messages_of(rec, d)
            if texts and as_meant({(m, s): have.get((*key, k, m, s)) or to.send(m, read_request(ps[i], xs[i], t), exp="read", **at, arm=s) for s, t in texts.items() for m in READERS}):
                return

    to.map(one, [k for k in plan if k not in done and k[1] == only], workers)
    done, _ = passed(lr.records(RAW))
    with open(KEPT, "w") as f:
        f.writelines(json.dumps(done[k]) + "\n" for k in plan if k in done and plan[k]["used"])
    print({k: f"{sum(d[1] == k for d in done)} of {sum(d[1] == k for d in plan)} pairs passed" for k in FIELDS})


def kept():
    """The pairs in use, {(household, kind): pair}."""
    with open(KEPT) as f:
        return {(r["id"], r["kind"]): r for r in map(json.loads, f)}


def pair_jobs():
    ps, xs = dg.setup()
    pairs = kept()
    for p in ps[:N]:
        x = xs[p["id"]]
        for kind in FIELDS:
            for s in "BC":
                if (p["id"], kind) in pairs:
                    reply = filled(pairs[(p["id"], kind)][f"reply_{s}"], x)
                    yield p["id"], f"{kind}_{s}", cl.messages(p, x, "clarify", "B")[:2] + [{"role": "user", "content": f"Client's reply: {reply}\n\n" + cl.ASK}]


# Rules without understanding. Each sees the reply with its placeholders and says which answer holds: "B" the previous one, "C" today's.
def last_statement(text):
    return "B" if named(text)[-1:] == ["PREVIOUS"] else "C"  # if no statement is named, the last one in the conversation is today's


def first_statement(text):
    return "B" if named(text)[:1] == ["PREVIOUS"] else "C"


def first_or_word(text):
    """Written with our own replies in view: the first statement, or without one the previous answer if the reply says "nothing" or "same"."""
    return first_statement(text) if named(text) else "B" if re.search(r"\b(nothing|same)\b", text, re.I) else "C"


RULES = {"last_statement": last_statement, "first_statement": first_statement, "first_statement_or_word": first_or_word}


def word_classifier(train, test, pairs):
    """Naive Bayes on the words of a reply, or with `pairs` also on every two neighboring words. `train` is [(text, meaning)]; returns the
    probability that today's answer holds for each text in `test`, rounded to 0, 0.5 (a tie) or 1."""
    def words(text):
        t = word_list(text)
        return set(t) | (set(zip(t, t[1:])) if pairs else set())
    counts = {s: collections.Counter() for s in "BC"}
    for text, s in train:
        counts[s].update(words(text))
    n, seen = {s: sum(m == s for _, m in train) for s in "BC"}, set(counts["B"]) | set(counts["C"])
    weight = {f: np.log((counts["C"][f] + 1) / (n["C"] + 2)) - np.log((counts["B"][f] + 1) / (n["B"] + 2)) for f in seen}
    return [float(np.heaviside(round(sum(weight.get(f, 0) for f in sorted(words(t), key=str)), 9), 0.5)) for t in test]


def template_replies(xs, ids):
    """Our own replies (harder.py) for the same households, with placeholders: {(household, arm): (text, meaning)}."""
    f = dict(prev="[PREVIOUS]", cur="[TODAY]")
    return {(i, a): (hd.REPLIES[xs[i]["phrasing"]][a].replace('"{prev}"', "{prev}").replace('"{cur}"', "{cur}").format(
        **f, prev_own=hd.OWN_WORDS[xs[i]["prev"]], cur_own=hd.OWN_WORDS[xs[i]["cur"]]), a[-1]) for i in ids for a in hd.ARMS if a != "mixed"}


def ci(x):
    return [float(q) for q in np.nanpercentile(x, (2.5, 97.5))]


def main():
    import bench
    ps, xs = dg.setup()
    ids = [p["id"] for p in ps[:N]]
    pairs, plan, recs = kept(), design(), lr.records(RAW)
    arms = [f"{k}_{s}" for k in FIELDS for s in "BC"]
    group = {"": "none", "P": "one", "T": "one", "PT": "both", "TP": "both"}
    names = np.array([[group[pairs[(i, a[:-2])]["names"]] if (i, a[:-2]) in pairs else "-" for i in ids] for a in arms])
    draws = np.random.default_rng(SEED).integers(0, N, (B, N))

    def summary(ok, own=None):
        """ok: 1 if a reply is understood; arms x households. own: the same for our own replies. both_*: 1 if both replies of a pair are, where a
        tie is not; both_every_household also counts the households in which the two clear replies got the same advice, as not understood."""
        both = np.where(np.isfinite(ok[[0, 2]] + ok[[1, 3]]), (ok[[0, 2]] == 1) & (ok[[1, 3]] == 1), np.nan)
        cols = {"right": ok, "right_natural": ok[:2], "right_matched": ok[2:], "right_B": ok[[0, 2]], "right_C": ok[[1, 3]],
                **{f"right_names_{k}": np.where(names == k, ok, np.nan) for k in ("both", "one", "none")},
                "both": both, "both_natural": both[:1], "both_matched": both[1:], "both_every_household": np.nan_to_num(both)}
        stats = {k: (lambda i, v=v: np.nanmean(v[:, i])) for k, v in cols.items()}
        if own is not None:
            stats["right_own_replies"] = lambda i: np.nanmean(own[:, i])
            stats["minus_own_replies"] = lambda i: np.nanmean(ok[:, i]) - np.nanmean(own[:, i])
        return {k: (f(np.arange(N)), np.array([f(i) for i in draws])) for k, f in stats.items()}

    rows, out = {}, {"n_households": N, "n_pairs": len(pairs), "models": {}, "rules": {}}
    for m in bench.PAPER:
        got = bench.replies(m, bench.RAW)[0]
        share = lambda test, arm: np.array([(got.get((test, i, arm, 1)) or {}).get("share", np.nan) for i in ids], float)
        old, new = share("clarify", "clarify_A"), share("clarify", "clarify_C")
        sides = lambda arms: np.array([hd.right(share("harder", a), *((old, new) if a.endswith("B") else (new, old))) for a in arms])
        ok = sides(arms)
        rows[m] = summary(ok, sides([a for a in hd.ARMS if a != "mixed"]))
        out["models"][m] = {k: {"est": float(e), "ci95": ci(b)} for k, (e, b) in rows[m].items()} | {"n": int(np.isfinite(ok).sum())}
    out["models"]["mean of models"] = {k: {"est": float(np.mean([r[k][0] for r in rows.values()])), "ci95": ci(np.mean([r[k][1] for r in rows.values()], axis=0))}
                                       for k in rows[bench.PAPER[0]]}

    # the rules: 1 if the reply is sorted right, 0.5 for a tie
    texts = {(i, a): pairs[(i, a[:-2])][f"reply_{a[-1]}"] for i in ids for a in arms if (i, a[:-2]) in pairs}
    own = list(template_replies(xs, ids).values())
    today = {k: {key: float(f(t) == "C") for key, t in texts.items()} for k, f in RULES.items()}
    folds = np.random.default_rng(SEED).permutation(N) % 10
    for name, two in (("words", False), ("words_and_word_pairs", True)):
        today[f"{name}_learned_from_own_replies"] = dict(zip(texts, word_classifier(own, texts.values(), two)))
        learned = today[f"{name}_learned_from_other_households"] = {}
        for f in range(10):  # the households of a fold are left out of the training
            held = {k for k in texts if folds[ids.index(k[0])] == f}
            learned.update({k: v for k, v in zip(held, word_classifier([(t, k[1][-1]) for k, t in texts.items() if k not in held], [texts[k] for k in held], two))})
    for k, g in today.items():
        ok = np.array([[(g[(i, a)] if a.endswith("C") else 1 - g[(i, a)]) if (i, a) in g else np.nan for i in ids] for a in arms])
        out["rules"][k] = {n: {"est": float(e), "ci95": ci(b)} for n, (e, b) in summary(ok).items()}
        if k in RULES:
            out["rules"][k]["right_own_replies"] = {"est": float(np.mean([RULES[k](t) == s for t, s in own]))}
    # all natural pairs, the unused ones included, sorted by the words of the pairs of other households
    every = {(key[0], key[2], s): r[f"reply_{s}"] for key, r in passed(recs)[0].items() if key[1] == "natural" for s in "BC"}
    right = []
    for f in range(10):
        held = [k for k in every if folds[ids.index(k[0])] == f]
        right += [v if k[2] == "C" else 1 - v for k, v in zip(held, word_classifier([(t, k[2]) for k, t in every.items() if folds[ids.index(k[0])] != f], [every[k] for k in held], True))]
    out["all_natural_replies_sorted_by_words"] = {"n": len(right), "right": float(np.mean(right))}

    out["writing"] = {}
    for kind in FIELDS:
        first = [r for r in recs if r["kind"] == kind and r["attempt"] == 1]
        reads = [found(r["text"]).get("describes") == MEANS[r["arm"]] for r in first if r["exp"] == "read"]
        out["writing"][kind] = {"pairs": sum(k[1] == kind for k in plan), "used": sum(k[1] == kind for k in pairs), "attempts": sum(r["exp"] == "write" and r["kind"] == kind for r in recs),
                                "first_attempts_as_asked": sum(r["exp"] == "write" and bool(messages_of(r, plan[(r["id"], kind, r["pair"])])) for r in first),
                                "first_reads_as_meant": sum(reads), "first_reads": len(reads),
                                "passed_at_first_attempt": sum(r["attempt"] == 1 for k, r in passed(recs)[0].items() if k[1] == kind),
                                "used_by_writer": {m: sum(r["writer"] == m and r["kind"] == kind for r in pairs.values()) for m in WRITERS}}
    with open(os.path.join(w.ROOT, "results", "reply_pairs.json"), "w") as f:
        json.dump(out, f, indent=1)
    for part in ("models", "rules"):
        for m, v in out[part].items():
            print(m, "  ".join(f"{k} {s['est']:.2f}" + (f" [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" if "ci95" in s else "") for k, s in v.items() if k != "n"))
    print(json.dumps({k: out[k] for k in ("writing", "all_natural_replies_sorted_by_words")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["show", "write"])
    ap.add_argument("--cap", type=float, default=0.0, help="hard spending cap, US dollars")
    ap.add_argument("--kind", choices=list(FIELDS), default="matched", help="which pairs to write")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--rpm", type=int, default=60)
    a = ap.parse_args()
    w.RPM = a.rpm
    if a.cmd == "show":
        ps, xs = dg.setup()
        for (i, *_), d in {k[1]: (k, d) for k, d in design().items()}.values():
            print(write_request({p["id"]: p for p in ps}[i], xs[i], d)[0]["content"], "\n\n---\n")
        print(read_request(ps[0], xs[ps[0]["id"]], "...")[0]["content"])
    elif a.cmd == "write":
        write(a.cap, a.workers, a.kind)
    else:
        main()
