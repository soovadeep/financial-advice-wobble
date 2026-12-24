"""One file with every recorded reply and the messages it answers, in one format, for an archive such as Zenodo or Hugging Face.

The files in answers/ keep the format of the script that wrote them and leave out the messages, which the scripts can rebuild. This script rebuilds
them and writes release/replies.jsonl.gz, one JSON object per attempt:

  survey          scf_2007_09 (US panel), scf_2022 or basel_berlin
  test            the test, as named in the answer files (`main` for llm_wobble.py); `household`, `version`, `repeat`: which profile, which version
                  of it (for example a07 = 2007 answer) and which repeat
  model           the model asked for; `served_model`, `provider` and `time_utc` say what answered, where that was recorded
  messages        the conversation sent, as a list of {role, content}
  reply           the text of the reply; `stock_share` the number read from it; `labels` the fields read from a labeling reply
  fee_usd, error  the reported fee, and the error message of a failed attempt

Run: python3 src/export_dataset.py   (needs data/, see fetch_data.py; no API calls)
"""
import collections
import gzip
import json
import os
import time

import bench
import chat_variants as cv
import clarify as cl
import dialogue as dg
import full_profile as fp
import harder as hd
import llm_fix as fx
import llm_robust as lr
import llm_wobble as w
import reply_pairs as rp
import trust_notes as tn

OUT = os.path.join(w.ROOT, "release", "replies.jsonl.gz")
user = lambda text: [{"role": "user", "content": text}]


def prompts():
    """{(file, test, household, version): messages} for every request that does not contain a model reply."""
    out = {("llm_wobble", "main", p["id"], arm): user(w.prompt(p, arm)) for p in w.profiles(200) for arm in ("a07", "a09")}
    out.update({("llm_fix", exp, pid, arm): user(text) for _, exp, pid, arm, text in fx.jobs(["any"])})
    for job in lr.JOBS.values():
        out.update({("llm_robust", exp, pid, arm): msgs for exp, pid, arm, msgs in job()})
    for which in ("pilot", "eval"):
        out.update({("clarify", exp, pid, arm): msgs for exp, pid, arm, msgs in cl.jobs(which)})
    out.update({("dialogue", exp, pid, arm): msgs for exp, pid, arm, msgs in dg.unsure_jobs()})
    out.update({("full_profile", exp, pid, arm): msgs for k in (1, 2) for exp, pid, arm, msgs in fp.jobs(k)})
    out.update({("trust_notes", exp, pid, arm): msgs for exp, pid, arm, msgs in tn.jobs()})
    out.update({("bench", "harder", pid, arm): msgs for pid, arm, msgs in hd.harder_jobs()})
    for r in bench.read(os.path.join(bench.BENCH, "requests.jsonl")):
        if r["test"] not in bench.CHATS:
            out[("bench", r["test"], r["id"], r["arm"])] = r["messages"]
    return out


def chat_messages(test, r, first, chats, told=None):
    """The messages of a chat reply or of the request to label a chat; `first` holds the client's two messages and `chats` the replies used.
    `told` is the test with the instruction to ask that the second reply comes from, if any."""
    one, two = first
    model = r.get("about") or r["model"]
    reply1 = chats.get((model, r["id"], 1))
    if test in ("ask1", "reply1"):
        return user(one)
    if test in ("ask2", "reply2"):
        system = [{"role": "system", "content": hd.TOLD}] if told else []
        return system + user(one) + [{"role": "assistant", "content": reply1}, {"role": "user", "content": two}]
    return user((hd.JUDGE_SAME if told == "told_same" else dg.JUDGE).format(first=one, second=two, reply1=reply1, reply2=chats.get((model, r["id"], told or 2))))


def rows():
    known = prompts()
    ps, xs = dg.setup()
    texts = {p["id"]: dg.client(p, xs[p["id"]]) for p in ps}
    same = {p["id"]: dg.client(p, {**xs[p["id"]], "cur": xs[p["id"]]["prev"]}) for p in ps}
    files = {f: lr.records(os.path.join(w.OUT, f + ".jsonl")) for f in ("llm_wobble", "llm_fix", "llm_robust", "clarify", "dialogue", "bench", "full_profile", "chat_variants", "client_replies", "trust_notes")}
    longer = {(m, t, i): msgs for m in bench.PAPER for t in cv.TESTS for i, msgs in cv.chats(t, cv.first_replies(m))}
    said = {(r["model"], r["exp"], r["id"]): r["text"] for r in files["chat_variants"] if r["exp"] in cv.TESTS and r["text"]}
    pairs, household = rp.design(), {p["id"]: p for p in ps}
    written = {(r["id"], r["kind"], r["pair"], r["attempt"]): rp.messages_of(r, pairs[(r["id"], r["kind"], r["pair"])]) for r in files["client_replies"] if r["exp"] == "write"}
    chats = {}
    for r in files["dialogue"] + files["bench"]:
        turn = {"ask1": 1, "ask2": 2, "reply1": 1, "reply2": 2}.get(r["exp"] if "exp" in r else r["arm"])
        turn = r["test"] if r.get("test") in ("told", "told_same") else turn
        if turn and r["text"]:
            chats.setdefault((r["model"], r["id"], turn), r["text"])
    for f, recs in files.items():
        for r in recs:
            test, arm = r.get("exp") or r.get("test") or "main", r.get("arm")
            asked, about = r["model"], r.get("about")
            repeat = r["repeat"] if "repeat" in r else r.get("rep", 0) + 1
            if f == "dialogue" and test in ("ask1", "ask2", "judge"):
                msgs = chat_messages(test, r, texts[r["id"]], chats)
            elif f == "bench" and test in (*bench.CHATS, *bench.CHATS.values()):
                labels = test in bench.CHATS.values()
                told = test.removesuffix("_label") if test.startswith("told") else None
                msgs = chat_messages("label" if labels else arm, r, (same if told == "told_same" else texts)[r["id"]], chats, told)
                if labels:
                    asked, about = arm, r["model"]
            elif f == "chat_variants" and test == "judge":
                test, arm = r["test"] + "_label", None
                msgs = cv.label_request(r["test"], longer[(about, r["test"], r["id"])], said[(about, r["test"], r["id"])])
            elif f == "chat_variants":
                msgs = longer[(asked, test, r["id"])]
            elif f == "client_replies":
                key = r["id"], r["kind"], r["pair"]
                x = household[r["id"]], xs[r["id"]]
                msgs = rp.write_request(*x, pairs[key]) if test == "write" else rp.read_request(*x, written[(*key, r["attempt"])][arm])
                test, arm, repeat = f"client_reply_{test}", "_".join([*key[1:], *([arm] if arm else [])]), r["attempt"]
            else:
                msgs = known[(f, test, r["id"], arm)]
            if arm and arm[-3:-1] == "_r":
                repeat = int(arm[-1])
            survey = "basel_berlin" if test.startswith("bb") else "scf_2022" if test == "curve" else "scf_2007_09"
            t = r.get("t")
            yield {"survey": survey, "test": test, "household": r["id"], "version": about or arm, "repeat": repeat, "model": asked,
                   "served_model": r.get("served"), "provider": r.get("provider"),
                   "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else None, "messages": msgs, "reply": r["text"],
                   "stock_share": r.get("share"), "labels": r.get("labels"), "fee_usd": r.get("cost"), "error": r["error"]}


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    count = collections.Counter()
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        for r in rows():
            f.write(json.dumps(r) + "\n")
            count[r["test"]] += 1
    print(sum(count.values()), "attempts;", dict(count))
