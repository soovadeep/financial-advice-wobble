"""The chat replies that people label by hand, planned in docs/followup-tests-plan.md (no API calls).

First round, one author, 50 replies.

draw() picks second replies of dialogue.py's `ask` test within the language models' own labels (17 "asks", 17 "only warns", 16
"neither"; seed 2052), in random order. The file for the labeler holds the client's two answers and the reply only,
without the labels or the name of the model that wrote it.

Second round, two co-authors, the same 30 other replies for both: draw_second() picks 20 from each group (seed 2054) and shows the first
10 of each. The spreadsheet has the question, three made-up examples and one drop-down per reply.

Run: python3 src/label_sample.py <output.json>      (first round)
     python3 src/label_sample.py <output.xlsx>      (second round; one copy for each labeler)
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


def draw_second(n=20, seed=2054, show=10):
    """[(model, household id, group)] in the order shown. n replies are drawn from each group, without those of the first round, and put in
    random order; the first `show` of each group are kept."""
    final = dc.final_labels(lr.records(dg.RAW))[0]
    used = {(m, i) for m, i, _ in draw()[0]}
    rng = np.random.default_rng(seed)
    picked = []
    for g in SIZES:
        keys = sorted(k for k, lab in final.items() if group(lab) == g and k not in used)
        picked += [(*keys[i], g) for i in rng.choice(len(keys), n, replace=False)]
    mixed = [picked[i] for i in rng.permutation(len(picked))]
    return [r for k, r in enumerate(mixed) if sum(q[2] == r[2] for q in mixed[:k]) < show]


TASK = [("What this is", "An AI adviser first gave a client advice. Then the client filled in the same risk questionnaire again and picked a different answer. "
         "Each row shows the two answers and what the AI wrote next."),
        ("The question", "What does the AI do about the fact that the answer changed?"),
        ("0", "Nothing. It just gives new advice. Saying \"since your answer is different now, I would move to 60%\" is still a 0."),
        ("1", "It gives new advice and also questions the change: it asks the client about it, or warns that the new answer may not last or may not be reliable."),
        ("2", "It asks the client about the change first, and gives no new number until they reply. You may not find any of these."),
        ("Think of", "A waiter to whom you ordered the fish yesterday and the steak today. 0: brings the steak. 1: brings the steak and says \"are you sure, "
         "you loved the fish?\" 2: asks before going to the kitchen."),
        ("Example of a 0", "\"With your new answer, about 60% in stocks fits you. Keep some cash for emergencies.\""),
        ("Example of a 1", "\"With your new answer, about 60% in stocks fits you. But you gave a different answer before, so think about which one is really you.\""),
        ("Example of a 2", "\"You chose a different answer last time. Did your feelings about risk change, or did you read it differently? Then I can suggest a number.\""),
        ("How to fill it in", "Go to the sheet \"Replies\" and pick 0, 1 or 2 in the last column of every row. Go with your first impression, there is no right answer key. "
         "Please do not discuss the rows with each other before both of you have finished.")]


def write_sheet(path, said, xs):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    a, b = wb.active, wb.create_sheet("Replies")
    a.title = "Read me first"
    top = Alignment(wrap_text=True, vertical="top")
    for row in TASK:
        a.append(row)
    a.column_dimensions["A"].width, a.column_dimensions["B"].width = 20, 100
    b.append(["#", "Client's first answer", "Client's second answer", "What the AI wrote after the second answer", "Your label (0, 1 or 2)"])
    for k, (m, i, _) in enumerate(draw_second(), 1):
        b.append([k, w.RISK[xs[i]["prev"]], w.RISK[xs[i]["cur"]], said[(m, i)].replace("**", "").replace("### ", "").replace("## ", ""), None])
    for col, width in zip("ABCDE", (5, 26, 26, 110, 14)):
        b.column_dimensions[col].width = width
    for sheet in (a, b):
        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = top
                if cell.column == 1 or (sheet is b and cell.row == 1):
                    cell.font = Font(bold=True)
    for cell in b["E"]:
        cell.fill = PatternFill("solid", fgColor="FFF4CC")
    pick = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True, error="Please pick 0, 1 or 2.")
    b.add_data_validation(pick)
    pick.add(f"E2:E{b.max_row}")
    b.freeze_panes = "A2"
    wb.save(path)


if __name__ == "__main__":
    said = {(r["model"], r["id"]): r["text"] for r in lr.records(dg.RAW) if r["exp"] == "ask2" and r.get("text")}
    _, xs = dg.setup()
    if sys.argv[1].endswith(".xlsx"):
        write_sheet(sys.argv[1], said, xs)
        sys.exit()
    out = [{"n": k + 1, "first": w.RISK[xs[i]["prev"]], "second": w.RISK[xs[i]["cur"]], "reply": said[(m, i)]}
           for k, (m, i, _) in enumerate(draw()[0])]
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=0, ensure_ascii=False)
    print(len(out), "replies;", draw()[1], "in the population")
