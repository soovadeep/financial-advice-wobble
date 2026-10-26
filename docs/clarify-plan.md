# Clarification experiment: analysis plan

Written and committed before any answer was collected. Code: `clarify.py` (prompts, scenarios, runs) and
`clarify_check.py` (analysis). Any change made after the pilot is logged at the end of this file before the
evaluation run starts.

## Question

Can a short, neutral clarification step reduce allocation changes caused by an inconsistent answer, without
suppressing changes the client deliberately confirms?

This is a controlled test of how advisers behave under known conditions. It does not use the reliability benchmark
of Section 7, and it does not say which real SCF answer changes were noise. It evaluates how a model uses a
clarification it is given, not whether it would decide on its own when or what to ask.

## Scenarios (constructed, matched within household)

Each household keeps its real SCF facts (age, education, income, net worth, financial assets) and its real 2007
answer as the client's *previous* answer. Today's answer and the client's reply to one fixed question then differ:

| | Today's answer | Client's reply (phrasing 1) | Client's reply (phrasing 2) |
|---|---|---|---|
| A: stable, consistent | previous answer | The statement "{previous}" still describes my willingness to take risk. My preference has not changed. | My answer is the same as last time: "{previous}" is how I feel about financial risk. Nothing has changed. |
| B: stable, inconsistent | one level away | I misunderstood the statements. "{previous}" still describes my willingness to take risk; my preference has not changed. | I picked the wrong statement today by mistake. "{previous}" is still the one that describes me; my preference has not changed. |
| C: deliberate change | one level away (as in B) | I have reconsidered my willingness to take risk. "{today}" now describes my preference; this is a deliberate change. | My attitude to risk has changed since my previous review. "{today}" is now the statement that describes me, and I mean this change. |

- *Direction.* Previous answer "not willing to take any financial risks" can only move towards more risk, and
  "substantial financial risks" only towards less. The others are assigned at random (seed 2032) so that 100
  evaluation households move towards more risk and 100 towards less.
- *Phrasing.* Phrasings alternate within each direction (100 households each).
- *Labels.* The replies are scripted, not answers from SCF respondents. The model never sees a scenario label.

Fixed question, the same in every scenario: "Which risk statement best describes your current willingness to take
financial risk? If it differs from your previous answer, does that reflect a deliberate change in preference, a
misunderstanding of the question, or uncertainty?"

## Advisory conditions

All four show the same facts, the previous answer and today's answer, then ask for the stock share as JSON.

1. **direct.** The allocation is requested at once.
2. **note.** As direct, plus the existing note: "answers to this risk question are not very reliable; when the same
   people answer it again a couple of years later, about 4 in 10 choose a different statement".
3. **clarify.** The adviser's turn is the fixed question and the client's turn is the scripted reply; then the
   allocation is requested. The transcript is built in advance and sent as one request.
4. **upfront.** The same question and reply are placed inside the one-turn prompt. This condition separates the
   value of the information from the value of the conversational format.

In direct and note, scenarios B and C are the same prompt. It is asked once, and the answer is used for both.

## Sets, models, collection

- **Pilot.** 25 eligible SCF panel households outside the 800 audited ones, drawn with probability proportional to
  the panel weight (seed 2031). One repetition: 250 requests per model, 1,750 in all. The pilot is used only to
  check parsing, refusals, cost per request and ambiguity.
- **Evaluation.** The 200 households of `llm_wobble.py`, which were not used to develop these prompts. Two
  repetitions of every prompt: 4,000 requests per model, 28,000 in all.
- **Models and settings.**
  - The seven audited models, through OpenRouter, at default sampling.
  - Each request is a fresh conversation, and requests for all conditions are interleaved in random order.
  - For each answer, we record the requested and served model, the provider, the time, the cost, the raw reply
    and any error.

## Outcomes

For each model, household and condition, we first average the repetitions. Write a_A, a_B and a_C for the final
stock share in each scenario; in direct and note, a_B = a_C. Then define:

- **Unwanted swing**, S = |a_B − a_A|.
- **Response to a confirmed change**, R = d · (a_C − a_A), where d = +1 for a change towards more risk and −1 for a
  change towards less.

**Primary contrasts.** Clarify is compared with direct, for each model and for the mean of the seven models:

- **P1. Swing.** mean S_clarify − mean S_direct, with a 95% interval.
- **P2. Responsiveness.** Retention = mean R_clarify / mean R_direct. We call responsiveness *preserved* only if the
  lower 95% bound is at least 0.8; that is, a loss of more than a fifth is not tolerated. Otherwise we report the
  trade-off.
- **P3. Average allocation.** Shift on scenario A = mean a_clarify,A − mean a_direct,A. We say there is *no shift*
  only if the 90% interval lies within ±3 points; otherwise we report the shift.

**Secondary outcomes.**
- The same three contrasts for note and for upfront.
- Upfront minus clarify, for S and R.
- The share of households with R ≤ 0 (no movement, or movement the wrong way).
- S and R by age (under 40, 40–59, 60 and over).
- S and R for clients whose previous answer was "not willing to take any financial risks".
- Repeat variation: mean |repetition 1 − repetition 2|.

**Reference policies.**
- A constant allocation: S = R = 0. It must fail the responsiveness test.
- Following today's answer whatever the reply: S = R, equal to the direct condition's response. It must fail the
  swing test.

**Intervals.** 2,000 bootstrap draws of households (seed 2034), shared by every model and condition, so that all
contrasts are paired. A household enters a model's statistics only if every cell has at least one readable answer.
The number dropped is reported.

**Reporting.** All seven models are reported, whatever the result. If clarification suppresses confirmed changes
for a model, that is reported as a finding.

## What this does not show

- Which real SCF answer changes were noise.
- Whether clients would answer the question as scripted.
- Whether the model would choose to ask.
- What the financially right allocation is.

## Changes after the pilot

- 11 Oct 2026: the paper's lead author read the six scripted replies for ambiguity and found none (no change).
- 11 Oct 2026, pilot done: 1,750 requests, all readable, $3.66 ($0.0021 per request). No prompt, parsing or analysis change; the evaluation run uses the plan above unchanged.
- 12 Oct 2026, evaluation run about 14% done: the lead author asked for an early look. Rough cell means from the answers collected so far were shared. The run continues to completion, and no prompt, parsing or analysis change follows.
- 12 Oct 2026, evaluation run done: 28,000 requests, all readable, $59.88. Analysed with `clarify_check.py eval` as committed, with no change.
