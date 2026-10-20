# Same Person, Different Advice

Code and results for the working paper *Same Person, Different Advice: Auditing LLM Financial Advice with
Repeated Risk-Tolerance Responses.*

AI financial advisers set a client's stock share largely from one stated-risk question. People answer that
question differently when asked again, so the same household gets different advice depending on the day it
answered. This repo measures both halves: how much the stated-risk answer moves on a retest (SCF 2007–09
panel, Basel–Berlin retest), and how much seven LLM advisers' stock-share advice moves when only that answer
changes. The main metric is advice consistency per person, reported as the swing between a person's two
answers and as the swing/spread ratio (swing divided by the spread of advice across people). It also tests
three ways to reduce the swing: a note that the answer is noisy, three extra money questions, and, in a
scripted test, one clarifying question about the changed answer.

Results are in [RESULTS.md](RESULTS.md); the paper source is in `paper/` (compiled draft: `paper/main.pdf`). The repo holds the replies to all 77,014
requests behind the paper (about $161 of API calls), so every number can be rebuilt without calling a model.

## Data

Nothing in `data/` is committed. `fetch_data.py` downloads all of it (about 160 MB, a few minutes):

| Source | Files | Used by |
|---|---|---|
| Survey of Consumer Finances 2007–09 panel, Federal Reserve (public domain) | `scf2009ps.zip` (full public file), `rscfp2009panelexcel.zip` (summary extract, trimmed to `scfp2009panel_small.csv`) | `scf_panel_retest.py`, `llm_wobble.py`, and the scripts that use its households (`llm_fix.py`, `llm_robust.py`, `who_bears.py`, `benchmark.py`, `mechanisms.py`, `review_checks.py`, `reliable_check.py`, `clarify.py`) |
| Survey of Consumer Finances 2022, Federal Reserve (public domain) | `scfp2022excel.zip`, `scf2022s.zip` | `llm_audit_pilot.py` and `llm_robust.py curve` (both through `scf_test.py`) |
| Basel–Berlin Risk Study, Frey et al. (2017, *Science Advances*) and Pedroni et al. (2017, *Nature Human Behaviour*), [osf.io/rce7g](https://osf.io/rce7g), CC-BY 4.0 | questionnaire scores and raw answers, main session and the Berlin and Basel retests | `rating_retest.py`, `llm_fix.py`, `llm_robust.py bbfix`, `benchmark.py` |

## Setup

Tested with Python 3.13.

```
pip install -r requirements.txt
python3 fetch_data.py
```

## Scripts

| Script | What it measures | Writes | Calls an LLM |
|---|---|---|---|
| `scf_panel_retest.py` | How often SCF panel households give a different risk answer in 2009 than in 2007 | `scf-panel-retest-results.json` | no |
| `rating_retest.py` | Retest noise of the Basel–Berlin financial risk rating, and how far that noise would move advice | `rating-retest-results.json` | no |
| `llm_audit_pilot.py` | Pilot: how much two Claude models lean on the risk rating compared with real SCF holdings | `llm-audit-results.json` | no (answers were collected by hand, in `llm-audit/`) |
| `llm_wobble.py` | Seven models, 200 SCF panel households, 2007 vs 2009 risk answer | `llm-wobble/raw.jsonl`, `llm-wobble-results.json` | `run` only |
| `llm_fix.py` | Two fixes: a "this answer is noisy" note, and three money questions; Basel–Berlin retest people | `llm-fix/raw.jsonl`, `llm-fix-results.json` | `run` only |
| `llm_robust.py` | Robustness: three prompt wordings, 600 more SCF panel households, advice at every 0–10 answer for 100 SCF 2022 households; Basel–Berlin rerun with the corrected rating (`bbfix`); the first 100 households at temperature 0 (`temp0`); the first 200 households with a note that the answer is very reliable (`reliable`) | `llm-robust/raw.jsonl`, `llm-robust-results.json` | `run` only |
| `who_bears.py` | Who bears the wobble: swing and answer changes by net worth, income, age and education, 800 households | `who-bears-results.json` | no |
| `error_bars.py` | 95% bootstrap intervals for the wobble and fix results, and the design-consistent estimator | `error-bars-results.json` | no |
| `benchmark.py` | Reliability benchmark: how much each model's advice should move given the answer's reliability | `benchmark-results.json` | no |
| `mechanisms.py` | Checks behind the reviewer answers: each model's implied reliability, why the noise note raises average advice, age and wealth on the response curves, the swing regression on age, wealth, income and education, and the benchmark redone on a latent scale that treats the four SCF answers as ordinal (polychoric correlation, ordered probit) | `mechanisms-results.json` | no |
| `review_checks.py` | Checks behind the second outside review: paired wording differences, what the noise note changes in each model's advice rule, answer changes on the audited households, and the accounting of every request | `review-checks-results.json` | no |
| `reliable_check.py` | Plain vs "very reliable" answer slopes; the corrected benchmark (rule fitted under the "very reliable" note) against the original, at the estimated and assumed reliabilities and on the latent scale, with paired intervals | `reliable-check-results.json` | no |
| `clarify.py` | Clarification test: scripted scenarios in which today's risk answer differs from the previous one and the client, asked, says it was a mistake or a deliberate change; four advisory conditions (plan in `CLARIFY_PLAN.md`, fixed before any answer was collected) | `llm-robust/raw.jsonl` (experiments `clarifypilot`, `clarify`) | `run` only |
| `clarify_check.py` | Analysis of the clarification test (`eval`, or `pilot` for the pilot run) as fixed in the plan: unwanted swing, response to a confirmed change, retention and level shift, with paired household bootstrap intervals | `clarify-results.json`, `clarify-pilot-results.json` | no |
| `paper/make_assets.py` | Tables and figures of the paper draft (`paper/main.tex`, ACM `acmart` for FAccT 2027; the ACL draft is in git history). Figure text is set by LaTeX in Linux Libertine when the `libertine`, `newtx` and `cm-super` packages are installed, otherwise in matplotlib's serif | `paper/tables/`, `paper/figures/` | no |
| `scf_test.py` | Helper: `llm_audit_pilot.py` imports its SCF 2022 loader and weighted OLS | | no |
| `fetch_data.py` | Downloads the data above | `data/` | no |

The analyses re-run from the committed raw answers without any API calls:

```
python3 scf_panel_retest.py
python3 rating_retest.py          # reads llm-audit-results.json
python3 llm_wobble.py analyze
python3 llm_fix.py analyze        # also reads llm-wobble/raw.jsonl
python3 error_bars.py
python3 benchmark.py
python3 llm_robust.py analyze
python3 who_bears.py
python3 mechanisms.py            # reads benchmark-results.json
python3 review_checks.py
python3 reliable_check.py
python3 clarify_check.py eval
python3 clarify_check.py pilot
python3 paper/make_assets.py      # then in paper/: pdflatex main, bibtex main, pdflatex main twice
```

Do not re-run `llm_audit_pilot.py` without reading the reproducibility notes below: with today's SCF 2022
file it overwrites `llm-audit-results.json` with numbers that no longer match the pilot's answers.

### Running the LLM experiments

`run` sends requests to OpenRouter (`https://openrouter.ai/api/v1/chat/completions`) and costs money:

| Run | Cost |
|---|---|
| `llm_wobble.py` | $10.52 |
| `llm_fix.py` | $22.41 |
| `llm_robust.py` wording, more, curve | $41.49 |
| `llm_robust.py bbfix` (Basel–Berlin rerun) | $14.92 |
| `llm_robust.py temp0` | $2.56 |
| `llm_robust.py reliable` | $5.81 |
| `clarify.py` (pilot $3.66, evaluation $59.88) | $63.54 |
| Total (from unrounded costs) | $161.27 |

Every request is counted in the paper's accounting table. `llm_robust.py run <wording|more|curve|bbfix|temp0|reliable> --cap <USD>`
and `clarify.py run <pilot|eval> --cap <USD>` stop sending once that experiment's recorded spend reaches the cap. The scripts never read an API key; they expect the
environment's network proxy to add the `Authorization` header for `openrouter.ai`. Requests are paced at
18 per minute per model (`RPM` in `llm_wobble.py`; OpenRouter allows 20). Answers are appended to
`raw.jsonl` as they arrive, and requests that already have an answer are skipped, so a stopped run resumes
where it left off.

```
python3 llm_wobble.py run --models anthropic/claude-sonnet-5.5 --n 200 --reps 2
python3 llm_fix.py run --models anthropic/claude-sonnet-5.5
```

Models: `claude-sonnet-5.5`, `claude-haiku-5.5`, `gpt-6.1-sol`, `gpt-6-luna`,
`gemini-3.8-flash`, `grok-4.7`, `mistral-large-4-0` (the exact OpenRouter ids are in `raw.jsonl`).

## Reproducibility notes

- With the data `fetch_data.py` downloads, every command in the list above
  reproduces the committed result files exactly, and `llm_wobble.py` draws the same
  200 households the committed answers belong to.
- `llm_audit_pilot.py` does not. The Federal Reserve's current `SCFP2022.csv` (dated 2 Oct 2026 inside the
  zip) gives 3,486 households with financial assets of at least 5,000 instead of the 3,470 the pilot used,
  so the seeded draw picks different households and no longer matches `llm-audit/batch*.txt` and
  `recommendations.json`. The committed `llm-audit-results.json` is the record of the pilot.
- The Federal Reserve site refuses Python's default user agent, so `fetch_data.py` sets a browser one. The
  other scripts' own `fetch()` functions skip files that are already there.

## Provenance

Some of the scripts began in an earlier exploratory project; their git history was kept.

## Data and terms

- Survey of Consumer Finances: public files from the Federal Reserve Board, in the public domain; cite the Board.
  `fetch_data.py` downloads them (not redistributed here). The Board re-issues files over time (the 2022 extract
  is now in 2025 dollars), so results depend on the download date.
- Basel–Berlin Risk Study (Frey et al. 2017; Pedroni et al. 2017), https://osf.io/rce7g, CC BY 4.0. The prompts
  and answers here contain each person's two financial risk ratings and three investment-question answers derived
  from it (the stored 1–11 rating is converted to the 0–10 scale).
- Model answers (`llm-*/raw.jsonl`) were collected through OpenRouter. They are released for research and auditing
  only: they are not financial advice and are not meant as training data.
