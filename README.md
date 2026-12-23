# Same Person, Different Advice

Code and every model reply behind the paper *Same Person, Different Advice: Auditing LLM Financial Advice with
Repeated Risk-Tolerance Responses* ([`paper/main.pdf`](paper/main.pdf)).

AI financial advisers set a client's stock allocation largely from one stated-risk question, and people do not
answer that question the same way twice. We gave seven LLMs 800 real household profiles from the Survey of
Consumer Finances 2007–09 panel, changing only the household's risk answer from its 2007 to its 2009 value. The
recommended stock share moved by 10 to 16 percentage points on average, and by 24 to 35 points when the answer
changed. Repeating the same prompt moved it by only 0.6 to 4.2 points. Updating the household's finances by the
same two years, with the answer fixed, moved it by about 4 points. Changes in the households' recorded
circumstances explain about 2% of the changes in their answers. The repo also tests three ways to steady the advice: a note that the answer is noisy, three extra money questions, and one clarifying question.

Every number in the paper can be rebuilt from the recorded replies in `answers/` without calling a model.

## Quick start

Tested with Python 3.13 on Linux.

```
pip install -r requirements.txt
python3 src/fetch_data.py     # public survey data into data/: about 160 MB, a few minutes
./run_all.sh                  # every result, table and figure: no API calls, about 8 minutes
./run_all.sh --pdf            # the same, then compiles paper/main.pdf (needs TeX Live with newtx)
```

`run_all.sh` rewrites `results/`, `paper/tables/` and `paper/figures/`. With the data `fetch_data.py` downloads,
the result files and tables come out identical to the committed ones (figure PDFs differ only in their embedded
creation date).

## What is where

| Folder | Contents |
|---|---|
| `src/` | Experiment scripts, which send prompts to the models, and analysis scripts, which compute the results |
| `answers/` | Every model reply behind the paper: one JSON line per attempt, with the model, profile, prompt variant, reply text, parsed stock share and fee |
| `results/` | One JSON file per analysis script, named after it |
| `paper/` | LaTeX source, the tables and figures `make_assets.py` builds, and the compiled PDF |
| `docs/` | The analysis plans of the clarification test (its "Section 7" is now §6) of the changing-finances test, and of the December follow-up tests, each committed before any of its answers were collected |
| `data/` | Public survey files downloaded by `src/fetch_data.py` (not committed) |

## Which script reproduces which result

Section numbers refer to the paper.

| Paper | Script | Writes |
|---|---|---|
| §3, how often the answer changes (Table 1) | `scf_panel_retest.py`, `rating_retest.py` | `results/scf_panel_retest.json`, `results/rating_retest.json` |
| §3, life changes and answer changes (Appendix B); retest correlation by age (Table 3) | `life_changes.py` | `results/life_changes.json` |
| §5, the swing (Figure 2, Appendix C) | `swing.py` | `results/swing.json` |
| §5.1, rewordings, temperature 0, response curves (Figure 3, Appendix C) | `llm_robust.py analyze`, `extra_checks.py` | `results/llm_robust.json`, `results/extra_checks.json` |
| §5.1, when the finances change too (Table 2, Appendix C) | `facts_change.py` | `results/facts_change.json` |
| §5.1, plain-text replies and two more models (Appendix C) | `format_check.py` | `results/format_check.json` |
| §5.2, who sees the largest swings (Table 3, Appendix E) | `who_bears.py`, `mechanisms.py` (regression, response curves by group) | `results/who_bears.json`, `results/mechanisms.json` |
| §6, how much advice should move: the reliability benchmark and the share of real change (Figure 4, Appendix D) | `benchmark.py`, `corrected_benchmark.py`, `mechanisms.py` (latent scale) | `results/benchmark.json`, `results/corrected_benchmark.json` |
| §6, clients with unusual answers; the benchmark by age (Appendix D) | `benchmark_checks.py` | `results/benchmark_checks.json` |
| §7.1 and §7.2, the warning and more questions (Appendix F) | `swing.py`, `mechanisms.py`, `extra_checks.py` | `results/swing.json` |
| §7.3, the clarifying question (Figure 5, Appendix F) | `clarify_check.py` | `results/clarify_check.json` |
| §7.3, chats without a prompted question and unsure clients (Appendix F) | `dialogue_check.py` | `results/dialogue_check.json` |
| §7.3, an author's labels against the language models' labels (Appendix F) | `label_check.py`, on the replies drawn by `label_sample.py` | `results/label_check.json` |
| Appendix A, every request and its fee | `extra_checks.py` | `results/extra_checks.json` |
| All tables and figures | `paper/make_assets.py` | `paper/tables/`, `paper/figures/` |

`run_all.sh` runs these in the right order: `mechanisms.py` reads `results/benchmark.json`.

## The experiments

These scripts send requests to OpenRouter (`https://openrouter.ai/api/v1/chat/completions`) and cost money. You
only need them to collect new answers; everything above runs from the recorded ones.

| Script | What it asks | Answers | Fees |
|---|---|---|---|
| `llm_wobble.py run` | 200 SCF panel households, 2007 and 2009 answers, two repeats | `answers/llm_wobble.jsonl` | $10.52 |
| `llm_fix.py run` | The warning that the answer is noisy, on the same 200; the Basel–Berlin conditions (first run, which showed the 0–10 rating one point high; kept as the record) | `answers/llm_fix.jsonl` | $22.41 |
| `llm_robust.py run <exp>` | `wording`, `more` (600 further households), `curve` ($41.49 together); `bbfix`, the corrected Basel–Berlin rerun ($14.92); `temp0` ($2.56); `reliable` ($5.81); `facts`, 2007 or 2009 facts with the 2007 or 2009 answer ($13.92); `freetext`, reasoning in plain text before the number ($5.40); `open`, DeepSeek V4.1 Flash and GLM 5.3 Flash ($3.84) | `answers/llm_robust.jsonl` | $87.94 |
| `clarify.py run <pilot\|eval>` | The clarification test (pilot $3.66, evaluation $59.88) | `answers/clarify.jsonl` | $63.54 |
| `dialogue.py run <ask\|unsure\|judge>` | Two-message chats in which nothing tells the model to ask ($7.37) and their labels ($1.23); a client who is not sure ($6.48) | `answers/dialogue.jsonl` | $15.08 |
| Total | 90,405 requests to nine models | | $199.50 |

Set `OPENROUTER_API_KEY` before a run. `llm_robust.py`, `clarify.py` and `dialogue.py` take `--cap <USD>` and stop once that
experiment's recorded fees reach it. Requests are paced at 18 per minute per model (OpenRouter's limit for new
accounts is 20). Each reply is appended to the answer file as it arrives, and requests that already have a readable
answer are skipped, so a stopped run resumes where it left off. `show` prints the prompts without sending anything:

```
python3 src/llm_wobble.py show
python3 src/llm_robust.py show wording
python3 src/clarify.py show eval
python3 src/dialogue.py show
```

Models: `anthropic/claude-sonnet-5.5`, `anthropic/claude-haiku-5.5`, `openai/gpt-6.1-sol`, `openai/gpt-6-luna`,
`google/gemini-3.8-flash`, `x-ai/grok-4.7`, `mistralai/mistral-large-4-0`, queried 9–11 October 2026 (`facts`,
`freetext`, `open` and `dialogue.py`: 22 December 2026) with each provider's default settings.

### Auditing another model

The main audit for one more model is 800 requests:

```
python3 src/llm_wobble.py run --models <openrouter-model-id> --n 200 --reps 2
python3 src/swing.py
```

`results/swing.json` then reports the new model next to the seven. For the seven models in the paper, the fees for
this run ranged from $0.06 to $4.06 per model. The paper's tables and figures list only the seven models named in
`paper/make_assets.py`.

## Data and terms

- **Survey of Consumer Finances** 2007–09 panel and 2022, Federal Reserve Board: public domain; cite the Board.
  `fetch_data.py` downloads the files rather than redistributing them. The Board re-issues files: the 2022 file
  used here is the one dated 2 October 2026 (values in 2025 dollars), and the response-curve households are drawn
  from it, so a later re-issue can change them.
- **Basel–Berlin Risk Study** (Frey et al. 2017, *Science Advances*; Pedroni et al. 2017, *Nature Human Behaviour*),
  [osf.io/rce7g](https://osf.io/rce7g), CC BY 4.0. The prompts and answers here contain each person's two
  financial risk ratings and three investing-question answers. The study's file stores the 0–10 rating as 1–11;
  the paper uses the corrected rerun (`llm_robust.py bbfix`).
- **Model replies** (`answers/`) were collected through OpenRouter and are released for research and auditing.
  They are not financial advice and are not meant as training data.

The Federal Reserve site refuses Python's default user agent, so `fetch_data.py` sends a browser one.
