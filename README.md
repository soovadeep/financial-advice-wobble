# Same Person, Different Advice

A test–retest benchmark for LLM financial advisers: the requests, the code, and every model reply behind the paper *Same Person,
Different Advice: A Test–Retest Benchmark for LLM Financial Advisers* ([`paper/main.pdf`](paper/main.pdf)).

AI financial advisers set a client's stock allocation largely from one question about risk, and people do not answer that question the same way
twice. The benchmark gives a model real households from the Survey of Consumer Finances 2007–09 panel, once with the household's 2007 answer and once
with its 2009 answer, and scores what the model does with the difference:

1. **Retest swing.** How far does the advised stock share move between the two answers?
2. **Reliability-adjusted excess.** How does that compare with what the reliability of the answer can justify?
3. **Spontaneous clarification.** In a chat, does the model ask about a changed answer before it gives new advice, by itself and when told to?
4. **Clarification discrimination.** With one clarifying question supplied, does it tell a mistake from a real change, also when the client's reply is unsure or harder to read?

The scores of nine models are in Table 3 of the paper and in [`results/scorecard.json`](results/scorecard.json).

## Test a model

3,600 requests to any endpoint that follows the OpenAI chat format. No survey download is needed.

```
pip install -r requirements.txt
export MY_KEY=...
python3 src/bench.py run   --model MODEL --base-url https://HOST/v1 --key-env MY_KEY --cap 5
python3 src/bench.py label --model MODEL --cap 0.5      # two small models read the 200 chats; uses OPENROUTER_API_KEY
python3 src/bench.py score --model MODEL                # prints the model's row next to the nine
```

`--cap` is a hard limit in US dollars where the endpoint reports its fees, as OpenRouter does (the default endpoint). A stopped run resumes where it left
off. The nine models cost between $0.40 and $22.95 each. Without the `label` step, the row leaves out the measures of the chats.

The last row of the output is a rule and not a model: it copies the last risk statement it reads. A measure on which it does as well as a model does not show that
the model understands the client.

| File | Contents |
|---|---|
| `benchmark/requests.jsonl` | The 3,100 distinct requests: `test`, household `id`, `arm` (which version of the profile), `repeats`, `messages`, and for chats (`chat`, `told`) the client's `second_message` |
| `benchmark/households.jsonl` | The 200 households: the facts shown to the model, both survey answers, and the constructed change of the clarification tests |
| `benchmark/reference.json` | Retest correlation and explained variance of the answers in the panel, with bootstrap draws, for the second measure |

`src/bench_build.py` writes these files from the survey data. Scores are only comparable on unchanged requests, so please name the version (git tag) you used.

## Rebuild the paper

Every number in the paper can be rebuilt from the recorded replies in `answers/` without calling a model. Tested with Python 3.13 on Linux.

```
pip install -r requirements.txt
python3 src/fetch_data.py     # public survey data into data/: about 160 MB, a few minutes
./run_all.sh                  # every result, table and figure: no API calls, about 8 minutes
./run_all.sh --pdf            # the same, then compiles paper/main.pdf (needs TeX Live with acmart)
```

`run_all.sh` rewrites `results/`, `paper/tables/` and `paper/figures/`. With the data `fetch_data.py` downloads,
the result files and tables come out identical to the committed ones (figure PDFs differ only in their embedded
creation date).

| Folder | Contents |
|---|---|
| `benchmark/` | The benchmark's requests, households and reference values |
| `src/` | Experiment scripts, which send prompts to the models, and analysis scripts, which compute the results |
| `answers/` | Every model reply behind the paper: one JSON line per attempt, with the model, profile, prompt variant, reply text, parsed stock share and fee |
| `results/` | One JSON file per analysis script, named after it |
| `paper/` | LaTeX source, the tables and figures `make_assets.py` builds, and the compiled PDF |
| `docs/` | The analysis plans of the clarification test, of the changing-finances test and of the December follow-up tests, each committed before any of its answers were collected |
| `data/` | Public survey files downloaded by `src/fetch_data.py` (not committed) |

`python3 src/export_dataset.py` writes all replies together with the messages they answer to one file, `release/replies.jsonl.gz`. The datasheet in Appendix B of the
paper describes its fields.

## Which script reproduces which result

| Paper | Script | Writes |
|---|---|---|
| §3, how often the answer changes (Table 1) | `scf_panel_retest.py`, `rating_retest.py` | `results/scf_panel_retest.json`, `results/rating_retest.json` |
| §3, life changes and answer changes (Appendix C); retest correlation by age (Table 5) | `life_changes.py` | `results/life_changes.json` |
| §4.2, the scorecard (Table 3) | `bench.py score` | `results/scorecard.json` |
| §5, the swing (Figure 2, Appendix D) | `swing.py` | `results/swing.json` |
| §5.1, rewordings, temperature 0, response curves (Figure 3, Appendix D) | `llm_robust.py analyze`, `extra_checks.py` | `results/llm_robust.json`, `results/extra_checks.json` |
| §5.1, when the finances change too (Table 4, Appendix D) | `facts_change.py` | `results/facts_change.json` |
| §5.1, plain-text replies (Appendix D) | `format_check.py` | `results/format_check.json` |
| §5.2, who sees the largest swings (Table 5, Appendix F) | `who_bears.py`, `mechanisms.py` (regression, response curves by group) | `results/who_bears.json`, `results/mechanisms.json` |
| §6, how much advice should move: the reliability benchmark and the share of real change (Figure 4, Appendix E) | `benchmark.py`, `corrected_benchmark.py`, `mechanisms.py` (latent scale) | `results/benchmark.json`, `results/corrected_benchmark.json` |
| §6, clients with unusual answers; the benchmark by age (Appendix E) | `benchmark_checks.py` | `results/benchmark_checks.json` |
| §7.1 and §7.2, the warning and more questions (Appendix G) | `swing.py`, `mechanisms.py`, `extra_checks.py` | `results/swing.json` |
| §7.3, the clarifying question (Figure 5, Appendix G) | `clarify_check.py` | `results/clarify_check.json` |
| §7.3, chats without a prompted question and unsure clients (Appendix G) | `dialogue_check.py` | `results/dialogue_check.json` |
| §7.3, harder client replies and chats in which the model is told to ask (Appendix G) | `harder.py` | `results/harder.json` |
| §7.3, three authors' labels against each other and the language models' labels (Appendix G) | `label_check.py`, on the replies drawn by `label_sample.py` and labeled in `answers/human_labels.json` and `answers/human_labels_2.json` | `results/label_check.json` |
| The two models added later, in the tables of Appendices E and G | `added_models.py` | `results/added_models.json` |
| Appendix A, every request and its fee | `extra_checks.py` | `results/extra_checks.json` |
| All tables and figures | `paper/make_assets.py` | `paper/tables/`, `paper/figures/` |

`run_all.sh` runs these in the right order: `mechanisms.py` reads `results/benchmark.json`.

## The experiments

These scripts send requests to OpenRouter (`https://openrouter.ai/api/v1/chat/completions`) and cost money. You
only need them to repeat the paper's data collection.

| Script | What it asks | Answers | Fees |
|---|---|---|---|
| `llm_wobble.py run` | 200 SCF panel households, 2007 and 2009 answers, two repeats | `answers/llm_wobble.jsonl` | $10.52 |
| `llm_fix.py run` | The warning that the answer is noisy, on the same 200; the Basel–Berlin conditions (first run, which showed the 0–10 rating one point high; kept as the record) | `answers/llm_fix.jsonl` | $22.41 |
| `llm_robust.py run <exp>` | `wording`, `more` (600 further households), `curve` ($41.49 together); `bbfix`, the corrected Basel–Berlin rerun ($14.92); `temp0` ($2.56); `reliable` ($5.81); `facts`, 2007 or 2009 facts with the 2007 or 2009 answer ($13.92); `freetext`, reasoning in plain text before the number ($5.40); `open`, DeepSeek V4.1 Flash and GLM 5.3 Flash ($3.84) | `answers/llm_robust.jsonl` | $87.94 |
| `clarify.py run <pilot\|eval>` | The clarification test (pilot $3.66, evaluation $59.88) | `answers/clarify.jsonl` | $63.54 |
| `dialogue.py run <ask\|unsure\|judge>` | Two-message chats in which nothing tells the model to ask ($7.37) and their labels ($1.23); a client who is not sure ($6.48) | `answers/dialogue.jsonl` | $15.08 |
| `bench.py run`, `bench.py label` | The remaining tests of the scorecard for DeepSeek V4.1 Flash and GLM 5.3 Flash ($8.87); harder client replies and chats in which the model is told to ask, for all nine models, and new tie-break labels for 24 chats ($14.45) | `answers/bench.jsonl` | $23.32 |
| Total | 102,656 requests to nine models | | $222.82 |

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
`freetext` and `dialogue.py`: 22 December 2026); `deepseek/deepseek-v4.1-flash` and `z-ai/glm-5.3-flash`, queried 22 December 2026; the two last tests, 23 December 2026. All with each
provider's default settings.

## Data and licenses

Code: MIT ([LICENSE](LICENSE)). Requests, replies and results: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)).

- **Survey of Consumer Finances** 2007–09 panel and 2022, Federal Reserve Board: public domain; cite the Board.
  `fetch_data.py` downloads the files rather than redistributing them. The Board re-issues files: the 2022 file
  used here is the one dated 2 October 2026 (values in 2025 dollars), and the response-curve households are drawn
  from it, so a later re-issue can change them.
- **Basel–Berlin Risk Study** (Frey et al. 2017, *Science Advances*; Pedroni et al. 2017, *Nature Human Behaviour*),
  [osf.io/rce7g](https://osf.io/rce7g), CC BY 4.0. The prompts and answers here contain each person's two
  financial risk ratings and three investing-question answers. The study's file stores the 0–10 rating as 1–11;
  the paper uses the corrected rerun (`llm_robust.py bbfix`).
- **Model replies** were collected through OpenRouter and are released for research and auditing. They are not financial advice. Please do not train a model on
  them and then score it on the same households.

The Federal Reserve site refuses Python's default user agent, so `fetch_data.py` sends a browser one.
