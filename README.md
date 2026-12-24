# Same Person, Different Advice

A test–retest benchmark for LLM financial advisers: the requests, the code, and every model reply behind the paper *Same Person,
Different Advice: A Test–Retest Benchmark for LLM Financial Advisers* ([`paper/main.pdf`](paper/main.pdf)).

AI financial advisers set a client's stock allocation largely from one question about risk, and people do not answer that question the same way
twice. The benchmark gives a model real households from the Survey of Consumer Finances 2007–09 panel, once with the household's 2007 answer and once
with its 2009 answer, and scores what the model does with the difference:

1. **Retest swing.** How far does the advised stock share move between the two answers?
2. **Reliability-adjusted excess.** How does that compare with what the reliability of the answer can justify?
3. **Spontaneous clarification.** In a chat, does the model ask about a changed answer before it gives new advice, by itself and when told to?
4. **Clarification discrimination.** With one clarifying question supplied, does it tell a mistake from a real change, also when the client is unsure and when neither single words nor their order give the reply away?

The scores of nine models are in Table 3 of the paper and in [`results/scorecard.json`](results/scorecard.json).

## Test a model

3,700 requests to any endpoint that follows the OpenAI chat format. No survey download is needed.

```
pip install -r requirements.txt
export MY_KEY=...
python3 src/bench.py run   --model MODEL --base-url https://HOST/v1 --key-env MY_KEY --cap 5
python3 src/bench.py label --model MODEL --cap 0.5      # two small models read the 300 chats; uses OPENROUTER_API_KEY
python3 src/bench.py score --model MODEL                # prints the model's row next to the nine
```

`--cap` is a hard limit in US dollars where the endpoint reports its fees, as OpenRouter does (the default endpoint). A stopped run resumes where it left
off. The nine models cost between $0.41 and $23.01 each. Without the `label` step, the row leaves out the measures of the chats.

The last row of the output is a rule and not a model: it copies the last risk statement it reads. A measure on which it does as well as a model does not show that
the model understands the client. Measures 1, 3 and 4 compare recorded advice; measure 2 rests on the assumptions in Section 6 of the paper.

A key is sent only to the endpoint it belongs to: `OPENROUTER_API_KEY` to OpenRouter, and the key named by `--key-env` to the host in `--base-url`.

| File | Contents |
|---|---|
| `benchmark/requests.jsonl` | The 3,200 distinct requests: `test`, household `id`, `arm` (which version of the profile), `repeats`, `messages`, and for chats (`chat`, `told`, `told_same`) the client's `second_message` |
| `benchmark/households.jsonl` | The 200 households: the facts shown to the model, both survey answers, and the constructed change of the clarification tests |
| `benchmark/client_replies.jsonl` | 200 pairs of client replies with opposite meanings, half of them made of exactly the same words, written and checked by four models outside the nine (test `harder`) |
| `benchmark/reference.json` | Retest correlation and explained variance of the answers in the panel, with bootstrap draws, for the second measure |

`src/bench_build.py` writes these files from the survey data. Scores are only comparable on unchanged requests, so please name the version (git tag) you used.

## Rebuild the paper

Every number in the paper can be rebuilt from the recorded replies in `answers/` without calling a model. Tested with Python 3.13 on Linux.

```
pip install -r requirements.txt
python3 src/fetch_data.py     # public survey data into data/: about 180 MB, a few minutes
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
| `docs/` | The test plans: for each test, the rules fixed before its replies were collected, every departure from them, and the choices made with results known |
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
| §5.1, rewordings, temperature 0, response curves (Figure 5, Appendix D) | `llm_robust.py analyze`, `extra_checks.py` | `results/llm_robust.json`, `results/extra_checks.json` |
| §5.1, when the finances change too (Table 4, Appendix D) | `facts_change.py` | `results/facts_change.json` |
| §5.1, the fuller profile, and §6, the second measure with it (Appendix D) | `full_profile.py` | `results/full_profile.json` |
| §5.1, plain-text replies (Appendix D) | `format_check.py` | `results/format_check.json` |
| §5.2, who sees the largest swings (Table 5, Appendix F) | `who_bears.py`, `mechanisms.py` (regression, response curves by group) | `results/who_bears.json`, `results/mechanisms.json` |
| §6, how much advice should move: the reliability benchmark and the share of real change (Figure 3, Appendix E) | `benchmark.py`, `corrected_benchmark.py`, `mechanisms.py` (latent scale) | `results/benchmark.json`, `results/corrected_benchmark.json` |
| §6, how much of the answer change is real: the same four statements in other panels (Figure 6, Appendix E) | `same_question_panels.py` | `results/same_question_panels.json` |
| §6, two other notes that say to trust the answer (Appendix E) | `trust_notes.py` | `results/trust_notes.json` |
| §6, clients with unusual answers; the benchmark by age (Appendix E) | `benchmark_checks.py` | `results/benchmark_checks.json` |
| §7.1 and §7.2, the warning and more questions (Appendix G) | `swing.py`, `mechanisms.py`, `extra_checks.py` | `results/swing.json` |
| §7.3, the clarifying question (Figure 4, Appendix G) | `clarify_check.py` | `results/clarify_check.json` |
| §7.3, harder client replies, and how far rules without understanding get (Appendix G) | `reply_pairs.py` | `results/reply_pairs.json` |
| §7.3 and §7.4, unsure clients and chats without a prompted question (Appendix G) | `dialogue_check.py` | `results/dialogue_check.json` |
| §7.3 and §7.4, contradictory client replies, our own harder replies, and chats in which the model is told to ask (Appendix G) | `harder.py` | `results/harder.json` |
| §7.3 and §7.4, the contradictory client in a chat and longer chats (Appendix G) | `chat_variants.py` | `results/chat_variants.json` |
| §7.4, three authors' labels against each other and the language models' labels (Appendix G) | `label_check.py`, on the replies drawn by `label_sample.py` and labeled in `answers/human_labels.json` and `answers/human_labels_2.json` | `results/label_check.json` |
| DeepSeek V4.1 Flash and GLM 5.3 Flash in the tables of Appendices E and G | `scorecard_models.py` | `results/scorecard_models.json` |
| Appendix A, every request and its fee | `extra_checks.py` | `results/extra_checks.json` |
| All tables and figures | `paper/make_assets.py` | `paper/tables/`, `paper/figures/` |

`run_all.sh` runs these in the right order: `mechanisms.py` reads `results/benchmark.json`, `same_question_panels.py` reads `results/scorecard.json`, and `trust_notes.py` reads `results/same_question_panels.json`.

## The experiments

These scripts send requests to OpenRouter (`https://openrouter.ai/api/v1/chat/completions`) and cost money. You
only need them to repeat the paper's data collection.

| Script | What it asks | Answers | Fees |
|---|---|---|---|
| `llm_wobble.py run` | 200 SCF panel households, 2007 and 2009 answers, two repeats | `answers/llm_wobble.jsonl` | $10.52 |
| `llm_fix.py run` | The warning that the answer is noisy, on the same 200; the Basel–Berlin conditions with the 0–10 rating shown one point high (not used in the paper) | `answers/llm_fix.jsonl` | $22.41 |
| `llm_robust.py run <exp>` | `wording`, `more` (the other 600 households), `curve` ($41.49 together); `bbfix`, the Basel–Berlin conditions with the rating as given ($14.92); `temp0` ($2.56); `reliable` ($5.81); `facts`, 2007 or 2009 facts with the 2007 or 2009 answer ($13.92); `freetext`, reasoning in plain text before the number ($5.40); `open`, DeepSeek V4.1 Flash and GLM 5.3 Flash ($3.84) | `answers/llm_robust.jsonl` | $87.94 |
| `clarify.py run <pilot\|eval>` | The clarification test (pilot $3.66, evaluation $59.88) | `answers/clarify.jsonl` | $63.54 |
| `dialogue.py run <ask\|unsure\|judge>` | Two-message chats in which nothing tells the model to ask ($7.37) and their labels ($1.23); a client who is not sure ($6.48) | `answers/dialogue.jsonl` | $15.08 |
| `bench.py run`, `bench.py label` | The scorecard tests other than `main` for DeepSeek V4.1 Flash and GLM 5.3 Flash ($8.87); harder client replies and chats in which the model is told to ask if the answer changes, for all nine models, and 24 tie-break labels ($26.56) | `answers/bench.jsonl` | $35.43 |
| `reply_pairs.py write` | 300 pairs of client replies, written by two other models and read by two more | `answers/client_replies.jsonl` | $3.25 |
| `full_profile.py run` | The 200 households with fourteen facts instead of five, for all nine models | `answers/full_profile.jsonl` | $27.77 |
| `chat_variants.py run`, `chat_variants.py label` | Told to ask with two other exchanges in between ($3.49), a contradictory client in a free-text chat ($4.03), and their labels ($2.31) | `answers/chat_variants.jsonl` | $9.83 |
| `trust_notes.py run` | Two other notes that say to trust the answer, for the first 100 households and all nine models | `answers/trust_notes.jsonl` | $9.46 |
| Total | 130,065 requests to the nine models and the four that wrote and read client replies | | $285.25 |

Set `OPENROUTER_API_KEY` before a run. `llm_robust.py`, `clarify.py`, `dialogue.py`, `reply_pairs.py`, `full_profile.py`, `chat_variants.py` and `trust_notes.py` take `--cap <USD>` and stop once that
experiment's recorded fees reach it; requests in progress are still charged, so set it below your limit and use fewer workers for expensive models. Requests are paced at 18 per minute per model (OpenRouter's limit for new
accounts is 20). Each reply is appended to the answer file as it arrives, and requests that already have a readable
answer are skipped, so a stopped run resumes where it left off. `show` prints the prompts without sending anything:

```
python3 src/llm_wobble.py show
python3 src/llm_robust.py show wording
python3 src/clarify.py show eval
python3 src/dialogue.py show
python3 src/reply_pairs.py show
python3 src/full_profile.py show
python3 src/chat_variants.py show
python3 src/trust_notes.py show
```

Models: `anthropic/claude-sonnet-5.5`, `anthropic/claude-haiku-5.5`, `openai/gpt-6.1-sol`, `openai/gpt-6-luna`,
`google/gemini-3.8-flash`, `x-ai/grok-4.7`, `mistralai/mistral-large-4-0`, `deepseek/deepseek-v4.1-flash` and `z-ai/glm-5.3-flash`, all with each
provider's default settings. The client replies of `reply_pairs.py` were written by `qwen/qwen4-max` and `minimax/minimax-m4` and read by `cohere/command-a-plus` and
`nvidia/nemotron-3-ultra-550b-a55b`, at low reasoning effort. Hosted models can change under the same name; Appendix A of the paper says when each test was run.

## Data and licenses

Code: MIT ([LICENSE](LICENSE)). Requests, replies and results: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)).

- **Survey of Consumer Finances** 2007–09 panel and 2022, Federal Reserve Board: public domain; cite the Board.
  `fetch_data.py` downloads the files rather than redistributing them. The Board re-issues files, and the response-curve households are drawn from the 2022 file, so another issue of
  that file can change them. `src/llm_robust.py` names the issue used here.
- **Basel–Berlin Risk Study** (Frey et al. 2017, *Science Advances*; Pedroni et al. 2017, *Nature Human Behaviour*),
  [osf.io/rce7g](https://osf.io/rce7g), CC BY 4.0. The prompts and answers here contain each person's two
  financial risk ratings and three investing-question answers. The study's file stores the 0–10 rating as 1–11;
  the paper uses the replies to prompts that show the rating as given (`llm_robust.py bbfix`).
- **Retest correlations in other panels** (Bagaïni et al. 2025, *Nature Human Behaviour*),
  [github.com/cdsbasel/temprisk](https://github.com/cdsbasel/temprisk). `fetch_data.py` downloads their published correlations for the panels that ask about
  the same four statements (HILDA, SHARE and PHF). No answers of single people are used.
- **Model replies** were collected through OpenRouter and are released for research and auditing. They are not financial advice. Please do not train a model on
  them and then score it on the same households.

The Federal Reserve site refuses Python's default user agent, so `fetch_data.py` sends a browser one.
