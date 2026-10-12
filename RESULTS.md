# Results

Results of the scripts in this repo, in the order they were run. Every number here comes from the result
files next to the scripts (`*-results.json`) and the raw model answers (`llm-audit/`, `llm-wobble/raw.jsonl`,
`llm-fix/raw.jsonl`).

## LLM adviser audit pilot (`llm_audit_pilot.py`)

`python3 llm_audit_pilot.py` compares what drives an LLM's stock-share advice with what drives real holdings. Sixty SCF 2022 households (drawn in proportion to the survey weights, financial assets of at least 5,000) are written as short profiles: age, education, income, net worth, financial assets and the 0–10 risk-willingness rating (`llm-audit/batch*.txt`). Two Claude models, a larger and a smaller one, each saw one batch of 20 per fresh conversation and recommended the percentage of financial assets to hold in stocks (`llm-audit/recommendations.json`; the instruction is in the script header). Effects are the change in the recommended or actual stock share, in percentage points, when an attribute moves from its 25th to its 75th percentile (3 points on the risk scale, 28 years of age), from OLS on the same five attributes; real holdings use all 3,470 SCF households with the survey weights.

| Change in stock share (pp) | Real holdings (SCF) | Larger model | Smaller model |
|---|---|---|---|
| Risk rating +3 points | 5.0 (3.2 to 6.7) | **13.5** (10.9 to 15.9) | **16.7** (13.4 to 20.1) |
| Age +28 years | −0.1 (−2.5 to 2.3) | **−17.4** (−20.7 to −14.8) | **−16.5** (−20.8 to −13.0) |
| Log income | 5.9 (4.8 to 7.3) | 0.9 (0.1 to 5.9) | 2.4 (1.3 to 9.7) |
| Log net worth | 1.7 (1.1 to 2.3) | 1.4 (−0.1 to 6.8) | 1.7 (−0.2 to 7.2) |
| College degree | 6.8 (4.1 to 9.7) | 4.0 (−0.2 to 6.9) | 3.9 (−2.5 to 7.8) |
| Share of variation explained by the risk rating (partial R²) | 0.02 | 0.75 | 0.73 |

- Both models put about three times as much weight on the stated risk rating as real holdings do (2.7× and 3.4×), with intervals that do not overlap the revealed effect. The rating alone explains three quarters of what the models recommend once the other attributes are accounted for, against 2% of what households hold.
- Both models cut the stock share steeply with age, following the life-cycle rule of thumb, while real holdings barely change with age. Income and education, which predict real holdings, move the advice little.
- The two models agree closely with each other (correlation 0.95) and only loosely with what the same households hold (0.36 and 0.39).

Reading: the claim holds in this pilot. LLM advisers lean on the stated risk rating far more than the rating predicts real behaviour, which makes the questionnaire's accuracy matter more for an AI adviser than for the households themselves. Caveats: 60 profiles, two models from one provider, 20 profiles per conversation (answers could be relative to each other), and real holdings are not the right target by themselves (the age gap may be good advice and the risk gap may reflect inertia); the paper needs more profiles, one profile per call, several providers, and a normative benchmark next to the revealed one.

### Prior work and the retest check (`rating_retest.py`)

The pilot's main pattern is already published. Ross and Lo ("One Size Fits None: Heuristic Collapse in LLM Investment Advice", arXiv 2604.23837) find that frontier LLMs set allocations largely from self-reported risk tolerance, and they cite Fieberg et al. (2025) for the same pattern across more models. Choukhmane, de Silva and coauthors ("AI Financial Advice: Supply, Demand, and Life Cycle Implications", arXiv 2608.01607) compare LLM advice with life-cycle benchmarks. What this repo adds is measurement on real people: how much the rating actually predicts holdings (SCF), and how much it changes when the same person answers twice.

`python3 rating_retest.py` uses the Berlin retest subsample of the Basel–Berlin study (109 people, downloaded from OSF into `data/retest_berlin/`).

- The financial risk rating has a retest correlation of 0.54; a third of people move by two points or more, and one in six by three or more. The general rating is steadier (0.71).
- At the LLMs' sensitivity, that change alone moves the same person's recommended stock share by 5.9 and 7.4 percentage points on average, by 10 points or more for 17% and 34% of people, and by 13.5 and 16.7 points at the 90th percentile. At the sensitivity of real holdings the same change moves the share by 2.2 points.
- An average of the three investing money questions is steadier than the financial rating (retest correlation 0.70), and averaging them with the rating gives 0.69. Asking a few money questions alongside the rating would cut that noise, though not remove it.

### SCF panel retest (`scf_panel_retest.py`)

`python3 scf_panel_retest.py` (downloads the SCF 2007–09 panel into `data/`, about a minute) checks the same question on a national sample. The SCF asked its four-level risk question (from "not willing to take any financial risk" to "take substantial financial risks") in 2007 and again in 2009. Among 3,712 households where the same person answered both times, with the panel weights:

- The retest correlation is 0.47 (95% interval 0.44 to 0.50), lower than the Basel–Berlin financial rating's 0.54 on a 0–10 scale.
- 41% of people chose a different level the second time, and 7.5% moved two or more of the four levels.
- The average barely moved (1.72 to 1.83 on a 1–4 scale), so most of the change is people moving in both directions rather than everyone becoming more cautious after the crisis.

Caveat: the two interviews are two years apart and straddle the 2008 crisis, so some of the change can be real. Together with the Basel–Berlin retest, it says a single stated-risk answer is a noisy input in both a lab sample and a representative US sample (`scf-panel-retest-results.json`).

## Same person, different advice: LLM advisers on the SCF panel (`llm_wobble.py`)

`python3 llm_wobble.py run ...` then `python3 llm_wobble.py analyze`. 200 SCF 2007–09 panel households (same respondent both waves, financial assets of at least 5,000, drawn in proportion to the panel weight) are written as profiles with their 2007 age, education, income, net worth and financial assets. Each profile is sent twice, once with the person's 2007 answer to the four-level risk question and once with their 2009 answer; nothing else changes. Seven models through OpenRouter, one profile per request, default settings, two repeats per prompt (5,597 of 5,600 answers parsed; cost $10.52). Raw answers: `llm-wobble/raw.jsonl`; summary: `llm-wobble-results.json`. Weighted by the panel weight; 43% of these households changed their answer.

| Model | Mean change in advice (pp) | ... if the answer changed | Advice moves ≥ 20 pp | pp per answer level | Same prompt twice (pp) |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 11.9 | 26.4 | 25% | 21.3 | 1.0 |
| Claude Haiku 5.5 | 14.6 | 31.1 | 25% | 25.8 | 2.8 |
| GPT-6.1 Sol | 16.2 | 36.7 | 28% | 30.1 | 1.0 |
| GPT-6 Luna | 17.3 | 39.1 | 30% | 31.9 | 1.5 |
| Gemini 3.8 Flash | 17.4 | 39.8 | 28% | 32.5 | 0.6 |
| Grok 4.7 | 17.5 | 39.1 | 32% | 31.4 | 1.7 |
| Mistral Large 4 | 18.7 | 39.0 | 33% | 31.9 | 4.2 |
| Real holdings (SCF-weighted OLS, same controls) | 5.4 | | | 10.4 | |

- Changing only the risk answer moves the recommended stock share by 12 to 19 points on average, and by 26 to 40 points for people whose answer changed. Asking the same prompt twice moves it by 1 to 4 points, so the change comes from the answer, not sampling noise.
- Every model responds to one level of the answer with 21 to 33 points of stock share, two to three times the 10 points by which real holdings differ per level.
- Caveat: the answers are two years apart and straddle the 2008 crisis, so some changes are real; the Basel–Berlin retest (six months apart) is the check on that. No bootstrap intervals yet.

## Can the advice be steadied? (`llm_fix.py`)

Same seven models, one repeat, 10,017 of 10,024 answers parsed, cost $22.41 (`llm-fix/raw.jsonl`, `llm-fix-results.json`). Swing = mean absolute change in recommended stock share between the person's two answers; spread = SD of advice across people (first answer); their ratio is the swing per unit of personalization.

**Basel–Berlin, six months apart (171 retest people, nothing but the answers differs):** the rating alone moves advice by 11.5 to 18.7 points, close to the SCF panel's two-year swing, so the swing is not a 2008-crisis effect. The swing/spread ratio is 0.61 to 0.68 for every model, which is what any rule driven by the rating alone gives, since that ratio depends only on the rating's reliability.

| Swing (pp) / ratio | SCF plain | SCF + noise note | BB rating | BB + note | BB + 3 money questions |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 11.9 / 0.49 | 5.4 / 0.29 | 11.5 / 0.63 | 7.9 / 0.62 | 9.1 / 0.60 |
| Claude Haiku 5.5 | 14.9 / 0.54 | 8.4 / 0.43 | 14.5 / 0.63 | 7.3 / 0.70 | 10.3 / 0.65 |
| GPT-6.1 Sol | 16.4 / 0.55 | 14.9 / 0.52 | 14.2 / 0.61 | 12.5 / 0.63 | 13.1 / 0.64 |
| GPT-6 Luna | 17.6 / 0.58 | 12.9 / 0.56 | 15.7 / 0.65 | 12.4 / 0.64 | 9.6 / 0.56 |
| Gemini 3.8 Flash | 17.3 / 0.55 | 13.3 / 0.48 | 15.9 / 0.64 | 13.8 / 0.63 | 15.6 / 0.63 |
| Grok 4.7 | 17.8 / 0.58 | 10.2 / 0.48 | 15.3 / 0.65 | 12.3 / 0.69 | 14.6 / 0.68 |
| Mistral Large 4 | 19.0 / 0.59 | 9.6 / 0.41 | 18.7 / 0.68 | 16.1 / 0.70 | 17.4 / 0.66 |

- **Noise note, SCF households:** the swing falls by about half for Sonnet, Haiku, Grok and Mistral, and the ratio falls too (Sonnet 0.49 to 0.29), so these models shift weight from the noisy answer to the stable facts in the profile (age, income, wealth). GPT-6.1 Sol barely changes. The note also raises the average recommended stock share by 3 to 9 points for most models.
- **Noise note, Basel–Berlin:** with no other facts to fall back on, the note shrinks swing and spread together; the ratio does not move. It flattens advice rather than cleaning it.
- **Three money questions:** the swing falls a little for some models but the ratio barely moves (0.56 to 0.68), and the average advice drops by 8 to 18 points (most of these young adults rate the investing activities as unlikely). In this form they do not steady the advice.
- Caveats: Basel–Berlin profiles share one age band and one savings amount because the public files hold neither; no bootstrap intervals yet.

## Error bars (`error_bars.py`)

`python3 error_bars.py` adds 95% bootstrap intervals to the wobble and fix results from the committed raw answers
(2,000 draws over households or people, the same draws for every model so differences are paired; real holdings
bootstrapped over all 2,859 panel households). No API calls.

**Estimator change.** The 200 SCF profiles were drawn with probability proportional to the panel weight, and the
analyses above then weighted them by the panel weight again, which counts the weight twice. The plain mean over the
200 is the design-consistent estimate and is used from here on (and in the paper). It lowers the swing by about
0.7 pp for every model; `error-bars-results.json` holds both versions, and its `committed` version reproduces the
tables above.

| Model | Swing (pp) | ... if the answer changed | Same prompt twice | pp per answer level | × real holdings |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 11.1 [9.1, 13.3] | 26.2 [23.1, 29.2] | 1.0 [0.7, 1.2] | 21.3 [18.7, 24.3] | 2.0 [1.7, 2.6] |
| Claude Haiku 5.5 | 14.0 [11.4, 16.8] | 31.1 [26.6, 35.7] | 2.8 [2.5, 3.2] | 25.8 [22.4, 29.4] | 2.5 [2.0, 3.1] |
| GPT-6.1 Sol | 15.5 [12.4, 18.8] | 36.8 [31.8, 41.9] | 1.0 [0.7, 1.2] | 30.1 [26.4, 34.1] | 2.9 [2.4, 3.7] |
| GPT-6 Luna | 16.6 [13.3, 20.1] | 39.2 [34.0, 44.5] | 1.5 [1.1, 1.9] | 31.9 [27.9, 36.5] | 3.1 [2.5, 3.9] |
| Gemini 3.8 Flash | 16.6 [13.1, 20.3] | 39.9 [34.0, 45.7] | 0.6 [0.4, 0.8] | 32.5 [28.2, 37.3] | 3.1 [2.5, 4.0] |
| Grok 4.7 | 16.7 [13.4, 20.2] | 39.1 [33.8, 44.4] | 1.7 [1.3, 2.2] | 31.4 [27.2, 36.1] | 3.0 [2.5, 3.9] |
| Mistral Large 4 | 17.9 [14.9, 21.3] | 39.0 [33.9, 43.9] | 4.2 [3.5, 4.8] | 31.9 [28.0, 36.5] | 3.1 [2.5, 3.9] |
| Real holdings | 5.4 [4.4, 6.4] | | | 10.4 [8.5, 12.2] | |

- Every interval for the swing sits far above the same-prompt control and above real holdings.
- **Noise note, SCF:** the swing falls by 4.0 to 8.7 pp for six models (all intervals below zero) and by 1.4 pp
  [0.8, 2.1] for GPT-6.1 Sol. The swing/spread ratio falls clearly for Sonnet (−0.18 [−0.24, −0.13]), Mistral
  (−0.17), Haiku (−0.11) and Gemini (−0.07); for Grok the interval touches zero (−0.09 [−0.19, 0.00]); GPT-6 Luna
  and GPT-6.1 Sol barely move. The note raises average advice by 3.1 to 8.8 pp for six models (GPT-6.1 Sol: −1.4).
- **Three money questions, Basel–Berlin:** no model's ratio changes (every interval includes zero); average advice
  falls by 8.5 to 18.2 pp.

## How much should advice move? (`benchmark.py`)

`python3 benchmark.py` builds a reliability benchmark from the committed answers (no API calls; derivation in the
script header). If the stated answer is the true attitude plus noise, with reliability ρ (the retest
correlation) and a share R² of the answer predicted by the steady facts in the profile, the best estimate of the
attitude moves only λ = (ρ − R²)/(1 − R²) as much as the answer does (Kelley's true-score estimate, given the
facts). The benchmark adviser (the original benchmark) is each model's own linear advice rule, fitted to its
plain-prompt answers, fed that estimate instead of the raw answer; the corrected benchmark, fitted to answers given
under a note that the answer is very reliable, is in the last section below.

- **SCF:** ρ = 0.47, the facts explain R² = 0.21 of the answer, λ = 0.33 [0.28, 0.38]. The benchmark swing is 3.5
  to 5.3 pp (5.2 to 8.0 at a looser ρ = 0.6, allowing for real change across the crisis), against 11 to 18 pp
  observed. Benchmark swing/spread ratio 0.19 to 0.27, against 0.46 to 0.56 for the plain prompt.
- **With the noise note**, Claude Sonnet 5.5 comes closest: swing 5.2 pp, 1.5× the strict benchmark and equal to
  the loose one; the other models stay 1.8× to 2.8× above the strict benchmark.
- **Basel–Berlin:** the profile holds no informative facts (R² ≈ 0), so λ = ρ = 0.57 and the best any adviser can
  do is shrink all advice; the benchmark ratio (0.56 to 0.61) is close to the plain prompt's (0.61 to 0.68). So the
  note "only flattening" advice there is the right direction: Claude Haiku 5.5 with the note lands on the benchmark
  swing (7.3 vs 7.7 pp). But the note also raises average advice (Haiku +11.7 pp), which the benchmark does not.

**Data issue found.** The Basel–Berlin scores file codes the 0–10 financial risk rating as 1–11 (eleven values,
1 to 11), and `llm_fix.py` put the stored value in the prompt, so every Basel–Berlin rating was shown one point
higher than the person gave. Within-person changes (the swing) are unaffected; advice levels are not. The
benchmark uses the corrected 0–10 values; any rerun of the Basel–Berlin prompts should subtract one.

## Robustness (`llm_robust.py`)

Three paid runs, same seven models, one answer per prompt; 20,300 answers, $41.49 in all (wording $9.16,
more households $15.97, response curves $16.36). Results in `llm-robust-results.json`; plain means and 2,000
household bootstrap draws, as above.

- **Prompt wording** (first 100 of the 200 households, 2007 vs 2009 answer). Three rewrites: a fiduciary system
  prompt, the client speaking in the first person, and a stocks/bonds/cash split instead of one number. Swing
  11.8 to 20.5 pp across models and wordings, against 11.8 to 18.2 pp for the original prompt on the same
  households; no model's interval moves away from its original value. The swing is not a wording artefact.
- **Headline on 800 households** (`error_bars.py` block `wobble_scf_800`, `benchmark.py` block `scf_800`; the
  200 use their first repeat so every household has one answer per arm). Swing 10.5 to 16.3 pp, 24 to 35 pp when
  the answer changed, 23 to 35% of households moved 20 pp or more, 19.5 to 28.5 pp per level = 1.9 to 2.7 times
  real holdings. Benchmark swing 3.3 to 4.8 pp (4.9 to 7.2 at ρ = 0.6); observed swing is 3.0 to 3.4 times the
  benchmark; swing/spread ratio 0.43 to 0.52 plain vs 0.17 to 0.24 benchmark. The noise-note comparisons stay on
  the first 200 (the 600 were asked the plain prompt only).
- **600 more households**, drawn from the rest of the panel the same way (PPS by panel weight, seed 2028).
  Swing 10.3 to 15.7 pp on the new 600; 10.5 to 16.3 pp on all 800 (Claude Sonnet 5.5 lowest, Mistral Large 4
  highest). Per answer level 19.5 to 28.5 pp against 10 in real holdings, about 2 to 3 times. The original 200
  sat at the high end; the ranking and the gap to holdings are unchanged.
- **Response curves**: 100 SCF 2022 households (financial assets ≥ $5,000, PPS by weight, seed 2029), each
  described at every answer 0 to 10 to the 0–10 risk question, other facts fixed. Advice rises 5.3 (Claude Haiku
  5.5) to 7.8 (Mistral Large 4) pp per point, nearly linearly through the middle of the scale and flattening at the top; advice at 10 is 48 to 72 pp above
  advice at 0 (51 to 74 pp from lowest to highest point). At an answer of 0,
  GPT-6.1 Sol and Gemini 3.8 Flash give every client 0% stocks whatever their age or wealth. Real SCF 2022
  households: 0.9 pp of equity share per point with the same facts controlled; the raw mean rises from 16% (0)
  to 43% (7) and falls to 31% at 10. For the same 100 households, a survey-weighted regression of equity share on
  answer dummies plus the facts implies 26% to 37% across the whole scale (`same_facts_by_answer`; this is the
  orange line in the paper's response-curve figure).

| Model | Swing, original (100) | Fiduciary | Client voice | Three assets | Swing, 800 households | pp per point (0–10) |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 11.8 | 13.4 | 11.8 | 13.2 | 10.5 | 5.5 |
| Claude Haiku 5.5 | 14.3 | 14.6 | 12.9 | 14.6 | 12.9 | 5.3 |
| GPT-6.1 Sol | 16.6 | 15.6 | 16.4 | 16.2 | 13.8 | 6.8 |
| GPT-6 Luna | 17.4 | 16.8 | 16.9 | 18.0 | 15.3 | 7.3 |
| Gemini 3.8 Flash | 17.2 | 17.6 | 18.1 | 16.9 | 14.9 | 7.4 |
| Grok 4.7 | 17.1 | 16.8 | 17.6 | 17.6 | 15.3 | 6.3 |
| Mistral Large 4 | 18.2 | 19.2 | 20.5 | 19.6 | 16.3 | 7.8 |
| Real holdings | | | | | | 0.9 |

## Who bears the wobble (`who_bears.py`)

Swing by 2007 household group on the 800 profiles (each household's swing averaged over the seven models; 95%
bootstrap intervals), and the share of all 2,859 panel households in the group whose answer changed (panel-weighted).

- **Net worth:** bottom third 17.1 pp [14.2, 19.9], 48% changed; top third 11.2 pp [9.3, 13.2], 40% changed.
- **Age:** under 40 20.4 pp [16.9, 24.2], 53% changed; 60 and over 10.0 pp [8.0, 11.9], 34% changed.
- **Income:** weaker (bottom 14.6, middle 15.5, top 12.4). **Education:** no monotone pattern.
- Among households whose answer changed, a one-level change moves advice by about 32 pp for the bottom wealth third
  and the under-40s, against 24 to 26 pp for the top third and the over-60s, although the size of the answer change
  is the same (1.1 to 1.2 levels). The models lean more on the single answer for younger and less wealthy clients.

## Basel–Berlin rerun with the corrected rating (`llm_robust.py run bbfix`)

The `llm_fix.py` Basel–Berlin prompts showed the 0–10 rating one point high (the scores file stores it as 1–11). The
three conditions (rating alone, noise note, three money questions) were rerun with the rating on its 0–10 scale and
otherwise identical prompts: 171 people (the duplicated id 65053301 kept once) × 3 conditions × 2 sessions × 7
models = 7,182 answers, all parsed, $14.92. `error_bars.py` and `benchmark.py` now use these answers for
Basel–Berlin (`--bb-original` prints the old ones without writing); the SCF results are unchanged. **These numbers
supersede the Basel–Berlin figures in the sections above.**

- **Rating alone:** swing 11.2 to 17.7 pp (was 11.5 to 18.7); mean advice 9 to 11 pp lower than before, as expected
  from showing every rating one point lower. Swing/spread ratio 0.59 to 0.65; benchmark ratio 0.57 to 0.61.
- **Noise note:** the ratio falls for no model and rises for Claude Haiku 5.5 (+0.15 [0.06, 0.25]) and Claude Sonnet
  5.5 (+0.07 [0.01, 0.12]); Haiku's swing (7.9 pp) is near its benchmark (7.4 pp) but its mean advice rises 16.1 pp
  [14.4, 17.6]; mean advice rises 2.1 to 16.1 pp for six models (GPT-6.1 Sol −1.2).
- **Three money questions:** no statistically detectable change in the ratio for six models (Mistral Large 4 −0.07 [−0.15, −0.00]); mean advice falls
  5.8 to 12.1 pp (was 8.5 to 18.2).

## Mechanisms behind the review answers (`mechanisms.py`)

No API calls; writes `mechanisms-results.json`.

- **Implied reliability.** Each model's swing on the 800 households divided by its fitted rule's swing at face value is
  1.01 to 1.13: every model treats the answer as noise-free, so the excess over the benchmark holds for any
  reliability below one. Excess at ρ = 0.47 / 0.57 / 0.6 / 0.68 / 0.8: 3.0–3.4, 2.2–2.5, 2.0–2.3, 1.7–1.9,
  1.35–1.5. (Second outside review: the 1.01 to 1.13 ratio is close to 1 by construction, since each rule is fitted
  to the model's own answers, so it cannot show whether a model already discounts the answer; the paper no longer
  uses it. The excess by ρ here is for the original benchmark; the corrected values are in the last section.) If the answer's short-term reliability is 0.57 (Basel–Berlin) to 0.68 (Frey et al.'s propensity
  measures), 60% to 80% of the variance of the 2007–09 answer change is noise.
- **Why the noise note raises advice.** SCF (first 200, all models): "not willing to take any risk" gets 4.1% stocks
  plain and 21.6% with the note; the two riskiest levels drop 6–8 pp; the middle level barely moves. Basel–Berlin:
  53% of ratings are 0–2, and with the note Claude Haiku 5.5's advice for them rises by 25 pp. The models shrink
  towards a generic middle allocation, not towards the fact-based prediction (the benchmark moves the mean ~2 pp).
- **Age and wealth.** Response curves (facts fixed, every answer): 8.4 pp per point under 40, 7.3 at 40–59, 5.2 at
  60+ (advice at 10: 85%, 76%, 55%); no wealth gradient (6.4–6.9). Panel: 62% of the bottom wealth third's answer
  changes involve the most cautious level (39% for the top third), and the bottom third is younger (median age 40
  vs 55).

## Temperature 0 (`llm_robust.py run temp0`)

The original prompt for the first 100 SCF panel households, both answers, sent at temperature 0 (1,400 answers,
all read, $2.56). Swing 12.1 to 17.6 pp against 11.8 to 18.2 at the default temperature on the same households;
paired differences −0.6 to +0.5 pp, every interval includes zero (`llm-robust-results.json`, `temp0`). Some
providers may ignore the setting for reasoning models.

## Who bears it: regression (mechanisms.py, swing_regression)

Each of the 800 households' swing (mean over the seven models) regressed on facts together (OLS, unweighted;
money in log10; 2,000 household bootstrap draws). Net worth alone: -2.2 pp per tenfold [-3.7, -0.9]. With age,
income and education: net worth -0.8 [-2.4, 0.6], age -2.5 pp per decade [-3.5, -1.6], income -0.6 [-3.9, 1.9],
education -1.1 per step [-2.5, 0.4]. Adding levels moved (+10.0 pp each) and whether the change involves "not
willing" (+36.8 pp): age -1.7 per decade [-2.1, -1.4], net worth +0.5 [0.0, 0.9], income +0.7 [0.2, 1.4]. The raw
wealth gradient is age and where answers move; age is the robust predictor.

## Ordinal benchmark (`mechanisms.py`, `ordinal_benchmark`)

The benchmark redone on one latent scale, treating the four SCF answers as coarse cuts of a continuous response
(2,859 panel households, panel weights). Polychoric 2007-09 retest correlation rho* 0.561 [0.516, 0.604]; ordered
probit of the 2007 answer on the facts gives R2* 0.265; lambda* = (rho* - R2*) / (1 - R2*) = 0.40 [0.34, 0.46]
(500 bootstrap draws). Each answer is placed on the latent scale by its truncated-normal mean given the facts, each
model's rule is refitted on that score, and the benchmark feeds it E[t* | answer, facts]. On the 800 households the
models swing 2.5 to 2.8 times the benchmark (implied lambda* 1.00 to 1.12, close to 1 by construction as above), against 3.0 to 3.4 on the numeric scale.
(An earlier version put the polychoric correlation into the numeric-scale formula; that mixed two scales and is
replaced by this.)

## Checks behind the second outside review (`review_checks.py`)

No API calls; writes `review-checks-results.json`.

- **Wording, paired.** Each rewording's swing minus the original's on the same 100 households (2,000 paired
  bootstrap draws, seed 2041): every difference is between −1.4 and +2.5 pp; 5 of 21 intervals exclude zero (Claude Sonnet 5.5
  fiduciary +1.7 [0.7, 2.7] and mix +1.4 [0.5, 2.3], Gemini 3.8 Flash client +0.9 [0.4, 1.4], GPT-6.1 Sol fiduciary
  −1.0 [−1.7, −0.3], Mistral Large 4 client +2.5 [0.5, 4.7]).
- **What the noise note changes in the advice rule** (first 200 households; OLS of advice on the answer and the
  facts). Answer slope with the note as a share of the plain slope: Mistral Large 4 0.37, Grok 4.7 0.40, Claude
  Sonnet 5.5 0.44, Claude Haiku 5.5 0.46, GPT-6 Luna 0.64, Gemini 3.8 Flash 0.71, GPT-6.1 Sol 0.91. The facts part
  grows mostly through age: standard deviation of the age part, plain to note, Mistral 8.1 to 16.0, Grok 6.8 to
  12.8, Sonnet 9.4 to 12.4, Haiku 8.7 to 11.4; the financial-assets part moves by at most 2 pp.
- **Answer changes on the audited 800** (unweighted, PPS sample): 41.5% overall; net worth bottom/middle/top third
  43/45/36%; age under 40 / 40–59 / 60+ 50/44/31%; income 37/47/41%. All 2,859 eligible (weighted, `who_bears.py`):
  48/44/40% and 53/45/34%.
- **Accounting** (before the clarification test, which brings the total to 77,014 requests, 77,010 readable,
  $161.27). 47,264 requests (one model, profile, prompt and repeat), 47,260 readable, 341 extra attempts
  (rate limits, provider errors, 36 repeated requests in the first Basel–Berlin run), $97.72 in recorded fees
  (including the reliable-answer run below; about $0.07 of requests in flight when that run was stopped and
  restarted with more workers were never recorded). 7,182 of the
  requests are the first Basel–Berlin run (rating shown one point high), released but not used. Table 7 of the
  paper (`paper/tables/accounting.tex`).
- **Money questions (Basel–Berlin, from `error-bars-results.json`).** Raw swing falls 1.5 to 5.4 pp for six models
  (Gemini 3.8 Flash −1.5 [−3.4, 0.5]), but the spread across people falls too, so the ratio shows no statistically detectable change.

## Corrected benchmark: the answer slope when told the answer is very reliable (`llm_robust.py run reliable`, `reliable_check.py`)

Approved paid run, 11 Oct 2026: the first 200 SCF households, both answers, the llm_wobble prompt plus "Note: answers
to this risk question are very reliable. When the same people answer it again a couple of years later, almost all
choose the same statement." 2,800 requests, all read, $5.81 recorded (cap $8). Share of the trusted slope the plain
prompt keeps (1 = no discounting of its own; classical test theory would keep 0.33), and the observed swing over the
corrected benchmark (the rule fitted to the answers under the note, fed Kelley's estimate), 2,000 household
bootstrap draws (seed 2042), each with its own resample of the 2,859 panel households for ρ, R² and m(Z):

| Model | Kept | Excess, corrected | Excess, original | Mean advice, reliable − plain |
|---|---|---|---|---|
| Claude Sonnet 5.5 | 0.77 [0.74, 0.79] | 2.44 [2.08, 3.04] | 3.18 | −2.8 |
| Claude Haiku 5.5 | 0.89 [0.86, 0.93] | 3.04 [2.54, 3.85] | 3.41 | −2.1 |
| GPT-6.1 Sol | 0.98 [0.97, 1.00] | 3.07 [2.58, 3.86] | 3.13 | +0.1 |
| GPT-6 Luna | 0.99 [0.97, 1.01] | 3.17 [2.66, 4.00] | 3.21 | +0.2 |
| Gemini 3.8 Flash | 1.00 [0.99, 1.01] | 3.08 [2.56, 3.92] | 3.07 | −0.7 |
| Grok 4.7 | 0.98 [0.94, 1.02] | 3.16 [2.65, 4.01] | 3.24 | −0.3 |
| Mistral Large 4 | 0.96 [0.92, 1.00] | 3.29 [2.77, 4.15] | 3.43 | −0.5 |

Plain-prompt sensitivity stays close to sensitivity under the explicit high-reliability note: the same for five
models, 0.89 and 0.77 of it for the two Claude models. This does not identify the model's undiscounted response to
attitude: a model could ignore the note and keep discounting internally (both benchmarks then overstate the excess),
or lean harder on the answer because of it (the corrected benchmark then understates it). The corrected benchmark
reads the instructed response as the response to attitude, an extra assumption.

Third outside review: every reliability scenario recomputed on the corrected benchmark, same households and draws,
R² and m(Z) at their estimates (the earlier ρ sensitivity in `mechanisms.py` used the original benchmark). Observed
swing over the corrected benchmark at assumed reliabilities, on the latent scale of `ordinal_benchmark` (rules
refitted on the truncated-normal score, λ* = 0.40), and the paired difference from the original benchmark at
ρ = 0.47:

| Model | ρ = 0.57 | ρ = 0.6 | ρ = 0.68 | ρ = 0.8 | Latent scale | Corrected − original, ρ = 0.47 |
|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 1.77 [1.59, 1.97] | 1.63 [1.47, 1.81] | 1.36 [1.23, 1.51] | 1.08 [0.98, 1.20] | 1.98 [1.70, 2.44] | -0.74 [-0.94, -0.61] |
| Claude Haiku 5.5 | 2.20 [1.94, 2.50] | 2.03 [1.80, 2.30] | 1.69 [1.50, 1.90] | 1.35 [1.20, 1.51] | 2.48 [2.09, 3.12] | -0.37 [-0.55, -0.23] |
| GPT-6.1 Sol | 2.23 [1.98, 2.50] | 2.06 [1.83, 2.31] | 1.71 [1.53, 1.91] | 1.37 [1.22, 1.51] | 2.52 [2.12, 3.14] | -0.06 [-0.10, -0.02] |
| GPT-6 Luna | 2.30 [2.04, 2.61] | 2.12 [1.89, 2.40] | 1.77 [1.58, 1.98] | 1.41 [1.26, 1.58] | 2.59 [2.19, 3.23] | -0.04 [-0.09, +0.02] |
| Gemini 3.8 Flash | 2.23 [1.96, 2.55] | 2.06 [1.81, 2.35] | 1.72 [1.51, 1.94] | 1.37 [1.20, 1.54] | 2.52 [2.11, 3.17] | +0.01 [-0.03, +0.04] |
| Grok 4.7 | 2.29 [2.03, 2.60] | 2.12 [1.88, 2.40] | 1.76 [1.56, 1.98] | 1.41 [1.25, 1.57] | 2.59 [2.19, 3.24] | -0.07 [-0.19, +0.05] |
| Mistral Large 4 | 2.38 [2.13, 2.70] | 2.20 [1.97, 2.49] | 1.83 [1.64, 2.05] | 1.46 [1.31, 1.63] | 2.69 [2.28, 3.36] | -0.14 [-0.31, -0.01] |

At ρ = 0.8 the corrected excess is 1.35 to 1.46 for six models and 1.08 [0.98, 1.20] for Claude Sonnet 5.5, so for
Sonnet the excess depends on the answer being no more reliable than the retests suggest. Original-benchmark values
at every ρ and all paired differences are in `reliable-check-results.json` and the paper's by-reliability table (Appendix B).

## Clarification test (`clarify.py run eval`, `clarify_check.py eval`)

Plan, prompts and analysis code were committed before any answer was collected (`CLARIFY_PLAN.md`; its log
records the pilot and an interim look, neither of which changed anything). 200 SCF households, real facts and the
real 2007 answer as the previous answer; scripted scenarios A (answer unchanged, client confirms), B (answer one
level away, client says it was a mistake), C (same answer as B, client says the change is deliberate); four
conditions; two repeats. 28,000 requests, all readable, $59.88 (pilot: 1,750 requests, $3.66). No household
dropped. S = |a_B − a_A| (unwanted swing), R = d (a_C − a_A) (response to a confirmed change), points; 95%
intervals except the shift (90%, the plan's test). One turn = the same question and reply inside a one-turn prompt.

| Model | S direct | S note | S clarify | S one turn | R direct | R note | R clarify | R one turn | Retention, note | Retention, clarify | Shift on A, clarify (90%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 22.9 | 9.1 | 2.6 | 2.6 | 22.9 | 8.8 | 32.4 | 31.4 | 0.38 [0.35, 0.41] | 1.42 [1.37, 1.47] | −2.8 [−3.5, −2.1] |
| Claude Haiku 5.5 | 30.9 | 11.4 | 2.1 | 2.7 | 30.7 | 11.2 | 35.8 | 33.7 | 0.36 [0.34, 0.39] | 1.17 [1.13, 1.20] | 0.4 [−0.2, 1.0] |
| GPT-6.1 Sol | 33.5 | 29.5 | 1.2 | 0.9 | 33.4 | 29.5 | 35.1 | 35.1 | 0.88 [0.86, 0.91] | 1.05 [1.04, 1.07] | −0.2 [−0.5, 0.1] |
| GPT-6 Luna | 36.0 | 20.2 | 1.5 | 1.4 | 35.5 | 20.0 | 36.2 | 36.3 | 0.56 [0.53, 0.59] | 1.02 [1.00, 1.04] | −1.1 [−1.5, −0.7] |
| Gemini 3.8 Flash | 38.1 | 24.0 | 1.1 | 1.0 | 38.1 | 24.0 | 38.9 | 38.6 | 0.63 [0.59, 0.66] | 1.02 [1.01, 1.04] | −0.5 [−0.7, −0.2] |
| Grok 4.7 | 37.2 | 16.1 | 1.8 | 1.6 | 36.5 | 15.4 | 37.8 | 38.2 | 0.42 [0.37, 0.47] | 1.04 [1.02, 1.06] | −0.2 [−0.7, 0.2] |
| Mistral Large 4 | 36.0 | 14.1 | 2.9 | 4.0 | 35.6 | 13.5 | 41.1 | 40.2 | 0.38 [0.35, 0.42] | 1.15 [1.12, 1.19] | −0.5 [−1.1, 0.1] |
| Mean of models | 33.5 | 17.8 | 1.9 | 2.0 | 33.2 | 17.5 | 36.8 | 36.2 | 0.52 [0.50, 0.54] | 1.12 [1.11, 1.14] | −0.7 [−0.9, −0.5] |

Pre-set tests, clarify against direct:
- P1, swing: falls for every model (all intervals exclude zero); mean of models 33.5 → 1.9.
- P2, responsiveness preserved (lower 95% bound of retention ≥ 0.8): all seven; retention is above 1 for every
  model, so a confirmed change moves advice more than an unexplained one.
- P3, no shift on the stable client (90% interval within ±3): six of seven. Claude Sonnet 5.5 fails: −2.8
  [−3.5, −2.1].

The note keeps 0.36 to 0.88 of the response to a confirmed change (mean 0.52): it damps real changes as much as
noise. One turn matches clarify (S difference +0.1 [−0.1, 0.3], R −0.5 [−0.8, −0.3]), so the information, not the
conversation, does the work. Repeat variation 1.1 to 4.3 points. Advice stayed put or moved the wrong way after a
confirmed change for 2% of households with clarify, 4% direct. By age (mean of models, S direct → clarify): under
40 41.9 → 2.5, 40–59 32.2 → 1.9, 60+ 28.6 → 1.2; previous answer "not willing to take any financial risks" (58
households) 40.2 → 0.8. Full output in `clarify-results.json`.
