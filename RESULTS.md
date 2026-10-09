# Results

Results of the scripts in this repo, in the order they were run. Every number here comes from the result
files next to the scripts (`*-results.json`) and the raw model answers (`llm-audit/`, `llm-wobble/raw.jsonl`,
`llm-fix/raw.jsonl`). The sections were first written in the course repo's `project/fintech/real-data/README.md`
and are copied here with only the headings and two course-specific phrases changed.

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
