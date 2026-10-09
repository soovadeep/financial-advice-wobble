# Basel–Berlin replay

Question: on real people with real stakes, does the self-reported risk rating still improve prediction once a question rule has asked a few good questions?

Run it with `python3 basel_berlin_replay.py` (needs numpy, takes about a minute and a half). On the first run it downloads three files from the Basel–Berlin Risk Study on OSF ([osf.io/rce7g](https://osf.io/rce7g), CC-BY 4.0) into `data/`, which is not committed. Cite Frey et al. (2017, Science Advances) and Pedroni et al. (2017, Nature Human Behaviour) when using the data.

## Setup

- 1,505 people with all 66 price-list choices and both SOEP self-ratings (general, and financial matters, 0–10). The 66 choices are the Holt–Laury list plus six lists that vary the gains, losses or probabilities of one lottery against a fixed reference lottery, all incentivized.
- Choice model: CARA expected utility on outcomes scaled by each list's largest absolute outcome, a logistic choice rule with one temperature for the Holt–Laury list and one for the other six, and a lapse rate. Temperatures and lapse are chosen by training marginal likelihood.
- Priors on the risk parameter: a population prior estimated by EM on a grid, and one prior per self-rating level, shrunk toward the population prior.
- For each test person a mutual-information rule picks k of their 66 choices one at a time, and the other 66 − k are predicted. 5-fold cross-fitting by person, 95% bootstrap intervals over people.
- Arms: each prior picks its own questions (`own`, primary); both priors see the questions the no-report arm picked (`shared`); both see the same random questions (`random`).
- The reading rule was fixed in the script header before the first run: the claim holds if the upper 95% bound of the self-report's gain at k = 5 is below 0.01 nats per held-out choice.

## Results

Mean log loss per held-out choice (lower is better), `own` arm:

| k questions | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Without self-report | 0.466 | 0.435 | 0.420 | 0.413 | 0.408 | 0.406 |
| With general self-rating | 0.465 | 0.435 | 0.417 | 0.410 | 0.407 | 0.404 |
| With financial self-rating | 0.465 | 0.434 | 0.418 | 0.412 | 0.407 | 0.405 |

- **Verdict: HOLDS** for both self-ratings. The general rating's gain at k = 5 is 0.0025 nats (95% interval 0.0007 to 0.0046), and the financial rating's is 0.0012 (−0.0010 to 0.0033), both under the 0.01 bar.
- Five questions cut log loss by 0.060 nats (13%). The general self-rating, with no questions asked, cuts it by 0.0014 nats (0.3%), so on these choices one question is worth more than the questionnaire.
- When both priors see the same questions (`shared`, `random`), the self-report's gain is indistinguishable from zero from k = 1 on. The small gain in the `own` arm comes from the self-report steering which questions get asked, not from its prediction.
- Full tables and intervals are in `basel-berlin-results.json`.

## Reading

The claim passes, but for a reason that limits what it shows. The self-ratings barely predict lottery choices even before any question is asked (Spearman correlation with each person's share of risky choices: 0.13 general, 0.11 financial), which matches Frey et al.'s finding that self-reports and lottery measures share little. So this replay cannot separate "good questions make the questionnaire redundant" from "the questionnaire never predicted lottery choices".

The stronger test uses an outcome the self-report is known to predict: the study's real-world risk behaviours, or holdings in the Survey of Consumer Finances. If five lottery answers predict real-world financial risk-taking as well as the self-rating does, the headline holds. If the self-rating wins there, the honest framing becomes "questions and questionnaires measure different things".

Caveats: held-out choices sit in the same seven price lists as the asked ones, which makes prediction easier than predicting a new kind of decision; one utility family; the question rule can only choose among questions people actually answered.

## Outcome test: lottery answers or self-rating for real financial decisions?

`python3 outcome_test.py` (about a minute) asks which input predicts what people do with money. Each predictor set feeds a logistic regression, cross-validated over the same 5 folds; the lottery features are the posterior mean and SD of the risk parameter, with priors fitted on training folds only.

| Outcome | n (yes) | Self-ratings | 5 lottery answers | All 66 lotteries | Self + 5 lotteries |
|---|---|---|---|---|---|
| Picks the 45% rather than 25% equity retirement fund (hypothetical) | 1,505 (325) | **0.700** | 0.534 | 0.565 | 0.700 |
| Puts 40,000+ of a 100,000 win into a double-or-lose-half investment (hypothetical) | 1,505 (352) | **0.643** | 0.568 | 0.559 | 0.653 |
| Invested in a speculative stock in the past year (real) | 1,320 (43) | **0.888** | 0.399 | 0.424 | 0.885 |

Out-of-sample AUC. The self-ratings beat the lottery answers on every outcome, with 95% intervals well clear of zero (`outcome-results.json`). Adding lottery answers to the self-ratings changes AUC by at most 0.010, an interval that includes zero.

So on real data the simulation headline does not hold for lottery questions: for financial decisions the questionnaire carries the information, and lottery choices, even all 66 of them, add nothing to it. The simulation's designed questions were portfolio comparisons rather than abstract lotteries, so this result does not test them directly; it shows that what the questions are about matters more than how they are chosen.

## Scenario test: questions about money instead of lotteries

`python3 scenario_test.py` repeats the comparison with five hypothetical finance questions in place of the lotteries: the retirement fund choice, the 100,000 investment offer, and how likely the person is to put part of their income into a growth fund, a conservative stock or government bonds. The speculative-stock likelihood item is left out of the main set for the stock outcome because it nearly restates it.

| Outcome (AUC) | Self-ratings | 5 lottery answers | 5 finance questions | Self + finance questions |
|---|---|---|---|---|
| Bought a speculative stock in the past year (real, 43 of 1,320) | 0.888 | 0.399 | 0.816 | 0.892 |
| Picks the 45% equity fund (other four finance questions plus the speculative-stock item) | 0.700 | 0.534 | 0.664 | **0.721** |

- Finance questions carry most of the information that lottery questions miss: on real stock buying they reach 0.816 against 0.399 for lotteries.
- The self-ratings are still the best single input (finance questions trail them by 0.072 on stock buying, interval −0.143 to −0.011).
- Together they do best. For the fund choice the gain over the self-ratings alone is 0.022 (0.006 to 0.037); for stock buying log loss falls from 0.103 to 0.096, though the AUC gain's interval includes zero.

Reading: what an adviser asks matters more than how it picks questions. Questions about money decisions add to the questionnaire; lottery questions do not. Caveats: the sample is adults recruited in Basel and Berlin, only 43 people bought a speculative stock, the finance questions here are a fixed set rather than adaptively chosen, and three of them are themselves likelihood ratings.

## SCF test: does stated risk willingness track what households hold?

`python3 scf_test.py` (a few seconds after the download) uses the Federal Reserve's 2022 Survey of Consumer Finances, which it downloads into `data/` (public domain, not committed). It keeps implicate 1, 4,595 households, and uses the SCF weights in every fit and metric. The self-report is the 0–10 willingness to take financial risks (X7557) plus the older four-level question (X3014); demographics are age, age squared, log income, log net worth and education. 5-fold cross-fitting, 95% bootstrap intervals over households.

| Outcome | Demographics | Self-report | Demographics + self-report | 0–10 rating alone | Gain from self-report |
|---|---|---|---|---|---|
| Owns stocks directly (21% of households), AUC | 0.753 | 0.724 | **0.781** | 0.683 | 0.028 (0.014 to 0.042) |
| Owns any equity, incl. retirement accounts (58%), AUC | 0.850 | 0.735 | **0.865** | 0.660 | 0.014 (0.008 to 0.021) |
| Equity share of financial assets (n = 4,543), R² | 0.211 | 0.108 | **0.235** | 0.060 | 0.023 (0.011 to 0.035) |

- Stated risk willingness tracks real holdings in a representative US sample: the 0–10 rating alone predicts direct stock ownership with AUC 0.68.
- It adds to demographics on every outcome, with intervals clear of zero, so an adviser that already knows age, income, wealth and education still learns from the questionnaire.
- Demographics alone predict more than the self-report does, mostly because wealth drives whether a household owns stocks at all.

Reading: this backs "keep the questionnaire" on real money. Caveats: holdings reflect wealth, access and inertia as well as preference, the SCF has no lottery or scenario questions to compare against, and only implicate 1 is used (results across all five implicates should be similar but are not pooled).

## Adaptive money questions pilot (conference-paper extension)

`python3 adaptive_money_pilot.py` (under a minute) tests the adaptive version of the scenario test on a nine-question money bank: the fund choice, the 100,000 investment offer, likelihood of putting income into a growth fund, a conservative stock or government bonds, and likelihood of betting a day's income on horses, poker or sports or a week's income at a casino (the outcome's own item is left out of each bank). Answers feed a one-factor graded response model; question rules are the information rule, an outcome-focused rule, one fixed order (items by prior-averaged information) and random order, each with and without the self-report prior. The reading rule was fixed before the first run: it passes if the information rule with the self-report prior, after three questions, comes within 0.01 AUC of logistic regression on all nine items plus the self-ratings, and the fixed order does not.

| AUC | Stock buying (real, 43 of 1,320) | Fund choice (1,505) |
|---|---|---|
| All nine items + self-ratings, logistic (benchmark) | 0.892 | 0.712 |
| Self-ratings alone, logistic | 0.888 | 0.700 |
| First three fixed-order items + self-ratings, logistic | **0.898** | **0.709** |
| Information rule, 3 questions, self-report prior (model) | 0.820 | 0.581 |
| Fixed order, 3 questions, self-report prior (model) | 0.820 | 0.579 |
| Self-report prior, no questions (model) | 0.875 | 0.665 |

- **Verdict: FAIL** on both outcomes, for two separate reasons.
- Adaptivity buys nothing here: the information rule asks the same three questions as the fixed order (conservative stock, government bonds, growth fund), so the difference at three questions is 0.000 (stock) and 0.002 (−0.004 to 0.009, fund). With nine questions, three of which carry most of the information, there is nothing to adapt.
- Three questions are enough: those three plus the self-ratings in a plain logistic regression match all nine plus the self-ratings (stock +0.006, −0.003 to 0.018; fund −0.002, −0.016 to 0.011).
- The one-factor answer model loses information. Passing the answers through a single risk attitude scores 0.07 to 0.13 AUC below the logistic benchmark, and the answers even dilute the self-report prior (0.875 with no questions, about 0.82 after them, for stock buying). The bank is not one-dimensional: the investing items (where bonds load with stocks, so they measure willingness to invest rather than risk) separate from the gambling items.

Reading: an adviser does well with the questionnaire plus three fixed money questions about investing. Adaptive selection needs a bank where different people need different questions, and an answer model with at least two dimensions in which the self-report enters as its own input rather than only as a prior. Basel–Berlin cannot test that; the paper needs data with many more money questions per person.

## LLM adviser audit pilot (conference-paper direction)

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

Reading: the F1 claim holds in this pilot. LLM advisers lean on the stated risk rating far more than the rating predicts real behaviour, which makes the questionnaire's accuracy matter more for an AI adviser than for the households themselves. Caveats: 60 profiles, two models from one provider, 20 profiles per conversation (answers could be relative to each other), and real holdings are not the right target by themselves (the age gap may be good advice and the risk gap may reflect inertia); the paper needs more profiles, one profile per call, several providers, and a normative benchmark next to the revealed one.

### Prior work and the retest check

The pilot's main pattern is already published. Ross and Lo ("One Size Fits None: Heuristic Collapse in LLM Investment Advice", arXiv 2604.23837) find that frontier LLMs set allocations largely from self-reported risk tolerance, and they cite Fieberg et al. (2025) for the same pattern across more models. Choukhmane, de Silva and coauthors ("AI Financial Advice: Supply, Demand, and Life Cycle Implications", arXiv 2608.01607) compare LLM advice with life-cycle benchmarks. What this folder adds is measurement on real people: how much the rating actually predicts holdings (SCF), and how much it changes when the same person answers twice.

`python3 rating_retest.py` uses the Berlin retest subsample of the Basel–Berlin study (109 people, downloaded from OSF into `data/retest_berlin/`).

- The financial risk rating has a retest correlation of 0.54; a third of people move by two points or more, and one in six by three or more. The general rating is steadier (0.71).
- At the LLMs' sensitivity, that change alone moves the same person's recommended stock share by 5.9 and 7.4 percentage points on average, by 10 points or more for 17% and 34% of people, and by 13.5 and 16.7 points at the 90th percentile. At the sensitivity of real holdings the same change moves the share by 2.2 points.
- An average of the three investing money questions is steadier than the financial rating (retest correlation 0.70), and averaging them with the rating gives 0.69. Asking a few money questions alongside the rating would cut that noise, though not remove it.

### SCF panel retest

`python3 scf_panel_retest.py` (downloads the SCF 2007–09 panel into `data/`, about a minute) checks the same question on a national sample. The SCF asked its four-level risk question (from "not willing to take any financial risk" to "take substantial financial risks") in 2007 and again in 2009. Among 3,712 households where the same person answered both times, with the panel weights:

- The retest correlation is 0.47 (95% interval 0.44 to 0.50), lower than the Basel–Berlin financial rating's 0.54 on a 0–10 scale.
- 41% of people chose a different level the second time, and 7.5% moved two or more of the four levels.
- The average barely moved (1.72 to 1.83 on a 1–4 scale), so most of the change is people moving in both directions rather than everyone becoming more cautious after the crisis.

Caveat: the two interviews are two years apart and straddle the 2008 crisis, so some of the change can be real. Together with the Basel–Berlin retest, it says a single stated-risk answer is a noisy input in both a lab sample and a representative US sample (`scf-panel-retest-results.json`).

## Same person, different advice: LLM advisers on the SCF panel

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
