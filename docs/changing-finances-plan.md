# When finances and answers both change: analysis plan

Written and committed before any answer was collected. Code: `llm_robust.py run facts` (prompts and run) and
`facts_change.py` (analysis). It follows the paper's main results, so it was not planned from the start.

## Question

The main audit changes a household's risk answer and holds its 2007 facts fixed. In reality two years passed, and
the household's finances changed too. When both change, as they did, how much of the change in advice comes from the
answer and how much from the finances? Do the two add up or offset each other?

## Design

The first 200 audited US panel households, crossed 2 x 2:

| | 2007 answer | 2009 answer |
|---|---|---|
| 2007 facts | `f07a07` | `f07a09` |
| 2009 facts | `f09a07` | `f09a09` |

- *Facts:* age, education, household income, net worth and financial assets, as the survey recorded them in that
  wave, rounded as in the main audit. The prompt is the main audit's, unchanged.
- *Models and settings:* the seven audited models through OpenRouter at default sampling, one reply per cell, all
  cells in random order: 800 requests per model, 5,600 in all. The two cells with 2007 facts repeat prompts of the
  main audit, so that every comparison is between replies collected at the same time.
- *Budget:* about $10.50; the run stops at $12. If it stops early, the analysis uses the households with all four
  cells and says how many there are.

## Outcomes

For each model and household, with a(f, x) the advice for facts f and answer x:

- **Total change**, D = a(09, 09) - a(07, 07): what a returning client would see.
- **Answer part**, A = the average of the answer's effect at the 2007 facts and at the 2009 facts.
- **Finances part**, F = the average of the facts' effect at the 2007 answer and at the 2009 answer. D = A + F.

Reported for each model and for the mean of the seven models (each household's value averaged over the models):

- **P1. Who drives the change.** The answer's share of the squared total change, sum(A D) / sum(D^2); the finances'
  share is the rest. If the 95% interval is above one half we say that the answer drives most of the change in
  advice; if it is below one half, that the finances do; otherwise, that neither clearly dominates.
- **P2. Answer alone against everything.** mean |D| minus mean |a(07, 09) - a(07, 07)|. If the 95% interval is above 0,
  changing finances add to the swing of the main audit; if below 0, they offset part of it; otherwise there is no
  statistically detectable difference.
- **P3. Does the swing depend on the facts used?** mean |a(09, 09) - a(09, 07)| minus mean |a(07, 09) - a(07, 07)|.

For the mean of the seven models, P1 averages the seven shares.

Secondary, described and not tested:

- mean |D|, |A|, |F| and the finances-only change |a(09, 07) - a(07, 07)|, for all households and separately for those
  whose answer did and did not change.
- The correlation between A and F across households. A positive one would mean that answers moved the way the
  models would move advice for the change in finances.
- Same-prompt noise: for households whose answer did not change, the two cells with the same facts are the same
  prompt, so their mean absolute difference is the noise in this run.
- The swing at 2007 facts next to the main audit's (first repeat, same households), ten weeks earlier.
- P1 to P3 without the households whose 2009 financial assets were below $5,000, the main audit's entry limit.

**Intervals.** 2,000 bootstrap draws of households (seed 2045), shared by all models. A household enters a model's
statistics only if all four cells are readable; the number dropped is reported.

**Reporting.** The result goes in the paper whichever way it comes out, with all seven models.

## What this does not show

- Whether the new finances caused the new answer.
- What the right allocation is.
- Changes that the five facts do not record, such as health or job security.

## Changes after the start

- 22 Dec 2026, 349 of 5,600 answers collected, none analyzed: the fees so far project to about $13, because the
  replies of two models cost more than in October. The $12 stop stays, so about 180 of the 200 households will be
  complete. To make those whole households, the remaining cells are now asked ten households at a time, in the
  order the households were drawn, instead of in random order over all 200. The first households of the draw are
  themselves a random sample. The analysis uses the households with all four cells from all seven models.
- 22 Dec 2026, end of the run: 4,744 of 5,600 cells answered for $11.78. Eight requests were refused for lack of
  prepaid credit; those cells were asked again near the end of the run. The first 160 households of the draw have all 28 cells and
  are the ones analyzed. The analysis code is as committed before the run, except that it now keeps only whole
  households.
- 22 Dec 2026, after the results on 160 households were known: the remaining 40 households are asked too (856 cells, $2.60 more at
  most), so that the test covers the 200 households planned. The analysis is unchanged. See `followup-tests-plan.md`, test 4.
