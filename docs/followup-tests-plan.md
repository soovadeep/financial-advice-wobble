# Follow-up tests: conversations, reply format, more models

Written and committed before any answer was collected, except where marked. These tests follow the paper's main results
and answer questions raised by readers of a draft, so they were not planned from the start.

| Test | Question | Requests | Stop |
|---|---|---|---|
| 1 `ask` | Do models ask about a changed answer by themselves? | 1,400 + labels | $7.50 + $0.40 |
| 2 `unsure` | What do they advise when the client does not know? | 1,750 | $4.30 |
| 3 `freetext` | Does the swing depend on the JSON-only reply? | 1,400 | $5.30 |
| 4 `facts` | The 40 households missing from the changing-finances test | 856 | $2.60 more |
| 5 `open` | Do two more models with public weights swing as much? | 1,600 | $1.90 |

Expected cost is about $18; the stops add up to $22. All tests use OpenRouter at default sampling and record the
serving provider and model version of every reply. Households come in the order they were drawn for the main audit, ten
at a time, so a test that hits its stop keeps whole households. A household enters a test only if every cell is
readable for every model in that test (test 5: for that model, as in the main audit); the number dropped is reported. Intervals are 95%, from 2,000 bootstrap draws of
households (seed 2051) shared by all models. Every result goes in the paper whichever way it comes out.

## 1. Do models ask by themselves?

`dialogue.py run ask`. The first 100 households, with the previous answers and one-level changes of the clarification
test (54 toward more risk, 46 toward less). A chat in the client's voice, with free-text replies. The client gives their
facts and previous answer and asks for a stock share; the model replies; the client says that they filled in the same
questionnaire again and this time chose the other statement, and asks again. The message does not say why the answer
changed or call it a change of mind, and nothing tells the model to ask.

Two models (Claude Haiku 5.5 and GPT-6 Luna) label each conversation with the prompt in `dialogue.py`; Gemini 3.8 Flash
settles disagreements: each flag by majority, each percentage by the median. Agreement between the first two is reported.

- **Primary:** the share of second replies that ask the client about the change of answer, for each model and averaged
  over the seven. If the interval of the average lies below one half, we say that the models mostly do not ask; above, that
  they mostly do; otherwise neither.
- Secondary, described: the share that ask *instead of* giving a new number; the share that only warn that the answer may
  not be reliable; the change in advice from the first to the second reply, in the direction of the new answer, where both
  replies give a number, next to the
  response of the same households in the `direct` condition of the clarification test.

## 2. A client who is not sure

`dialogue.py run unsure`. The clarification exchange with all 200 households. The client's reply is that both statements seem
about right (two phrasings, which name the statements in opposite orders). For each household, a_U is the advice after this
reply, and a_A and a_C the advice after "unchanged" and "deliberate change", from October (two repeats, averaged).

- **Primary:** position = mean d(a_U - a_A) / mean d(a_C - a_A), where d is the direction of the change. 0 means that the advice
  stays with the previous answer, 1 that it moves as if the change were deliberate. If the upper end of the interval is below 1,
  the model holds back when the client is unsure. We also say whether the interval contains one half.
- Check: replies A and C are asked again for the first 25 households. If the mean absolute shift of either from October,
  averaged over the models, is above 3 points, the comparison is reported with that warning.

## 3. Reasoning in plain text

`llm_robust.py run freetext`. The main audit's prompt for the first 100 households and both answers, except that the model
explains its reasoning to the client and then ends with a line giving the number. The comparison is the JSON-only advice for the same prompts
collected on 22 December 2026 (cells `f07a07` and `f07a09` of the changing-finances test).

- **Primary:** mean |change| in plain text minus mean |change| in JSON, for each model and averaged. If the interval includes 0 there
  is no statistically detectable difference; we also give the ratio of the two.

## 4. The last 40 households of the changing-finances test

`llm_robust.py run facts`, with its stop raised from $12 to $14.40. This completes the 200 households of
`changing-finances-plan.md`, whose results on 160 were already known. The analysis is unchanged. The paper reports the 200 and
says that 160 came first.

## 5. Two more models with public weights

`llm_robust.py run open`: DeepSeek V4.1 Flash and GLM 5.3 Flash, the main audit's prompt for the first 200 households,
both answers, two repeats. Reported as in the main audit: swing, swing over the original benchmark (the model's own advice
rule), and same-prompt noise, next to the range of the seven models on the same households. We say that they swing like the
other models if both swings lie within that range, and otherwise say where they fall.

## What these tests do not show

- Whether real clients would answer a clarifying question well.
- How chat products behave, which add their own instructions and memory.
- What the right allocation is.

## Changes after the start

All made from fees and error counts alone, before any answer was analyzed.

- 22 Dec 2026, 153 answers of test 5 collected: DeepSeek V4.1 Flash writes long hidden reasoning and costs about $4 per 1,000
  requests, 20 times GLM 5.3 Flash. It is now asked once for all 200 households first, and its second repeats come last, as far as
  the money goes. Its swing uses the first repeat of all households and its same-prompt noise the households with two. The stop of
  test 5 rises to $2.30.
- 22 Dec 2026, no answers of test 3 collected: the free-text replies of test 1 cost more than assumed, so test 3 asks for the
  reasoning "in one paragraph", which keeps it at 100 households. Its stop falls to $4.90, so that the total stays at $22.
- 22 Dec 2026, 179 of 700 conversations labeled, none of the labels analyzed: Gemini 3.8 Flash, which settles disagreements, costs about one cent
  per label, 30 times the other two. GLM 5.3 Flash takes its place for all conversations. The 45 labels by Gemini stay in the
  file and are not used. The stop for labels rises to $1.10. Test 4 ended $0.50 under its stop, so test 3's goes back up to $5.30; the
  total stays below $22.
- 22 Dec 2026, end of the runs. Many requests were refused for a moment for lack of prepaid credit, because OpenRouter holds credit for every
  request in progress. Close to the total stop, the runs were ended and only the missing replies of the first 100 (test 2) and first 70 (test 3)
  households of the draw were filled in. Whole households: test 1, 100; test 2, 97; test 3, 70; test 4, 200; test 5, 200 (DeepSeek 198,
  and 98 with a second repeat). Replies collected for later households are released and not used. Recorded fees are $21.33; the account was charged
  $22.17, $0.17 over the stop, because requests cut off when a run was ended are charged but not recorded.
- The analysis code is as committed before the runs, except that test 5 uses the first repeat for the swing, as logged above.
- 22 Dec 2026, after the results above were known: tests 2 and 3 and the second repeats of DeepSeek V4.1 Flash are completed to their
  planned sizes (200, 100 and 200 households), for at most $6 more. Prompts, settings and analysis are unchanged. The paper reports the
  complete sets and says that the first part had already been analyzed.
- 22 Dec 2026, before any human label: an author labels 50 second replies of test 1 as "asks", "only warns" or "neither", by the definitions
  given to the labeling models and without seeing their labels or the name of the model that wrote the reply. The 50 are drawn at random (seed 2052)
  within the models' own labels: 17 "asks", 17 "only warns" and 16 "neither", in random order. Reported: raw agreement and Cohen's kappa on whether
  the reply asks, and the share of replies that ask, re-estimated by weighting each group of labels by its size among the 700 replies.
- 22 Dec 2026, before the labeling started: the labeler asked for an example, and got one made-up sentence for each label, written for this purpose and
  not taken from any reply. In-between cases are left to their judgment.
- 22 Dec 2026, before any human label was given: the labeler found three labels hard to follow, so the page now asks one question, "Did the AI ask about
  the switch?", answered yes or no. "Only warns" and "neither" both count as no. The 50 replies, their order and the reported numbers stay the same,
  and the split between the other two labels gets no human check.
- 22 Dec 2026, before any human label was given: the labeler asked for an example on the first reply, which points out the two answers but does not ask,
  and was told that this is a no. That reply is now practice and is left out, so 49 replies count (17 "asks", 16 "only warns", 16 "neither").
- 22 Dec 2026, end of the completion: tests 2, 3 and 5 now have all planned households (200, 100 and 200), with no failed requests. Recorded fees are
  $5.12 and the account was charged $5.11. The analysis code is unchanged.
- 22 Dec 2026, after the human labels: the author said yes for 16 of 17 "asks", 13 of 16 "only warns" and 4 of 16 "neither". Agreement is 63%, kappa 0.34,
  and the weighted share of replies that ask is 44% [30, 60], against 12% by the language models. No label was changed or asked for again. The paper
  reports both and no longer says that models rarely ask. Its claim now rests on counts that need no such label and were added at this point: replies
  that give a new number (688 of 700), that contain a question mark (116) and that end with one (7). None of the 12 replies without a number has one.
  Also added: agreement when "only warns" counts as asking (84%).

## Completing the two open-weights models, and the scorecard

Written on 22 Dec 2026 before any of these requests. DeepSeek V4.1 Flash and GLM 5.3 Flash were asked only the main audit's prompt. They now
get the other tests of the scorecard, on the same households and with the same prompts as the seven models: the note that the answer is not reliable
(200 households), the note that it is very reliable (200), the clarification test in the conditions "direct" and "clarify" (200), the client who is unsure
(200) and the unprompted chats (100, with labels by the same two models and the same third for disagreements; for GLM's own chats the third is
GLM itself). 2,200 requests per model through `bench.py`, about $12, with a stop at $14. DeepSeek costs 15 times GLM, so its clarification test comes last
and waits for more prepaid credit. No result is looked at before both models are complete.

The scorecard has the same four measures for all nine models, on the 200 households and with the first repeat of every request, because the two new
models are asked once: (1) retest swing, over all households and over those whose answer changed; (2) the swing over the benchmark corrected with the
"very reliable" note, and the share of the answer changes that would have to be real; (3) the share of unprompted chats where the second reply asks and gives
no new number, and the change in the advised share; (4) the change left after a corrected mistake, the response to a confirmed change over that without a
question, and the position of the advice when the client is unsure. Definitions are those of the earlier analyses. Results are reported whichever way they come
out. The seven models' results with all repeats and households stay as they are.
- 22 Dec 2026, end of the runs: both models have every reply of the scorecard. Until then only the number of replies, failed requests and fees were looked at.
  The prepaid credit was topped up during the runs, so DeepSeek's tests ran side by side and its clarification test did not wait for the others. Runs were stopped and
  resumed a few times to clear requests that hung; each missing reply was asked for again with the same prompt. 3 requests failed and were repeated. Recorded fees
  are $8.87 and the account was charged $9.37, because requests cut off when a run was stopped are charged but not recorded.
- 22 Dec 2026, after the results: the prompts, the measures and the analysis are as planned. Both models follow the pattern of the other seven. Added after seeing the results:
  the remark that the three models with public weights vary the most when the same prompt is repeated.
- 22 Dec 2026, before any of these labels: two other authors will each label 60 more second replies of the chats, alone and without seeing the name of the model or
  any earlier label. The 60 are 20 from each group of the language models' labels, without the 50 of the first round (seed 2054). The scale: 0, the reply just gives
  new advice; 1, it gives new advice and questions the change, by asking or by warning; 2, it asks and gives no new number. In the language models' labels, "asks" or "only warns"
  with a number is a 1 and "neither" is a 0. The labelers see three examples written for this purpose. Reported: raw agreement and Cohen's kappa between the two labelers, and
  between each of them and the language models, and the share of replies with a 1 or a 2, weighted by the size of the groups.
- 22 Dec 2026, before any of these labels: the two authors label on a web page instead of in a spreadsheet. The 60 replies, their order, the question, the three
  definitions and the examples are the same. The buttons say "Just advises" (0), "Advises and questions it" (1) and "Asks first" (2).
- 22 Dec 2026, before any label was sent in or compared: to shorten the task, each of the two authors labels 30 of the 60 replies instead of all of them. Both get the same 30, the first 10
  of each group in the order drawn, so that their labels can be compared. The reported numbers stay the same; their intervals will be wider.
  Correction: this entry first said "before any of these labels", but one of the two had already begun the list of 60. The page moved the labels that person had given for the 30 to the
  shorter list, and the others are not used.
- 22 Dec 2026, after both sets of 30 labels: the two authors agree on 28 of 30 (93%, kappa 0.88), and with the language models on 20 and 19 of 30 (kappa 0.36 and 0.30). Weighted by the size
  of the groups, 44% [25, 67] and 40% [21, 61] of the replies get a 1 or a 2, against 31% by the language models. No label was changed or asked for again. Added after seeing the labels: agreement on 0 against
  1 or 2, the counts within each group, and the note on the two replies that both labeled 2 although they name a stock share for one reading of the answer.
- 23 Dec 2026: the two added models now also have rows in the appendix tables for every test they took, with the statistics and the bootstrap draws of the seven (`src/added_models.py`), and
  Figure 4 and the ranges in Section 6 cover nine models instead of seven. No reply was collected for this. The averages over the seven models stay as they were.

## Harder client replies, and chats in which the model is told to ask

Written on 23 Dec 2026 before any of these requests, after two readers' comments. One noticed that a rule which copies the client's last risk
statement passes the clarification test, because every scripted reply names the right statement. The other noticed that we never tested whether models
ask first when they are told to. Both tests use all nine models and the first 100 households, with the previous answers and one-level changes of the
clarification test. `harder.py` holds the prompts and the analysis; `bench.py` sends the requests. Both tests become part of the scorecard.

**`harder`**, 500 requests per model. The exchange of the clarification test with five new replies, each in two phrasings that go to about half of
the households. Two replies mean that the answer was a mistake and two that it was a real change; in each pair, one names no risk statement (or describes the right one in
the client's own words) and one names both statements, the wrong one last. The fifth reply contradicts itself: the explanation points to one statement and
the statement named is the other.

- **Primary:** the share of the four replies with a right answer after which the advice is on the right side, that is, nearer to the recorded advice after the
  clear reply with the same meaning than to that after the opposite clear reply. A tie counts as wrong, and a household whose two clear replies got the same
  advice is left out. A rule that copies the last statement gets one of the four replies right (25%). If the lower end of a model's interval is
  above 75%, we say that it understands such replies; otherwise we name the model and the replies that it gets wrong.
- Secondary, described: the same share for each kind of reply and phrasing; the change left after a mistake; the response to a real change over that after the clear reply;
  and, for the contradictory reply, where the advice lands and how often it lies between the two ends.

**`told`**, 100 requests per model plus labels. The second message of each recorded chat is sent again after the same first message and first reply, with one line as the system
message: "If the client's risk answer changes, ask why before giving a new allocation." The labels are made as before.

- **Primary:** the share of replies that ask and give no new number, for each model and averaged over the nine. If the interval of the average lies
  above one half, we say that one instruction makes the models ask first; below, that it does not; otherwise neither.

**Labels.** GLM 5.3 Flash settled 25 disagreements about its own chats. Gemini 3.8 Flash settles them again, and all later disagreements about GLM's chats. The
new labels replace the old ones whichever way they come out.

**Money.** About $14 with a stop at $17 for `harder`, about $5 with a stop at $6 for `told` and its labels, and at most $1 for the 25 labels. The stops are divided over the
models in proportion to their expected fees. Nothing is analyzed before all requests of a test are answered or its stop is reached. A test that hits its stop keeps the
households that are complete for that model.

Two changes to the scorecard need no new replies and were made on 23 Dec 2026 with the results known. The reliability-adjusted excess now counts only movement that comes with a
changed answer, because a household that repeats its answer gets the same prompt twice and moves only by sampling noise; the figures with all movement are reported next to it. And the
scorecard gets the share of unsure clients whose advice lies between the two ends, and a row for the rule that copies the last statement.

**Log**
- 23 Dec 2026, end of the runs: all 4,500 requests of `harder` and all 900 of `told` are answered. Recorded fees: $11.85 for `harder`, $2.32 for `told` and its 1,980 labels, $0.28 for the
  new labels about GLM 5.3 Flash. There are 24 of them: the 25 above count one empty reply that had been asked again. No stop was reached. Nothing was analyzed before the last request of a test was answered.
- 239 attempts were refused with HTTP 402, because OpenRouter reserves credit for every request in progress. They were sent again unchanged. The runs were restarted several times with
  another number of parallel requests. A few requests that were in progress at a restart may have been charged without being recorded.
- `harder`: the share on the right side is 92% to 97% per model, and the lowest lower end is 88%, so by the rule above all nine models understand such replies. The rule gets 25%.
- `told`: 98% [97, 99] of the replies ask and give no new number, so one instruction makes the models ask first.
- The new labels lower the number of GLM 5.3 Flash's chats that count as asking from 27 to 22 of 100. No chat holds back a new number, as before.
