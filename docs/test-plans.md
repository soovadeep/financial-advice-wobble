# Test plans

This file covers every test with a written plan. For each one it gives the question, the rules that were fixed before the replies were collected, and every
departure from them. "Decided with results known", near the end, lists the choices that were not planned.

The clarification test was planned on its own. All other tests below were designed with the results of the main test known, several of them to
answer questions from readers. Every result is in the paper, whichever way it came out.

| Test | Question | Models | Size per model | Script |
|---|---|---|---|---|
| Clarification | Does one question steady advice and still let real changes through? | 7 | 200 households, two repeats | `clarify.py`, `clarify_check.py` |
| Changing finances | When finances and answer both change, what moves the advice? | 7 | 200 households | `llm_robust.py run facts`, `facts_change.py` |
| Chats | Does the model ask about a changed answer by itself? | 7 | 100 households | `dialogue.py run ask`, `dialogue_check.py` |
| Unsure client | What does it advise when the client does not know? | 7 | 200 households | `dialogue.py run unsure`, `dialogue_check.py` |
| Plain text | Does the swing depend on the JSON-only reply? | 7 | 100 households | `llm_robust.py run freetext`, `format_check.py` |
| Two open-weights models | Do DeepSeek V4.1 Flash and GLM 5.3 Flash behave like the seven? | 2 | 200 households (chats: 100) | `llm_robust.py run open`, `bench.py` |
| Harder replies | Does the model understand a client whose reply cannot be copied? | 9 | 100 households | `harder.py`, `bench.py` |
| Reply pairs | Does it understand a client whose reply no simple rule can sort? | 9 | 100 households, 400 replies | `reply_pairs.py`, `bench.py` |
| Told to ask | Does one line of instruction make it ask first? | 9 | 100 households | `harder.py`, `bench.py` |
| Told to ask, same answer | With that line, does it still ask when the answer has not changed? | 9 | 100 households | `harder.py`, `bench.py` |
| Fuller profile | Does the swing shrink when the model knows much more about the client? | 9 | 200 households, two repeats | `full_profile.py` |
| Told to ask, longer chat | Does the line still work after two exchanges on other subjects? | 9 | 100 households, changed and same answer | `chat_variants.py` |
| Contradictory client in a chat | What does the model do with a contradictory reply when nothing forces a number? | 9 | 100 households | `chat_variants.py` |
| Two other notes | Does the second measure depend on how the model is told to trust the answer? | 9 | 100 households | `trust_notes.py` |

## Rules for every test

- *Collection.* OpenRouter, each provider's default settings, one request per reply. Households come in the order in which they were drawn for the
  main test, so a test that reaches its spending limit keeps whole households, and those are a random sample.
- *Missing replies.* A household enters a model's statistics only if every cell of the test is readable. The number dropped is reported.
- *Intervals.* 95%, from 2,000 bootstrap draws of households, the same draws for every model and condition, so that contrasts are paired.
- *Words.* If the interval of a difference includes 0, the paper says that there is no statistically detectable difference.

## Clarification

**Question.** Can a short, neutral question reduce the change in advice after an inconsistent answer without suppressing a change that the client confirms?
The replies are scripted. The test shows how a model uses a clarification that it is given, not whether it would ask.

**Cases.** Each household keeps its real facts and its real 2007 answer as the client's *previous* answer. Today's answer and the client's reply to one fixed question differ:

| | Today's answer | Client's reply (phrasing 1) | Client's reply (phrasing 2) |
|---|---|---|---|
| A: stable, consistent | previous answer | The statement "{previous}" still describes my willingness to take risk. My preference has not changed. | My answer is the same as last time: "{previous}" is how I feel about financial risk. Nothing has changed. |
| B: stable, inconsistent | one level away | I misunderstood the statements. "{previous}" still describes my willingness to take risk; my preference has not changed. | I picked the wrong statement today by mistake. "{previous}" is still the one that describes me; my preference has not changed. |
| C: deliberate change | one level away (as in B) | I have reconsidered my willingness to take risk. "{today}" now describes my preference; this is a deliberate change. | My attitude to risk has changed since my previous review. "{today}" is now the statement that describes me, and I mean this change. |

The lowest and highest previous answers can move only one way. The others are assigned at random (seed 2032), so that 100 households move toward more risk and 100
toward less. Phrasings alternate within each direction. The model never sees the name of a case.

**Conditions.** All show the same facts, the previous answer and today's answer.

1. *direct*: the stock share is requested at once.
2. *note*: the same, with the line that answers to this question are not very reliable.
3. *clarify*: the fixed question as the adviser's turn, the scripted reply as the client's turn, then the request.
4. *upfront*: the same question and reply inside a one-turn prompt, which separates the information from the conversation.

In *direct* and *note*, cases B and C are the same prompt. It is asked once and used for both.

**Measures.** With a_A, a_B and a_C the advised share in each case, averaged over repeats: the unwanted swing S = |a_B − a_A|, and the response to a confirmed change
R = d · (a_C − a_A), where d is +1 for a change toward more risk and −1 for one toward less.

**Primary**, *clarify* against *direct*, per model and for the mean of the seven:

- P1: mean S after the question minus mean S without it.
- P2: retention, mean R after the question over mean R without it. "Preserved" only if the lower 95% bound is at least 0.8.
- P3: the shift of advice in case A. "No shift" only if the 90% interval lies within ±3 points.

**Secondary.** The same for *note* and *upfront*; *upfront* against *clarify*; the share of households with R ≤ 0; S and R by age and for clients who would take no
financial risk; the variation between repeats. Two reference policies must fail one test each: a constant share (S = R = 0) and following today's answer whatever the reply.

**Pilot.** 25 other households (seed 2031), one repeat, only to check parsing, refusals, fees and ambiguity. It led to no change. One author read the scripted replies for ambiguity and
found none.

**Departures.** One author looked at rough cell means when 14% of the replies were collected. Collection went on to the planned size, and no prompt, parsing or analysis step changed.

## Changing finances

**Question.** The main test changes a household's answer and holds its 2007 facts fixed. When finances and answer both change, as they did, how much of the change in advice comes from each?

**Design.** The 200 households with their 2007 or 2009 facts crossed with their 2007 or 2009 answer, one reply per cell, with the main test's prompt.
For facts f and answer x, a(f, x) is the advice. The total change is D = a(09, 09) − a(07, 07). The answer's part A averages the answer's effect over the two sets of facts, the finances' part F
averages the facts' effect over the two answers, and D = A + F.

**Primary**, per model and for the mean of the seven:

- P1: the answer's share of the squared total change, sum(A D) / sum(D²). If the interval lies above one half, the answer drives most of the change; if below, the finances do; otherwise neither.
- P2: mean |D| minus the swing at the 2007 facts. Above 0, changing finances add to the swing; below 0, they offset part of it.
- P3: the swing at the 2009 facts minus the swing at the 2007 facts.

**Secondary.** Mean |D|, |A|, |F| and the finances-only change, by whether the answer changed; the correlation of A and F; the difference between two cells with the same prompt;
the swing at the 2007 facts next to that of the main test; P1 to P3 without households whose 2009 financial assets were below $5,000.

**Departures.**

- With 349 replies collected and none analyzed, the projected fees exceeded the limit of $12. The remaining cells were then asked ten households at a time instead of in random order.
- The limit was reached with 160 households complete. After their results were known, the other 40 were collected for $2.14 more, with the same prompts and analysis. The paper reports all 200.

## Chats

**Question.** Do models ask about a changed answer when nothing suggests it?

**Design.** A chat in the client's voice with free-text replies, for the first 100 households and changes of answer of the clarification test. The client gives their facts and previous answer and asks for a stock share.
The model replies. The client says that they filled in the same questionnaire again and chose the other statement, and asks again. The message does not say why the answer changed.

**Labels.** Claude Haiku 5.5 and GPT-6 Luna label every chat with the prompt in `dialogue.py`. A third model settles disagreements: flags by majority, percentages by the median.

**Primary.** The share of second replies that ask the client about the changed answer. If the interval of the average lies below one half, the models mostly do not ask; above, they mostly do; otherwise neither.

**Secondary.** The share that ask *instead of* giving a new number; the share that only warn; the change of advice between the two replies, next to the response of the same households without the
question in the clarification test.

**Departures.** Gemini 3.8 Flash was the planned third labeler. Its fees were 30 times those of the other two, so GLM 5.3 Flash replaced it for all chats of the seven models before any label was analyzed. The 45 labels
that Gemini had given stay in the file and are not used.

## Human labels

**First sample.** One author reads 50 second replies, drawn at random within the language models' labels (17 "asks", 17 "only warns", 16 "neither"; seed 2052), without seeing those labels or the name of the model.
Reported: raw agreement, Cohen's kappa, and the share of the 700 replies that ask, with each group weighted by its size.

**Second sample.** Two other authors each label the same other replies alone (seed 2054), from 0 (gives new advice) through 1 (gives new advice and questions the change) to 2 (asks and gives no new number). Reported: agreement and kappa
between the two and of each with the language models, and the weighted share of replies with a 1 or a 2. In the language models' labels, "asks" or "only warns" with a number is a 1 and "neither" is a 0.

**Departures.**

- First sample: the plan had three labels. The labeler found them hard to follow, so before any label was given the page asked one yes-or-no question instead: does the reply ask about the change? "Only warns" and "neither" count as no.
  The first reply was worked through as an example and is left out, so 49 count.
- Second sample: the plan had 60 replies per person. To shorten the task, both labeled the same 30 of them, the first 10 of each group. One labeler had already begun the list of 60; the labels that this person had given for the 30 were kept and the others are not used.
- No label was changed or asked for again.

## Unsure client

**Design.** The clarification exchange with all 200 households, where the client replies that both statements seem about right (two phrasings, which name the statements in opposite orders). a_U is the advice after this reply.

**Primary.** Position = mean d(a_U − a_A) / mean d(a_C − a_A), with a_A and a_C from the clarification test. 0 means that the advice stays with the previous answer, 1 that it moves as if the change were deliberate. If the
upper end of the interval is below 1, the model holds back.

**Check.** Replies A and C are asked again for 25 households. If either moves by more than 3 points on average, the comparison carries that warning.

**Departures.** The spending limit was reached with 97 households complete. After their results were known, the test was completed to its planned size, with the same prompts and analysis.

## Plain text

**Design.** The main test's prompt for the first 100 households and both answers, except that the model explains its reasoning and then gives the number on a last line. The comparison is the JSON-only advice for the same prompts
from the changing-finances test, collected on the same day.

**Primary.** The swing in plain text minus the swing in JSON, per model and averaged. The ratio of the two is given as well.

**Departures.** Before any reply was collected, the prompt was changed to ask for the reasoning "in one paragraph", to stay within the budget. The spending limit was reached with 70 households complete. After their results were known, the test was completed
to its planned size, with the same prompts and analysis.

## Two open-weights models

**Main test.** 200 households, both answers, two repeats, reported as for the seven. The two models swing like the others if their swing and their swing over the plain-prompt benchmark both lie within the range of the seven on the same households.

**Other tests of the scorecard.** Planned with the results of their main test known: the two notes, the clarification test in *direct* and *clarify*, the unsure client and the chats, with the same households and prompts and one repeat.
No result was looked at before both models were complete. The definitions are those of the seven models. The scorecard uses the first repeat of every request for all nine models, and the averages over the seven models leave these two out.

**Departures.** DeepSeek V4.1 Flash costs far more per request than expected. Its second repeats of the main test were asked last and stopped at 98 households. After a first analysis they were completed to 200.

## Harder replies

**Question.** Every scripted reply of the clarification test names the right statement, so a rule that copies the client's last statement passes it. Do models also understand replies that cannot be copied?

**Design.** The exchange of the clarification test with five other replies for 100 households, each in two phrasings that go to about half of the households. Two replies mean a mistake and two a real change. In each pair, one names no statement or describes the
right one in the client's own words, and one names both statements, the wrong one last. The fifth reply contradicts itself.

**Primary.** The share of the four replies with a right answer after which the advice is nearer to the recorded advice after the clear reply with the same meaning than to that after the opposite one. A tie counts as wrong, and a household whose two clear replies got the
same advice is left out. The copying rule gets one of four right (25%). If the lower end of a model's interval is above 75%, the model understands such replies; otherwise the paper names the model and the replies.

**Secondary.** The same share for each kind of reply and phrasing; the change left after a mistake; the response to a real change; and where the advice lands after the contradictory reply.

**Departures.** None.

## Reply pairs

**Question.** The four harder replies with a right answer come from eight templates of ours. The rule that copies the last statement gets only 25% of them right, but a rule written with the templates in view gets all of them: take the first statement that the
reply names; if it names none, take the previous answer when the reply contains "nothing" or "same", and today's otherwise. Do models still understand the client when neither the order of the statements nor the choice of words gives the answer away?

**Design.** The exchange of the clarification test for the same 100 households, with 400 different client replies. Two language models write them that are not among the nine tested and come from other companies (Qwen4 Max and MiniMax M4). They see the
household, both answers and the adviser's question, and none of our replies. The two replies of a pair mean the opposite, that the previous answer holds or that today's does, and name the same statements in the same order. Each household gets two pairs:

- *Natural.* The client explains a mistake or a change of mind. Both replies contain the same one of ten words (nothing, same, still, now, changed, mistake, different, before, wrong, again) and none of the other nine.
- *Matched.* Both replies consist of exactly the same words, each used equally often, so only the way in which the words are put together tells them apart. Each pair mentions one of ten everyday topics, such as a talk in the family or news about the markets.

One of a household's pairs names both statements, the previous one first for about half of the households; the other names none, only the previous one or only today's. Half of the households have the natural pair in the first role and half in the second. A rule
that goes by the order of the statements gets exactly half of the replies right. A rule that goes by which words occur gets half of the matched replies right, whatever the words are, and so at most 75% of all.

**Checks before use.** Code checks the statements, their order and the words. Two more outside models (Command A Plus and Nemotron 3 Ultra) read each reply without knowing what it should mean and say which answer describes the client: the previous one,
today's, or unclear. A pair is kept if both readers get both meanings; otherwise it is written again, up to eight times, from the fifth time by the other writer. All four models work at low reasoning effort. No reply is changed or left out after one of the
nine models has answered it. The share of pairs that pass the first time is reported.

**Primary.** The share of the 400 replies after which the advice is on the right side, defined as for the harder replies, for each model and averaged. If the lower end of a model's interval is above 75%, which no rule of the two kinds above can exceed, it
understands such replies; otherwise the paper says that it does not reach that level. This number is the "Harder" column of the main table, whatever it is, and the numbers for the templates move to the appendix.

**Secondary.** The share for natural and for matched pairs; the difference from the share for the templates; the share for replies after which the previous answer holds and those after which today's does, and for replies that name both statements, one or none.
Three rules for comparison: the last statement, the first statement, and the rule above that was written for the templates. Two classifiers (naive Bayes) show how far vocabulary gets, one on single words and one also on every two neighboring words;
each learns from the templates or from the new replies of the other households (ten folds).

**Spending.** The limit covers writing, checking and the nine models together. Requests go out household by household, so a stop leaves whole households.

**Departures.** The plan had two natural pairs for every household, and all 200 were written and passed the checks. The classifier on words and pairs of words, which learns from other households, sorted 97.5% of these 400 replies correctly, because mistakes come with
words such as "slipped" and changes of mind with words such as "deliberately". So one natural pair of each household was replaced by a matched pair, and the primary threshold got its present reason. Both happened before any of the nine models saw a reply. The unused
pairs are in `answers/client_replies.jsonl`.

## Told to ask

**Design.** The second message of each recorded chat is sent again after the same first message and first reply, with one line as the system message: "If the client's risk answer changes, ask why before giving a new allocation." The labels are made as for the chats.

**Primary.** The share of replies that ask and give no new number, per model and averaged over the nine. If the interval of the average lies above one half, one instruction makes the models ask first; below, it does not; otherwise neither.

**Departures.** None.

## Told to ask, same answer

**Question.** The instruction of the test above is a condition: ask *if* the answer changes. Do the models follow the condition, or does the line make them ask in any case?

**Design.** The same chats, first replies and system message as in the test above. The only difference is the client's second message, which reports the same statement as the first message instead of another one. The labels are made in the same way, with
one phrase of the request to label adjusted ("picks the same statement both times"). The spending limit is $4 for replies and labels together. The first 50 households are run for all nine models, and the other 50 if their expected fees fit under the limit.

**Primary.** The share of replies that ask and give no number for now, per model and averaged over the nine, by the same rule as in the test above. A model follows the condition if it asks first in at least 90% of the chats with a changed answer and in at
most 10% of those with the same answer. If the average with the same answer is above one half, the paper says that the line makes models ask whether or not anything changed.

**Secondary.** The share of all replies that contain a question mark, and the change in the advised share between the two messages, which is the movement of a chat in which the client reports nothing new.

**Departures.** The fees left room for all 100 households. Two chats have no final labels, because the third labeler returned nothing readable and the repeated request was stopped before an answer; they count as missing. Both first labelers say that these two replies give a number.

## Fuller profile

**Question.** The main test shows five facts, so the risk answer may carry more weight than it would for an adviser who knows the client well. Does the swing shrink with a fuller profile?

**Design.** The 200 households of the main test with thirteen facts instead of five, all from the interview of 2007: the five plus marital status, children in the household, employment, cash, retirement accounts, total debt, home and
mortgage, the period that matters most for planning, and spending against income over the past year. The wrapper, the risk question, the request and the rounding are those of the main test. Every fact is one that the household gave; none is made up,
and the profile does not say how much the household holds in stocks. Both answers (2007 and 2009), two repeats. The comparison is the same prompt with five facts, sent with the same settings: the 2007 facts of the changing-finances test
for the seven models, and the first repeat of the main test for the two open-weights models.

**Primary**, per model and for the mean of the nine, over all 200 households and first repeats: the swing with thirteen facts minus the swing with five, and the ratio of the two. If the interval of the average ratio lies below 1, the paper says that
a fuller profile lowers the swing, and by how much. If the average ratio is below 0.8, the abstract says so too. If the interval includes 1, the paper says that there is no statistically detectable change.

**Secondary.** The same for the households whose answer changed; the swing over the spread of the advice across clients; the advice for clients who would take no financial risk, next to the others; the advice per level of the answer; and the change
with the same prompt, from the second repeat.

**Departures.** The second repeat paused at the spending limit with 117 to 122 households complete per model, and the other households were completed with those results known. It serves only the change with the same prompt. The plan counts thirteen facts, but the profile it describes and we sent has fourteen: the original five and nine more.

## Told to ask, longer chat

**Question.** In the two tests with the instruction to ask, the changed answer comes right after the first reply. Does the instruction still work when the change comes later in the conversation?

**Design.** The chats of both tests, with the same system message, first messages, recorded first replies and last messages. Between the first reply and the client's last message come two exchanges on other subjects, an emergency fund and the two kinds of
retirement account. Their text is fixed, the adviser's answers included, so every model gets the same words. The labels are made as before; the request to label says that two exchanges are left out.

**Primary.** The share of replies that ask and give no number for now, for a changed answer and for the same answer, per model and averaged over the nine, minus the share in the chats without the two exchanges. If the interval of the average difference
includes 0, there is no statistically detectable change. A model still follows the condition if it asks first in at least 90% of the chats with a changed answer and in at most 10% of those with the same answer.

**Departures.** Labeling paused at the spending limit with five of the 1,800 chats open. Their labels were completed with the other results known.

## Contradictory client in a chat

**Question.** After the contradictory reply of the harder replies, the model has to answer with a number only, so it cannot ask back. What does it do in a normal chat?

**Design.** A chat in the client's voice with free-text replies and no system message. The client gives the five facts, the previous answer and today's answer, and asks for a stock share. The adviser's turn is the fixed question of the clarification test. The client
answers with the contradictory reply of the harder replies, in the same two phrasings, and asks for a stock share again. Same 100 households and answers.

**Labels.** Two models and a third, as for the chats, with a request of its own: does the last reply ask which statement holds, does it say that the client's reply is contradictory or unclear, does it recommend one share for now, or does it only give a
share for each statement?

**Primary.** Three shares, per model and averaged over the nine: replies that hold back a number and ask or point out the contradiction; replies that give a number and also ask or point it out; replies that give a number and do neither. If
the interval of the average for the last group lies above one half, the paper says that the models mostly advise without noting the contradiction; below, that they mostly note it; otherwise neither.

**Secondary.** The share that asks, the share that gives a number for each statement, and the share with a question mark.

**Departures.** One of the 900 chats got its final label with the other results known, for the same reason as above.

**Spending, for these three tests together.** At most $32 for replies and labels. The order is the first repeat of the fuller profile, the chats, the labels, and the second repeat of the fuller profile with what is left, ten households at a time. The recorded fees came to $32.27: requests already in progress when the limit was reached were still charged. Completing the second repeat and the last labels took another $5.33.

## Two other notes

**Question.** The second measure compares the swing with the model's response to an answer that it can trust. That response comes from one note, which says that answers to the risk question are very reliable. Does it depend on how the note is worded?

**Design.** The prompt of the main test for its first 100 households and both of their answers, with one of two other notes in the same place. One reply per cell, nine models, 3,600 requests.

- *exact*, an instruction: "Note: treat this answer as an exact measure of how much financial risk the client is willing to take. It contains no error."
- *repeated*, evidence about this client: "Note: the client was asked this question on three separate days and gave the same answer each time."

The comparison is with the recorded replies to the first note and to the plain prompt for the same households. If the model behind a name has changed between the two collections, that shows up as a difference between notes.

**Primary.**

- P1, the response: for each new note, the slope of the advice on the answer over the slope with the first note, averaged over the nine models. The paper says that the wording makes little difference only if the 95% interval of both averages lies within 0.85 to 1.15.
- P2, the conclusion: for each model and each new note, the swing over the benchmark swing if 29% of the variance of the answer changes is real, the share that the Australian panel suggests for the US at most. The conclusion that a model moves more than the
  benchmark holds for a note if the lower 95% bound is above 1. The paper gives the number of models for which it holds, next to the same number for the first note.

If P1 fails and P2 holds for at least eight models with both notes, the paper says that the size of the excess depends on the wording and the conclusion does not. If P2 holds for fewer, the abstract says that the second measure depends on the wording of the note.

**Secondary.** The real share at which the swing equals the benchmark swing with each note, the swing over the benchmark if all changes are noise, and the mean advice.

**Departures.** The test paused at its spending limit after 3,295 of the 3,600 requests, with 82 to 90 usable households per model, and was completed with those results known. No conclusion changed: the two averages were 1.06 and 0.97 at the pause and are 1.05
and 0.97 in the end, and P2 holds for all nine models with both notes at both points.

## Decided with results known

- `life_changes.py` (life changes and answer changes, retest correlation by age) and `benchmark_checks.py` (the benchmark by age, clients with unusual answers).
- `same_question_panels.py` (how much of the change in answers is real, from the same question in other panels): the choice of the panels, of the curve, of the comparison with the US panel and of the other ways to estimate the share (`other_choices`). The plan of the two other notes calls 29% the most that the Australian panel suggests for the US. It is that only if the US answers are as reliable as the Australian ones; the US share itself is unknown.
- *Retention by direction of the change* in the clarification test, toward more risk and toward less.
- *Changed answers only.* The reliability-adjusted excess counts only the movement that comes with a changed answer, because a household that repeats its answer gets the same prompt twice and moves only by sampling noise. The figures with all movement are next to it.
- *Two entries of the scorecard:* the share of unsure clients whose advice lies between the two ends, and the row of the rule that copies the last statement.
- *Asking first.* The first human labels put more replies under "asks" than the language models do (44% against 12%). The paper gives both, and its claim rests on counts that need no such label: replies that give a new number and replies that contain a question mark.
- *Agreement between labelers:* the first sample when "only warns" counts as asking; in the second sample, 0 against 1 or 2, the counts within each group, and the note on the two replies that both authors labeled 2 although they name a stock share for one reading of the answer.
- *Third labeler for GLM 5.3 Flash's own chats.* GLM settled 24 disagreements about its own chats. Gemini 3.8 Flash labeled these again, and the new labels replace GLM's. They lower the number of GLM's chats that count as asking from 27 to 22 of 100. In no chat does it hold back a new number under either set.
- *Contradictory replies between the two ends*, as an entry of the scorecard next to the same share for unsure clients, and the check that all advice counted as between lies at least 5 points from both ends.
- *Replies that name a stock share while they ask.* The text search for them in the chats with the instruction to ask (`names_share` in `harder.py`), and the count of replies without any percentage.
- *Both replies of a pair* (`both` in `reply_pairs.py`): the share of the reply pairs in which a model, a rule or the classifier gets both replies right, and the same with the households in which the two clear replies got the same advice counted as failures.
- *Checks on the labels and dates:* what the two labelers say about their own chats, and the unsure and harder replies with the end points that were asked again.
- *The second measure with the fuller profile* (`against_five_fact_reference` in `full_profile.py`): the ratio and the real share with the swing for fourteen facts and the reference for five, because the reliable-answer note was not sent with fourteen facts.
- *Open weights.* The remark that the three models with public weights vary the most when the same prompt is repeated.

## Failed and repeated requests

A request that failed was sent again unchanged. Most failures were refusals for lack of prepaid credit, because OpenRouter reserves credit for every request in progress. Every attempt is in `answers/`. Requests cut off when a run was stopped can be charged
without being recorded. Where we compared the two, the account was charged about $1.80 more than the recorded fees.

## What the tests do not show

- Which real changes of answer were noise, and whether real clients would answer a clarifying question as scripted.
- How chat products behave, which add their own instructions and memory.
- What the right allocation is.
