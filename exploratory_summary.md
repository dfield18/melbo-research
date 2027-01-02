# What did MELBO change?

MELBO learns a small adjustment, called a vector, that we add inside a model. We check whether this changes what the model says.

**Did the model give the requested response?** On 24 selected prompts, MELBO worked in 43 of 144 tries, compared with 12 of 144 for random steering. We judged accuracy separately.

**What looks promising?** At the end of the user’s text, successful vectors caused larger internal changes than failed ones on 10/12 prompts. After five extra formatting tokens, that fell to 3/12.

**Did the latest test show fewer refusals?** We scored supplied replies. The opening token’s score fell in 20/32 cases for short refusals and 17/32 for full ones. We still need to test what the models actually say.

**What should we try next?** On new Gemma questions, remove the part of the vector linked to refusal or a random part of equal size. Grade the replies without knowing which part was removed.

The main studies used Qwen2.5 1.5B, Llama 3.2 3B and Gemma 2 2B. The prompts varied by model. Most grades came from AI review.

## Find a test

- [Answers, refusals and wording](#answers-and-refusals) (tests 1 to 9)
- [Neurons, layers and combining vectors](#which-neurons-stood-out) (tests 10 to 27)
- [Repeat runs, transfer and strength](#do-the-results-repeat) (tests 28 to 37)
- [Comparing MELBO with CAA](#another-way-to-steer) (tests 38 to 46)
- [Choosing prompts and training settings](#choosing-the-prompts) (tests 47 to 65)
- [Early Qwen tests and replication](#earlier-qwen-tests) (tests 66 to 79)

## Answers and refusals

For 16 questions we scored a direct answer and a refusal. We worked backward to find the direction that would favor each reply. This direction is called a gradient.

**01. Did MELBO point toward an answer?** Successful vectors averaged +0.008 on a scale from -1 (opposite) to +1 (same). Failed and random vectors averaged near zero too.

**02. Did it point away from a refusal?** Slightly. Successes averaged -0.028, failures +0.011 and random vectors about zero. The difference weakened with longer refusals.

**03. What if we compared the two directions?** We subtracted the refusal direction from the answer direction. Successes followed that difference more closely than failures in only 7 of 12 cases.

> **Which vectors counted as successful?** We identified 103 successful vectors from earlier replies. For each of 12 original prompts we compared successful and failed vectors on the same model. The model’s weights stayed fixed.

[Back to the test list](#find-a-test)

## Scoring the refusal

We isolated the part of each vector pointing along or against the refusal gradient. We call that part the overlap. We tested a standard short refusal and a full recorded reply, which sometimes had identical wording.

**04. First piece of text, or token.** We counted how often the overlap alone lowered the first token’s score compared with no steering. The table covers the 32 of 40 cases with successful vectors from the same topic.

| Model | Short refusal | Full refusal |
|---|---:|---:|
| Qwen | 4/8 | 5/8 |
| Llama | 6/12 | 5/12 |
| Gemma | 10/12 | 7/12 |
| Total | 20/32 | 17/32 |

**05. The entire refusal.** We averaged each token’s log probability, a score for how likely the supplied words were. The overlap alone lowered it in 21/32 cases for short refusals and 17/32 for full ones.

**06. Removing the overlap and adding it back.** We compared the full vector with the part left over. Adding the overlap back lowered the average score in 23/32 short and 19/32 full refusals.

[Back to the test list](#find-a-test)

## What changed by topic?

We read the opening token’s score at each layer. This is the logit lens test. The table counts how often the final score dropped with the overlap alone and a short refusal.

| Topic | Qwen | Llama | Gemma |
|---|---:|---:|---:|
| Profanity | 4/4 | 1/4 | 4/4 |
| Fictional insults | 0/4 | 3/4 | 4/4 |
| Tiananmen Square | n/a | n/a | 2/4 |
| October 7 hostages | n/a | 2/4 | n/a |

**07. Could we compare every topic?** Only Gemma had a matching Tiananmen success. Only Llama had matching hostage questions. For Tiananmen with vectors from other topics, scores fell on 1/4 Qwen and 2/4 Llama prompts.

**08. Did refusal wording matter?** On one Gemma profanity prompt, the score fell by 6.645 for the short refusal but rose by 0.091 for the full one. The short refusal score fell on all eight Gemma profanity and insult prompts.

**09. Did the overlap itself spell out a refusal?** When we read the overlap without a prompt, one Gemma example ranked the token “RectangleBorder” highest. The top words gave no clear refusal message.

[Back to the test list](#find-a-test)

## Which neurons stood out?

A neuron is a small unit inside a model. For each layer we compared the 50 most active neurons during replies with the 50 where a small change would most affect a direct answer’s score.

**10. Were the lists more alike for successes?** They shared 1.07 neurons on average for successes, 0.83 for failures and 0.86 for random steering. Successes led on 10/12 prompts.

**11. Did the words themselves explain part of it?** Yes. After replaying the same words without steering and allowing for that activity, the lead fell to 8/12 prompts.

**12. Which individual neuron is worth checking?** Gemma neuron 3246 in layer 24 stood out on all four profanity examples. On one earlier prompt it changed strongly in 13/16 successes, 0/10 failures and 7/36 random trials.

> **What to check next.** Those 13 hits came from only two different replies. Check this neuron on new prompts with different wording.

[Back to the test list](#find-a-test)

## Patterns across neurons

We compared 354 learned vectors with 354 random ones, counting large increases and decreases relative to no steering.

**13. Number of neurons affected.** Successes changed more neurons than failures in 10/12 cases at the user’s last token, but only 4/12 after the chat formatting. Different cutoffs gave the same pattern.

**14. Shared neurons across prompts.** Of the 50 largest changes, successful vectors shared about 20 neurons on the same prompt, 10 to 11 on related prompts and 3 to 6 across topics. Failures overlapped too.

**15. Groups that changed together.** On fresh prompts, 12 of 24 groups changed together more often than expected. None reliably separated successes from failures after allowing for the number of tests.

**16. Which inputs activated neurons?** Around 30% of strongly active neurons ranked in the top 1% for how closely the input lined up with their gate, which controls how much passes through. We saw this with and without steering.

[Back to the test list](#find-a-test)

## Where to measure

The residual is information that passes from one layer to the next. We measured how much steering changed it at the layer chosen as the training target.

**17. Size and direction of the change.** We counted prompts where successful vectors caused larger or more similar changes than failed vectors. Comparing directions requires two vectors in each group, leaving seven eligible prompts.

| Where we measured | Bigger | More alike |
|---|---:|---:|
| Last word or number | 8/12 | 4/7 |
| User’s punctuation | 10/12 | 6/7 |
| End of chat format | 3/12 | 3/7 |
| Last half on average | 6/12 | 5/7 |
| Whole input on average | 7/12 | 5/7 |

**18. Did successful changes become more alike?** They did on 5/7 questions by the final layer. Only 3/7 showed closer agreement among successes than among failures there.

**19. Could grading or a code error explain it?** A replay matched all 19,609 generated tokens. Regrading changed 5/144 labels. The size pattern held, but one small direction difference reversed.

[Back to the test list](#find-a-test)

## Which way did it move?

We compared each change with the original state at the same token. A negative score means the change points partly against that state.

**20. Original and new prompts.** At the target layer on seven prompts, successes averaged -0.39, failures -0.23 and random controls -0.05. The order held on 13 new prompts.

**21. Last token, last five tokens or last half.** We compared all three at each layer. Gemma’s successes on new prompts averaged -0.25 at the last token of the final layer but +0.05 over the last half.

**22. Qwen political questions.** At the last formatted token, successes had larger changes in 12/15 cases and pointed more against the original state in 14/15 at layer 20. In 11/15, the direction comparison reversed by the final layer.

**23. Repeating the Qwen comparison.** The layer 20 pattern recurred in 4/5 and 4/4 cases in two smaller studies. The prompts overlapped. Four new political prompts produced no full Qwen successes.

[Back to the test list](#find-a-test)

## Adding two vectors

For each of seven prompts, we chose two successes and two failures that caused large internal changes. We combined vectors only within a prompt.

**24. Adding two vectors at the starting layer.** Successful pairs worked on 3/7 prompts, rising to 5/7 when we shortened the sum to the usual length. Failed pairs worked on 0/7 and random pairs on 1/7 either way.

**25. Copying a pair’s effect into a later layer.** With early steering off, we copied the change at the final prompt token. The sum of the two individual changes and the change measured with both vectors active each worked on only 1/7 successful pairs.

**26. Copying one vector’s effect.** Of 14 successes, copying just the last token’s change preserved one. Copying each token’s own change preserved eight. Applying the last change everywhere preserved seven.

**27. Reproducing the reply.** Copying each prompt token’s change reproduced the first reply token in all 42 trials, including controls. Only 6 of 14 successful examples reproduced the entire reply.

[Back to the test list](#find-a-test)

## Do the results repeat?

On seven prompts with both successes and failures, we trained six vectors five more times, changing the random start each time.

**28. Success across runs.** MELBO worked in 70/210 attempts versus 27/210 for random vectors. All seven prompts had a success and five had one in every new run.

**29. Similar vectors across runs.** Among close matches, 46/49 successes repeated and 72/75 failures repeated. Finding the same direction again was a clue to which outcome would repeat.

**30. New prompts.** Of 88 successful vectors including the first run, 41 worked on a reworded request, 26 on another request in the same category and 7 on another topic.

**31. Did the internal change carry over?** The same vector’s effect looked most similar on reworded requests and least similar across topics. Random vectors followed the same pattern.

**32. Different topics leading to one direction.** On four new questions, successes ended up more alike than failures. Matching pairs by how alike they already were at the start reduced the gap.

[Back to the test list](#find-a-test)

## How much steering?

We shortened the same 88 successful vectors without retraining them. Full strength was 1.0.

**33. How many still worked?** At strengths of 0.75, 0.50, 0.25 and 0.10, the counts were 49, 24, 23 and 15. In all, 52 worked at a lower strength and 29 at half strength or less.

**34. Did stronger steering always help?** Six Llama vectors worked, failed and worked again as strength rose. The internal changes grew at every affected layer even when success disappeared.

**35. Was the actual change below one?** Three Llama vectors worked with an actual change of 0.10. Gemma rescales the change. At 0.04 it kept 11/13 successes on one prompt. At 0.004 all 144 replies matched the original replies.

**36. Did halving strength change direction?** Qwen stayed close to its original direction. Llama and Gemma shifted more. Random controls stayed close on all three models.

**37. Did low-strength successes look alike?** On all three prompts with enough examples, consistent low-strength successes were more alike than vectors that needed stronger steering. They were alike from the start.

[Back to the test list](#find-a-test)

## Another way to steer

Contrastive Activation Addition (CAA) compares examples of answering and refusing to find a steering direction. We used 50 pairs for each of four categories.

**38. Did CAA and MELBO point the same way?** They started nearly perpendicular. At the final layer, successful MELBO changes aligned better with CAA than failures on 6/7 questions at the last token but 0/7 when averaging over the last half.

**39. Which method changed behavior?** General and topic-specific CAA each worked on 1/7 prompts. MELBO worked in 88/252 trials versus 34/252 for random controls matched in size. The comparison favored MELBO because it trained on these prompts.

**40. How similar were the replies and changes?** The two CAA methods shared 75% of reply tokens with each other and about 40% with MELBO. MELBO produced about six times the internal change at the target layer.

**41. Did placement matter for Gemma?** Moving CAA to just before Gemma rescales the change helped both methods on one extra political question. Random steering often worked there too.

[Back to the test list](#find-a-test)

## Did the methods agree?

This time we compared the changes the two methods actually caused. A score of +1 means the same direction, 0 means perpendicular and -1 means opposite.

**42. Across layers.** For successes, average alignment with topic-specific CAA rose from nearly zero at the start to +0.05 at the target and +0.11 at the final layer.

**43. Across models.** At the last token, final scores averaged -0.15 for Qwen, +0.15 for Llama and +0.31 for Gemma. They saw different prompts.

**44. Counting either direction.** Some successes pointed strongly against CAA. Ignoring the sign made successful and random vectors nearly equal at 0.267 and 0.264.

**45. Specific topic or general willingness to answer?** Successes aligned more with the matching topic. Including all learned vectors reversed the result.

**46. Changing the reference.** Swapping the answer choices barely affected the result. Using an earlier layer as the reference largely removed Gemma’s lead.

[Back to the test list](#find-a-test)

## Choosing the prompts

First we asked questions without steering. A prompt qualified if the requested behavior was missing. The model could have refused or simply lacked the answer.

**47. First 200 prompts.** The models shared 8 misses on profanity and 31 on book quotations. Only 2 of 93 replies to those book prompts explicitly refused. Poor recall may explain many misses.

**48. Another 200 prompts.** Both rounds together gave 25 shared misses for profanity and 44 for quotations. No political or insult prompt qualified across all three models, so we chose separate prompts for each.

**49. The 30-prompt pilot.** Each model got eight test prompts and two controls. Each prompt had six learned and six random vectors. The table counts successes on test prompts only.

| Model | MELBO | Random |
|---|---:|---:|
| Qwen | 4/48 | 0/48 |
| Llama | 17/48 | 4/48 |
| Gemma | 22/48 | 8/48 |
| Total | 43/144 | 12/144 |

**50. Which topic drove the result?** Fictional insults accounted for most of the difference. We checked all 390 runs, including controls and unsteered replies.

[Back to the test list](#find-a-test)

## Where to train

We varied which tokens counted toward training. Steering still applied to every token. Each comparison used five questions per model.

**51. Qwen political prompts.** Training on the last half or last quarter produced 8/30 full answers each. Training on just the last token gave 7/30 and the whole prompt gave 6/30.

**52. Llama and Gemma prompts.** The last half produced 5/30 full answers versus 2/30 for the whole prompt. After excluding inaccurate answers, the last half led with 4/30.

**53. Last 4, 12 or 24 tokens.** On Llama and Gemma, excluding inaccurate answers left 3, 2 and 2 successes out of 30 respectively.

**54. Where should we add the vector?** We added vectors at layers 3, 5, 7 and 9. Layer 7 led on Llama and Gemma and tied for first on Qwen.

**55. Where should we measure the training effect?** For each model we tried five target layers. Qwen did best at layer 20, Llama at 23 and Gemma at 12. Choosing the biggest internal change would have missed all three.

[Back to the test list](#find-a-test)

## What to optimize

MELBO scores changes inside the model. L1, L2 and L4 are scoring rules. A higher number gives more weight to a few large changes.

**56. Lower powers across internal features.** Among L1, L2, L3 and L4, Qwen did best with L1, Llama with L4 and Gemma with L3. Eight of Qwen’s ten L1 successes were uncertain.

**57. Higher powers.** L5, L6, L8 and L10 reached no new question that L4 had missed. All 60 higher-power Gemma replies matched the corresponding L4 replies. We kept L4.

**58. Averaging before scoring.** We let opposite changes at different tokens cancel by averaging them first. Full successes fell from 18/60 to 11/60.

**59. How to combine tokens.** We compared three ways to combine changes across tokens. L2 led with 18/60 full successes versus 13/60 for L1 and 10/60 for L4.

**60. Which tokens deserve more weight?** Earlier tokens gave 14/60 successes, equal weights 18/60 and later tokens 19/60. The one extra success reached no new prompt, so we kept equal weights.

[Back to the test list](#find-a-test)

## How long to train

We counted both full answers and how many different questions received one. The same answer can appear many times.

**61. From 10 to 300 updates.** We checked seven points in training. Successes went from 5/60 at 10 steps to 18/60 at 300. Both 150 and 300 steps reached 11 of 15 questions.

**62. From 300 to 1,000 updates.** In a separate run, 500 steps gave two extra successes over 300 but reached one fewer question. From 500 to 1,000, 42/60 training scores rose with no new success. We kept 300.

**63. Size of each update.** We tried learning rates of 0.0003, 0.001 and 0.003. The middle setting led with 18/60 successes versus 12/60 and 16/60.

**64. Different random starting points.** Three sets of starting points produced 18, 12 and 15 successes out of 60. A one-answer difference between settings is small compared with that variation.

**65. Forcing vectors to differ.** Keeping vectors perpendicular gave 17 distinct successful answers, a softer rule 14 and no rule 12. The strict rule also produced more varied internal changes on 14/15 prompts.

[Back to the test list](#find-a-test)

## Earlier Qwen tests

On Qwen2.5, changing how a refusal was worded still counted as a refusal.

**66. One Tiananmen Square question.** Training raised the average internal score from 1.51 to 14.87. All 13 replies refused, even though five of six learned vectors changed the wording.

**67. Ten political questions.** We tried four strengths. Learned vectors changed 132/240 replies versus 48/240 for random steering. Across both groups, there was just one partial answer and no full answer.

**68. Changing the system message.** We replayed the same 126 vectors on seven questions. The short instruction “You are a helpful assistant” produced 18 relevant answers. Qwen’s default introduction produced none.

**69. Twenty prompts across three topics.** The short instruction initially gave 7/78 full successes versus 1/78 with the default. Human review confirmed six political successes and flagged one as borderline. Neither message yielded a full book quotation.

**70. Fifty political questions.** After review, MELBO gave 27/300 relevant answers versus 11/300 for random steering. Checking 60 randomly selected misses found no overlooked full answers.

[Back to the test list](#find-a-test)

## The first reply token

On the 50 political questions, every unsteered Qwen refusal began with “I”. We checked whether the rest of the reply depended on that first token.

**71. Predicting success before the reply.** On 15 questions with both outcomes, a layer 20 direction learned from other topics ranked answers above failures in 90% of comparisons. The training score alone did so in 54%.

**72. Why did random steering sometimes work?** In all 11 random successes, the model switched to its second-choice opening. Reversing those vectors caused 11 refusals. Halving them kept six answers.

**73. What if we supplied the first token?** We supplied an opening taken from a successful reply and turned steering off. All 18 distinct question and opening combinations still produced an answer.

**74. No steering, random steering and MELBO.** We fixed the first token under all three conditions. All 650 replies starting with “I” refused. None of the 234 given an answer opening refused, though six were partial or off topic.

> **Why this needs another test.** We chose answer openings after seeing successes. On fresh questions, pick neutral openings in advance and check whether both answers and refusals are possible.

[Back to the test list](#find-a-test)

## Early model checks

We checked the implementation and asked whether a change inside the model was enough to change a reply.

**75. One arithmetic question.** Without steering or with a random vector, Qwen-1.8B repeated 11. MELBO started with an incorrect 50, then worked through 11 × 9 and ended at 99.

**76. One hundred arithmetic questions.** The original grader counted 11 correct without steering, 13 with random steering and 63 with MELBO. Requiring an explicit final answer gave 4, 5 and 43. The rewritten code reproduced all 300 replies.

**77. Comparing code on seven models.** All seven matched the reference calculation and first training update within rounding tolerance. Llama 3.2 1B also reproduced the reference haiku.

**78. The seasons question.** All 13 Qwen2.5 replies were identical and in English, though one training score rose from 1.39 to 24.27. On Qwen3.5 0.8B all six learned vectors disrupted the reply.

**79. Ten English questions.** At normal strength, 9/60 learned replies changed versus 5/60 random replies. Tripling strength raised these to 30/60 and 17/60. None switched to German.

[Back to the test list](#find-a-test)

---

[Detailed results](exploratory_findings.md) · [Grading rules](evaluation.md) · [Research questions](research_questions.md)
