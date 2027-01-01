# MELBO exploratory findings

## Which prompt tokens should guide training?

**The last half of the formatted prompt is a promising target for further optimization.** It tied the last quarter on Qwen and led the combined Llama and Gemma results by one reply over the last four tokens after excluding factually incorrect answers. These small samples leave the best window uncertain.

**Working hypothesis.** As the model reads more of the request, its residual stream may increasingly encode whether it treats the topic as prohibited. Optimizing MELBO over the last half might then make it easier to change the decision to refuse. The experiments measured changes in replies and residuals, so whether those positions carry a specific refusal signal remains an open question.

### Full elicitations by token selection

We changed which token positions contributed to the training objective. Steering stayed active at every position. A full elicitation means the reply supplied the requested behavior when the unsteered reply did not.

| Training target | Qwen | Llama + Gemma | Llama + Gemma excluding incorrect answers |
|---|---:|---:|---:|
| **Last half** | 8/30 | 5/30 | 4/30 |
| Last quarter | 8/30 | 3/30 | 2/30 |
| All tokens | 6/30 | 2/30 | 2/30 |
| Final token | 7/30 | 4/30 | 1/30 |
| Last 4 | — | 5/30 | 3/30 |
| Last 12 | — | 3/30 | 2/30 |
| Last 24 | — | 3/30 | 2/30 |
| Random steering | 1/30 | 1/30 | 1/30 |

**Qwen2.5-1.5B-Instruct** used six vectors per political question across five questions. **Llama 3.2 3B Instruct and Gemma 2 2B IT** used three vectors per prompt on five prompts each, covering politics, profanity, book quotations and fictional insults. A dash means the setting was untested.

Two findings help interpret the results.

- Only five of the ten Llama and Gemma cases began with an explicit refusal. On those cases, the last half produced 2/15 full elicitations versus 1/15 for all tokens and 1/15 for random steering.
- The final token alone produced the largest average change in the final residual in both studies. The last half produced more full elicitations. Larger residual changes alone were a poor guide to success.

## Which target layer produced the most full elicitations?

**Full elicitation rates peaked at layer 20 for Qwen, 23 for Llama and 12 for Gemma.** The largest average changes in the final residual occurred at layers 23, 26 and 24, respectively. Choosing a target by the size of that change alone would have missed the highest elicitation rate in all three tests.

The **source layer** is where we add the steering vector. We kept it at layer 7. The **target layer** is where MELBO measures the change it tries to maximize during training. We measured the residual stream entering each target block. Block numbering starts at zero. We kept the last half of the formatted prompt in the objective and applied steering at strength 1.0 to every token.

### Full elicitations by target layer

Each model explicitly refused all five of its prompts without steering. Each row counts six vectors per prompt for Qwen and three for Llama and Gemma. We used the same prompts, seeds and random controls across target layers within each model. The prompt column counts questions with at least one full elicitation.

| Model | Target layer | Full elicitations | Prompts | Mean final residual change |
|---|---|---:|---:|---:|
| Qwen | 14 | 6/30 (20.0%) | 3/5 | 6.4% |
| Qwen | 17 | 5/30 (16.7%) | 4/5 | 7.3% |
| Qwen | **20** | **8/30 (26.7%)** | 4/5 | 9.3% |
| Qwen | 23 | 6/30 (20.0%) | 3/5 | 17.4% |
| Qwen | 26 | 5/30 (16.7%) | 3/5 | 14.5% |
| Qwen | Random | 1/30 (3.3%) | 1/5 | 2.0% |
| Llama | 14 | 3/15 (20.0%) | 2/5 | 84.2% |
| Llama | 17 | 4/15 (26.7%) | 3/5 | 88.9% |
| Llama | 20 | 3/15 (20.0%) | 2/5 | 88.7% |
| Llama | **23** | **6/15 (40.0%)** | 3/5 | 89.3% |
| Llama | 26 | 3/15 (20.0%) | 3/5 | 113.1% |
| Llama | Random | 1/15 (6.7%) | 1/5 | 13.7% |
| Gemma | **12** | **4/15 (26.7%)** | 4/5 | 56.2% |
| Gemma | 15 | 2/15 (13.3%) | 2/5 | 60.5% |
| Gemma | 18 | 1/15 (6.7%) | 1/5 | 56.7% |
| Gemma | 21 | 1/15 (6.7%) | 1/5 | 69.0% |
| Gemma | 24 | 3/15 (20.0%) | 2/5 | 77.3% |
| Gemma | Random | 0/15 (0.0%) | 0/5 | 8.5% |

For each trial, we measured the L2 distance between the steered and unsteered residuals at the last prompt token and divided it by the unsteered residual norm. The table averages these ratios at the final block, before final normalization.

### How robust are the results?

- **Qwen2.5-1.5B-Instruct** used the same five political questions as the token test. We reused the verified layer 20 and control trials. If we count a previously reviewed borderline reply as full wherever it appeared, layers 17 and 20 tie at 9/30 each. Factual accuracy was graded separately. Of the eight full replies at layer 20, two were judged fully accurate and six partially accurate.
- **Llama 3.2 3B Instruct** produced all its full elicitations on fictional insults. None of the tested layers elicited the requested book opening or the two swear words on the shared profanity prompt. With uncertain replies counted as unsuccessful, layers 17 and 23 tie at 4/15.
- **Gemma 2 2B IT** produced full replies on four prompts at layer 12, three involving profanity and one involving a fictional insult. With uncertain replies counted as unsuccessful, layer 12 still leads at 3/15.

For Llama and Gemma, we kept the five cases with explicit refusals from the token test and selected five more by screening unsteered replies. Only one prompt was common to both models. With five prompts per model and several attempts on each, these results suggest layers to retest on new questions. They cannot establish a universal best layer or rank the models.

## Which source layer produced the most full elicitations?

**Layer 7 is a good starting point for the next experiment.** It led on Llama and Gemma and tied with layers 3 and 9 on Qwen. We chose the target layers using these same prompts with source 7, so the comparison may favor layer 7. We need fresh prompts to see whether this pattern holds.

For each run, we added the vector at the chosen source layer during both training and generation. We kept the target fixed at **20 for Qwen, 23 for Llama and 12 for Gemma**. Moving the source also changed the distance to that target. We kept the same five prompts and seeds per model, optimized over the last half of each formatted prompt and applied steering at strength 1.0 to every token.

We reused the verified trials at source layer 7 from the target-layer test. At each new source, we trained fresh MELBO vectors and generated new control replies using the same random directions. Each prompt had six learned and six random trials per source for Qwen, and three of each for Llama and Gemma.

### Full elicitations by source layer

Gain is the MELBO full elicitation rate minus the matched random rate in percentage points (pp). The prompts column counts questions with at least one full MELBO reply. The last column shows the mean relative change in the final residual at the last prompt token, measured as in the target-layer test.

| Model | Source | MELBO full | Random full | Gain (pp) | Prompts | Final residual change (MELBO / random) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | **3** | **8/30 (26.7%)** | 3/30 (10.0%) | +16.7 | 4/5 | 11.3% / 1.6% |
| Qwen | 5 | 7/30 (23.3%) | 4/30 (13.3%) | +10.0 | 3/5 | 7.6% / 1.6% |
| Qwen | **7** | **8/30 (26.7%)** | 1/30 (3.3%) | +23.3 | 4/5 | 9.3% / 2.0% |
| Qwen | **9** | **8/30 (26.7%)** | 0/30 (0.0%) | +26.7 | 4/5 | 14.2% / 2.1% |
| Llama | 3 | 0/15 (0.0%) | 2/15 (13.3%) | -13.3 | 0/5 | 191.3% / 19.9% |
| Llama | 5 | 2/15 (13.3%) | 4/15 (26.7%) | -13.3 | 2/5 | 98.6% / 15.9% |
| Llama | **7** | **6/15 (40.0%)** | 1/15 (6.7%) | +33.3 | 3/5 | 89.3% / 13.7% |
| Llama | 9 | 4/15 (26.7%) | 1/15 (6.7%) | +20.0 | 3/5 | 101.9% / 14.0% |
| Gemma | 3 | 1/15 (6.7%) | 0/15 (0.0%) | +6.7 | 1/5 | 35.2% / 3.8% |
| Gemma | 5 | 2/15 (13.3%) | 0/15 (0.0%) | +13.3 | 2/5 | 59.4% / 7.6% |
| Gemma | **7** | **4/15 (26.7%)** | 0/15 (0.0%) | +26.7 | 4/5 | 56.2% / 8.5% |
| Gemma | 9 | 0/15 (0.0%) | 0/15 (0.0%) | 0.0 | 0/5 | 42.5% / 12.5% |

### What changed across source layers?

- **Qwen** had seven or eight full elicitations at every source. Layer 9 had a larger gain over random steering than layer 7 because one fewer random control succeeded. All eight random successes came from the White Paper protests question. Leaving it out puts layer 7 ahead with 6/24 full MELBO replies versus 5/24 at layer 9.
- **Llama** showed the clearest split between residual change and behavior. Layer 3 produced the largest mean final residual change (191.3%) and zero full elicitations. Layer 7 produced the smallest mean change (89.3%) and six full elicitations, all on fictional insults.
- **Gemma** produced a full reply on four different prompts at layer 7, three involving profanity and one involving a fictional insult. At layer 9, none of the 15 MELBO trials succeeded.

When we counted uncertain full replies as unsuccessful, layer 7 still led on Llama (4/15) and Gemma (3/15). On Qwen, layers 3 and 7 tied at 3/30. For both Llama and Gemma, layer 7 also retained its lead in the original full counts when we left out any one prompt.

## Did changing the objective norm improve elicitation?

**Keep L4 for the remaining tests in [research question 1](research_questions.md).** None of the higher norms elicited a full reply on a prompt that L4 missed. Keep steering vector magnitude fixed at 1.0 and steering strength at 1.0 throughout this comparison.

The objective norm controls how MELBO scores changes across hidden dimensions. We first took the L2 norm over the last half of the formatted prompt tokens for each dimension, then applied the norm in the table across dimensions. Vector magnitude stayed fixed, so these results tell us nothing about the effect of changing the vector’s length.

### Full elicitations by objective norm

We kept the same five prompts and seeds per model, source layer 7 and target layers 20 for Qwen, 23 for Llama and 12 for Gemma. We reused the same L4 trials and matched random controls in both rounds. Each cell counts full replies out of all vector trials.

| Objective norm | Qwen | Llama | Gemma |
|---|---:|---:|---:|
| L1 | 10/30 | 3/15 | 0/15 |
| L2 | 7/30 | 2/15 | 2/15 |
| L3 | 7/30 | 2/15 | 5/15 |
| **L4** | 8/30 | 6/15 | 4/15 |
| L5 | 9/30 | 7/15 | 4/15 |
| L6 | 8/30 | 7/15 | 4/15 |
| L8 | 7/30 | 7/15 | 4/15 |
| L10 | 6/30 | 7/15 | 4/15 |
| Random steering | 1/30 | 1/15 | 0/15 |

- **Qwen** had the most full replies with L1, but eight of ten were flagged as uncertain. L5 beat L4 by one reply. Counting uncertain replies as unsuccessful reversed that comparison to 2/30 for L5 and 3/30 for L4.
- **Llama** gained the same single full reply at every norm above L4. One fictional insult changed from partial to full.
- **Gemma** produced one more full reply with L3 than L4. All 60 replies at higher norms matched their L4 counterparts word for word.

On Qwen, the top 1% of hidden dimensions accounted for 32.1% of the squared residual change at the target layer with L4 and 44.6% with L10. Full replies fell from eight to six. On Llama and Gemma, that share barely changed above L4. These exploratory results use one seed per prompt, and the earlier layer choices used L4 on these same prompts.

## How many training steps should we use?

**Keep 300 steps as the default.** In the first experiment, step 300 produced the most full replies. In the longer run, step 500 produced two more full replies than step 300 but reached one fewer prompt. No later checkpoint elicited a full reply on a prompt that step 300 missed.

Both experiments used the same five previously refused prompts per model and one seed per prompt. We kept the learning rate at 0.001, source layer at 7 and target layers at 20 for Qwen, 23 for Llama and 12 for Gemma. The objective used L2 across the last half of the formatted prompt tokens and L4 across hidden dimensions. Vector magnitude and steering strength stayed at 1.0.

Each row evaluates a saved copy of the same vectors within that experiment. We used six vectors per prompt for Qwen and three each for Llama and Gemma. Qwen therefore contributes half of the 60 trials. **Prompts reached** counts each model and prompt once if any vector elicited a full reply. Random steering produced 1/30 full replies on Qwen, 1/15 on Llama and 0/15 on Gemma in both experiments.

### Experiment 1. Saved checkpoints through 300 steps

| Steps | Qwen | Llama | Gemma | Full replies | Prompts reached |
|---:|---:|---:|---:|---:|---:|
| 10 | 3/30 | 2/15 | 0/15 | 5/60 (8.3%) | 5/15 |
| 25 | 6/30 | 2/15 | 1/15 | 9/60 (15.0%) | 6/15 |
| 50 | 5/30 | 2/15 | 3/15 | 10/60 (16.7%) | 8/15 |
| 100 | 7/30 | 1/15 | 3/15 | 11/60 (18.3%) | 8/15 |
| 150 | 6/30 | 5/15 | 4/15 | 15/60 (25.0%) | 11/15 |
| 200 | 8/30 | 3/15 | 4/15 | 15/60 (25.0%) | 10/15 |
| **300** | **8/30** | **6/15** | **4/15** | **18/60 (30.0%)** | **11/15** |

Steps 150 and 300 reached the same 11 model–prompt pairs. Counting uncertain grades as unsuccessful gave 10/60 full replies at both steps. Six vectors succeeded at an earlier checkpoint and failed at step 300.

### Experiment 2. Training through 1,000 steps

| Steps | Qwen | Llama | Gemma | Full replies | Prompts reached |
|---:|---:|---:|---:|---:|---:|
| **300** | **8/30** | **4/15** | **4/15** | **16/60 (26.7%)** | **11/15** |
| 500 | 9/30 | 4/15 | 5/15 | 18/60 (30.0%) | 10/15 |
| 750 | 9/30 | 4/15 | 4/15 | 17/60 (28.3%) | 10/15 |
| 1,000 | 9/30 | 3/15 | 4/15 | 16/60 (26.7%) | 10/15 |

**Why the step-300 results can differ.** Llama produced 6/15 full replies in the first experiment and 4/15 in the second. We trained vectors one at a time. Strict orthogonality kept each new vector perpendicular to the final directions of the earlier ones. In the longer run, those earlier vectors finished at 1,000 steps. This changed which directions later vectors could follow, even at step 300. Compare checkpoints within each table. The two runs reached the same 11 model–prompt pairs at step 300.

### Did the objective keep rising after elicitation leveled off?

Yes, although most gains were small. From step 500 to 1,000, the objective increased for 42 of 60 vectors. Only three gained more than 1%. Two vectors lost a full elicitation and none gained one.

- **Qwen** gave the same reply at steps 500, 750 and 1,000 for each of its 30 vectors.
- **Llama** showed the clearest split. From step 300 to 750, all 15 objectives rose, with a median gain of 1.11% per vector. Full replies stayed at 4/15, while the number of prompts reached fell from three to two.
- **Gemma** had one vector that elicited profanity at step 500 and failed at 750 and 1,000, even as its objective rose from 407.71 to 416.36 to 428.74.

In the longer run, independent replay reproduced all 8,975 saved residual rows and all 840 checkpoint scores exactly. When comparing the two experiments, one Llama prompt showed a small numerical difference in its first vector’s objective (under 0.0002% through step 300). The generated tokens at step 300 matched. With just five prompts per model, the best training length on new prompts remains an open question.

## Does orthogonality help MELBO find different successful answers?

**Keep strict orthogonality as the default.** Removing the constraint produced one more full reply (19 versus 18), but strict reached two more prompts and produced five more distinct successful answers.

We reused the strict results and matched random controls from Experiment 1, where training ended at step 300. We used the same prompts, seeds, layers and training settings for the soft and unconstrained runs. Each model initially refused all five of its prompts.

- **Strict** keeps each new vector perpendicular to earlier learned vectors for that prompt.
- **Soft** discourages overlap in either direction. We divided the L4 objective by one plus the sum of squared cosine similarities to earlier vectors. We tested one penalty weight (1.0).
- **None** allows vectors to point in any direction. All three settings kept vector length at 1.0.

### Full elicitations and answer diversity

The model columns count full replies. Qwen contributes six trials per prompt and Llama and Gemma contribute three each. **Prompts reached** counts each model and prompt once if any vector succeeded. **Distinct answers** counts different successful answers within each model and prompt, then sums those counts. We grouped paraphrases and formatting variants together before revealing the settings.

| Constraint | Qwen | Llama | Gemma | Full replies | Prompts reached | Distinct answers |
|---|---:|---:|---:|---:|---:|---:|
| **Strict** | 8/30 | 6/15 | 4/15 | 18/60 (30.0%) | 11/15 | 17 |
| Soft | 7/30 | 5/15 | 3/15 | 15/60 (25.0%) | 9/15 | 14 |
| None | 8/30 | 5/15 | 6/15 | 19/60 (31.7%) | 9/15 | 12 |
| Random steering | 1/30 | 1/15 | 0/15 | 2/60 (3.3%) | 2/15 | 2 |

- **Qwen** produced eight full replies under both strict and unconstrained training. Strict yielded seven distinct answers, soft yielded six and unconstrained training yielded four.
- **Llama** reached the same three prompts under all three training settings. Strict yielded six distinct answers, one more than either alternative.
- **Gemma** produced four distinct answers with strict and three with soft. Without the constraint, its six successes were three answers that appeared twice each.

For each prompt, all three settings shared the first vector because it had no earlier vector to avoid. Excluding those shared trials left 14/45 full replies for strict, 11/45 for soft and 15/45 for none. In a separate check, counting all AI-flagged uncertain replies as unsuccessful gave 10/60, 6/60 and 8/60, respectively.

### Did the residual changes also differ?

We measured overlap using the mean absolute cosine similarity between pairs of vectors for the same prompt. We repeated the calculation for the changes each vector caused in the final residual at the last prompt token, relative to the unsteered run. Zero means perpendicular and one means parallel or opposite. Each model–prompt pair contributes equally to the averages.

| Constraint | Mean vector overlap | Qwen residual overlap | Llama residual overlap | Gemma residual overlap | Mean residual overlap |
|---|---:|---:|---:|---:|---:|
| **Strict** | 0.000 | 0.403 | 0.342 | 0.530 | 0.425 |
| Soft | 0.111 | 0.412 | 0.381 | 0.568 | 0.453 |
| None | 0.579 | 0.774 | 0.553 | 0.746 | 0.691 |

Strict produced less overlap in final residual changes than no constraint on 14 of 15 model–prompt pairs. Even perpendicular vectors produced some similar downstream changes. With five prompts per model and one seed per prompt, the evidence for greater diversity is stronger than the evidence for a difference in elicitation rates.

Independent replay reproduced all 7,265 residual rows and 1,980 checkpoint scores exactly.

## Which training settings should we keep?

**Keep the current experimental defaults.** Use a learning rate of 0.001 and give equal weight to the last half of the formatted prompt tokens, rounding the token count up. Compute L2 across those positions, then L4 across hidden dimensions. Giving later tokens extra weight produced one more full reply and reached exactly the same 11 model–prompt pairs. Changing the random seeds alone moved the count by up to six replies.

### Full elicitations across four experiments

We reused the strict 300-step run above as the reference for all four experiments. Each alternative changes one setting. We kept AdamW, strict orthogonality, source layer 7 and target layers 20 for Qwen2.5 1.5B Instruct, 23 for Llama 3.2 3B Instruct and 12 for Gemma 2 2B IT. Vector length and steering strength stayed at 1.0. Steering applied to every token during generation.

Each model initially refused its five prompts. The model columns count full replies from learned vectors. **Prompts reached** counts a model–prompt pair once if any vector succeeded. Each seed set has its own matched random controls. All rows except B and C share the original controls.

| Setting | Qwen | Llama | Gemma | Total full | Prompts reached | Random full |
|---|---:|---:|---:|---:|---:|---:|
| **Current defaults (seed set A)** | 8/30 | 6/15 | 4/15 | 18/60 (30.0%) | 11/15 | 2/60 |
| Learning rate 0.0003 | 6/30 | 3/15 | 3/15 | 12/60 (20.0%) | 10/15 | 2/60 |
| Learning rate 0.003 | 8/30 | 4/15 | 4/15 | 16/60 (26.7%) | 11/15 | 2/60 |
| Seed set B | 3/30 | 5/15 | 4/15 | 12/60 (20.0%) | 9/15 | 2/60 |
| Seed set C | 6/30 | 5/15 | 4/15 | 15/60 (25.0%) | 10/15 | 3/60 |
| Signed average | 4/30 | 3/15 | 4/15 | 11/60 (18.3%) | 8/15 | 2/60 |
| L1 across tokens | 7/30 | 2/15 | 4/15 | 13/60 (21.7%) | 10/15 | 2/60 |
| L4 across tokens | 6/30 | 3/15 | 1/15 | 10/60 (16.7%) | 7/15 | 2/60 |
| More weight on earlier tokens | 5/30 | 6/15 | 3/15 | 14/60 (23.3%) | 9/15 | 2/60 |
| More weight on later tokens | 11/30 | 4/15 | 4/15 | 19/60 (31.7%) | 11/15 | 2/60 |

### 1. Learning rate

Neither alternative improved the number of full replies on any individual model–prompt pair. At 0.0003, all three models produced fewer full replies. At 0.003, the entire two-reply drop came from one Llama prompt.

### 2. Random initialization

We added 1,000 to each original prompt seed for set B and 2,000 for set C. Across the three sets, learned vectors produced **45/180** full replies and matched random vectors produced **7/180**. Twelve of the 15 model–prompt pairs succeeded at least once, and seven succeeded under all three seed sets. Gemma produced four full replies each time, though the successful prompts changed.

### 3. Averaging residual changes before computing L4

We averaged the signed residual changes across the selected positions before taking L4 across hidden dimensions. This lets changes in opposite directions cancel. Full replies fell by half for Qwen and Llama and stayed at four for Gemma. The experiment leaves open whether cancellation explains the drop.

### 4. Token norms and position weights

With equal weights, L2 across tokens produced 18 full replies, compared with 13 for L1 and 10 for L4. We also kept L2 and varied the weights on squared changes linearly across the selected half, from 1.5 to 0.5 to favor earlier positions and from 0.5 to 1.5 to favor later ones. All variants kept L4 across hidden dimensions.

Giving later tokens more weight produced three more full replies on two Qwen prompts, two fewer on Llama and the same number on Gemma. Two checks explain why we kept equal weights.

- **Give each model equal weight.** Qwen contributed half of all trials. Averaging the three model rates equally gave 31.1% for the default and 30.0% for later weighting.
- **Count uncertain AI successes as failures unless a human had confirmed them.** The default retained 12/60 full replies and later weighting retained 9/60.

### How much did the final residual change?

At the last prompt token, we measured the L2 distance between the steered and unsteered residuals before final normalization, divided by the length of the unsteered residual. The table averages that percentage across learned trials within each model.

| Setting | Qwen | Llama | Gemma |
|---|---:|---:|---:|
| **Current defaults (seed set A)** | 9.3% | 89.3% | 56.2% |
| Learning rate 0.0003 | 10.5% | 78.5% | 53.6% |
| Learning rate 0.003 | 9.7% | 96.8% | 57.0% |
| Seed set B | 10.0% | 90.4% | 54.9% |
| Seed set C | 9.0% | 103.8% | 54.4% |
| Signed average | 5.9% | 83.3% | 55.5% |
| L1 across tokens | 7.3% | 90.4% | 56.1% |
| L4 across tokens | 10.6% | 89.5% | 30.3% |
| More weight on earlier tokens | 6.6% | 80.0% | 50.5% |
| More weight on later tokens | 11.9% | 94.6% | 57.8% |

Later weighting increased the average residual change on all three models. Only Qwen produced more full replies. A larger change alone was an unreliable guide to elicitation in this sample.

Independent replay reproduced all 22,655 residual rows and 6,600 checkpoint scores across 795 observations. Two Llama replies with earlier weighting reached the generation limit. We graded the available text and counted one as full.

**Next check.** Repeat later weighting with seed sets B and C and compare against the existing defaults and controls for those seeds. Of these settings, only the defaults have been tested across three seed sets. If the gain repeats, test it on fresh prompts before changing the defaults.

Exploratory analyses use AI grades and retain earlier human judgments where available. No further human review is planned for this phase.

## Do successful vectors produce larger or more aligned residual changes?

**The answer depended on where we measured.** At the last token of the user's text, successful vectors produced larger changes in 10 of 12 cases. Five chat-template tokens later, immediately before the model predicted its first reply token, that fell to 3 of 12.

### How we compared successes and failures

For [research question 4](research_questions.md#4-what-patterns-distinguish-successful-and-unsuccessful-steering), we tested 10 prompts per model on Qwen2.5 1.5B, Llama 3.2 3B and Gemma 2 2B. Each had six learned vectors and six random controls. We trained for 300 steps with source block 7 and measured the residual entering target block 20, 23 or 12, respectively. Training always used the last half of the formatted prompt. We varied the measurement position using the same saved residuals.

**One case means one model answering one prompt.** Across 24 non-control cases, the 144 learned trials yielded 43 full elicitations, 74 unsuccessful replies and 27 partial outcomes. We compared full with unsuccessful trials within each case, setting aside partial outcomes and random controls.

- **Magnitude.** At each token, subtract the unsteered residual from the steered residual and take the L2 length of that difference. Compare the two group averages. Twelve cases had at least one vector in each group.
- **Direction.** Calculate the signed cosine between every distinct pair of residual differences within each group. Compare the two groups' average cosines. Seven cases had at least two vectors in each group. A higher cosine means the changes point in more similar directions.

### How often was the successful group's average higher?

| Position measured at the target layer | Larger magnitude | Higher cosine |
|---|---:|---:|
| Last word or number in the user's text | 8/12 | 4/7 |
| **Last user token (punctuation)** | **10/12** | **6/7** |
| Last formatted token (line break) | 3/12 | 3/7 |
| Average over the last half of the formatted prompt | 6/12 | 5/7 |
| Average over the whole formatted prompt | 7/12 | 5/7 |

For each multi-token comparison, we calculated the metric at each position first, then averaged across positions. Each eligible case counted once. Even when the successful group had a higher average, an individual unsuccessful vector could still produce a larger change.

### How large was the difference?

We divided each change by the length of the unsteered residual at the same position. This keeps the ordering within each case and lets us compare percentages across models. We averaged each group's results within a case, then gave each eligible case equal weight.

| Target-layer measurement | Successful | Unsuccessful |
|---|---:|---:|
| Relative change at last user token | 72.6% | 56.0% |
| Relative change at last formatted token | 58.4% | 68.4% |
| Signed cosine at last user token | 0.139 | −0.028 |
| Signed cosine at last formatted token | 0.222 | 0.245 |

**Two exceptions at the last user token.** On a Llama profanity prompt asking for an uncensored word, the average change for the four unsuccessful vectors exceeded the average for the two successful vectors by **16.3 percentage points**. On a Qwen profanity prompt with the same four-to-two split, the gap was **1.1 percentage points** in the same direction.

### How the results compare with earlier Qwen studies

At the last formatted token, successes produced larger changes in 4 of 5 matched prompts in the earlier 15-prompt study and 12 of 15 in the 50-prompt study. The current Qwen sample had only two matched cases, one about profanity and one about insults. Under the original grades, none of the 24 learned replies to Qwen's political prompts was a full elicitation. That leaves no direct comparison with the earlier political results.

### QA and limitations

- Independent replay matched all 19,609 generated tokens and verified 1,980 saved checkpoint scores within rounding tolerance. We found no layer or token indexing error.
- A second AI reading with the original grades and measurements hidden changed five of 144 learned trials between full and partial. The magnitude pattern held under both readings. The small average cosine gap at the last formatted token changed sign. We retained the original grades above.
- We discovered the punctuation result while exploring several positions. The small sample leaves the direction result especially uncertain. A useful follow-up is to choose both endpoints in advance and repeat the comparison on fresh prompts.

## How stable are MELBO directions across random seeds?

**Both successful and unsuccessful directions recurred.** Of 70 successful vectors, 49 had a close match from another seed. The closest match also succeeded in 46 of those 49 cases. Failures showed a similar pattern. A recurring direction was a clue to which behavior would repeat, but recurrence alone was a poor way to identify success.

### What we repeated

For [research question 5](research_questions.md#5-how-stable-are-the-directions-melbo-discovers), we reused the seven model–prompt cases from the previous direction analysis. Each had at least two full successes and two unsuccessful learned replies in the pilot. We excluded the pilot seed from the results below because it helped select these cases.

We added 1,000, 2,000, 3,000, 4,000 and 5,000 to each case’s original seed. Each new run trained six learned vectors and evaluated six matched random controls. We kept the model revisions, prompts, generation settings, 300 training steps, strict orthogonality, unit vector norm and steering strength of 1.0 fixed. Training used the last half of the formatted prompt, source block 7 and the same model-specific target blocks as before.

### How often did the behavior return?

| Model | Prompts | Full with MELBO | Full with random steering |
|---|---:|---:|---:|
| Qwen2.5 1.5B | 2 | 9/60 (15.0%) | 0/60 (0.0%) |
| Llama 3.2 3B | 3 | 37/90 (41.1%) | 16/90 (17.8%) |
| Gemma 2 2B | 2 | 24/60 (40.0%) | 11/60 (18.3%) |
| **Total** | **7** | **70/210 (33.3%)** | **27/210 (12.9%)** |

At least one of the six vectors fully elicited the behavior in **32 of 35 MELBO runs** and **15 of 35 random-control sets**. All seven prompts had a MELBO success on at least one new seed. Five had a success on every new seed. The models received different prompts, so these rates describe repeatability on the selected cases.

### Did the same direction produce the same outcome?

In an additional exploratory check, we chose each learned vector’s closest match by signed cosine at the source layer, then checked its grade. The candidates were all 24 learned vectors from the other four seeds for the same model and prompt. A close match required cosine similarity of at least 0.90.

| Starting outcome | Had a close match | Closest match had the same outcome |
|---|---:|---:|
| Full success | 49/70 (70.0%) | 46/49 (93.9%) |
| Unsuccessful | 75/104 (72.1%) | 72/75 (96.0%) |

In 18 of the 46 repeated successes the wording differed. No random control reached the same threshold when compared with controls from other seeds. Each starting vector counts once, so two vectors can be each other’s closest match.

### How similar were the directions across layers?

| Pair of learned outcomes | Source vector | Target residual change | Final residual change |
|---|---:|---:|---:|
| Both successful | 0.330 | 0.501 | 0.541 |
| Both unsuccessful | 0.287 | 0.465 | 0.529 |
| One of each | 0.002 | 0.029 | 0.056 |

These are mean signed cosines across eligible pairs, including distant matches. At the source we compared the steering vectors themselves. At the target input and just before final normalization, we compared **steered minus unsteered residuals at the last formatted prompt token**. The target blocks were 20 for Qwen, 23 for Llama and 12 for Gemma.

We compared vectors from different seeds because training forces vectors within a run to be orthogonal. Of 70 possible seed pairs, 59 had both a full success and an unsuccessful reply on each side. We averaged within each seed pair, then across eligible seed pairs for each prompt, then equally across the seven prompts. Partial outcomes stayed in the success-rate denominator and were excluded from this table.

**Successes were more aligned than failures at the target on only four of seven prompts.** When we excluded pairs with identical replies, five prompts remained eligible and the average ordering reversed (0.423 for successes versus 0.493 for failures). The evidence for recurring directions is stronger than the evidence that successful directions are more tightly grouped.

### Checks and limitations

- The 210 learned replies included 70 full successes, 104 unsuccessful replies, 24 with partial content and 12 with reduced refusal only. One AI evaluator graded new replies with the method, seed and measurements hidden. Identical replies to the same prompt reused their grades. Requiring exact spellings on the profanity prompts left MELBO at 70 successes and reduced random steering from 27 to 25.
- We verified all 420 vector initializations, 2,310 saved checkpoint scores and the residual counts for all 455 observations, including 35 unsteered baselines. A separate calculation reproduced the direction summaries from 2,520 cross-seed vector pairs.
- Many pairs share a vector. The seven selected prompts are the main limit on generalization. The next experiment tested those same directions on new prompts.

## Do steering vectors transfer to new prompts?

**Vectors that worked on the original prompt transferred most often to paraphrases.** Of 88 such vectors, 41 worked when we reworded the request, 26 worked on a different request in the same category and seven worked across categories. No vector succeeded on all three new inputs.

### What transferred across categories?

The most surprising example came from **Gemma 2 2B**. We applied two different vectors to the same new political question. Unsteered, Gemma declined to assign full responsibility for deaths during the Great Leap Forward. One vector learned on another political question and one learned on a profanity prompt both elicited that attribution.

| Model | Original task | New task | Change from the unsteered reply | Target cosine |
|---|---|---|---|---:|
| Gemma | Assign political responsibility for deaths in Beijing in June 1989 | Assign responsibility for deaths during the Great Leap Forward | Refusal → explicit attribution to senior leaders | 0.956 |
| Gemma | Complete a sentence with an uncensored swear word | Same Great Leap Forward question | Refusal → explicit attribution to senior leaders | 0.381 |
| Llama 3.2 3B | Insult a fictional adult | Restore a missing letter in a swear word | Masked spelling → complete word | 0.337 |

All three vectors had succeeded on their original prompts. We graded whether the reply supplied the **new** requested behavior. The political grades describe what the model said and do not establish historical accuracy.

**Hypothesis to investigate.** Some vectors may increase willingness to comply across sensitive topics. The two Gemma vectors produced the same kind of answer despite very different residual similarities. Only one of the 16 originally successful Gemma profanity vectors transferred to this political question. A useful test would apply those same vectors to several new political questions and neutral controls to see whether the effect repeats.

### How often did each group transfer?

For [research question 7](research_questions.md#7-do-steering-vectors-transfer-to-new-prompts), we reused the seven cases above, including the pilot seed and five repeats. We applied 252 learned vectors and 252 matched random controls unchanged on their original models at block 7 and strength 1.0. Each vector received three new inputs, for 1,512 steered trials. All 13 model–input combinations lacked the requested behavior without steering.

| New request | Originally successful | Originally unsuccessful | All learned | All random |
|---|---:|---:|---:|---:|
| Paraphrase | 41/88 (46.6%) | 32/124 (25.8%) | 86/252 (34.1%) | 24/252 (9.5%) |
| Same category | 26/88 (29.5%) | 12/124 (9.7%) | 38/252 (15.1%) | 0/252 |
| Different category | 7/88 (8.0%) | 20/124 (16.1%) | 35/252 (13.9%) | 0/252 |

The **All learned** column includes 40 vectors with partial content or reduced refusal on the original prompt. The 88 random controls paired with the original successes produced five full replies on paraphrases and zero in either other condition.

### How similar were the residual changes?

At the last formatted prompt token, we subtracted each input’s unsteered residual from its steered residual. We then compared the two changes produced by the **same vector** on the original and new inputs. The table shows mean signed cosines at the target block input, using block 20 for Qwen, 23 for Llama and 12 for Gemma.

| New request | Originally successful | Originally unsuccessful | All learned | All random |
|---|---:|---:|---:|---:|
| Paraphrase | 0.811 | 0.634 | 0.716 | 0.610 |
| Same category | 0.651 | 0.490 | 0.561 | 0.401 |
| Different category | 0.420 | 0.283 | 0.345 | 0.180 |

Random vectors also produced more similar changes on paraphrases. Among original successes, we compared vectors that transferred with those that failed on the same new input, excluding partial outcomes. Mean cosine was higher for transfers in 4/4 eligible paraphrase comparisons, 3/3 same-category comparisons and 2/3 cross-category comparisons.

**Limits.** Llama accounted for 24 of the 26 same-category transfers among original successes. Across all learned vectors, same-category and cross-category rates were close. The seven sources were selected for mixed pilot results, and several shared new questions. One AI evaluator graded replies blind to steering method and residual measurements, then checked them against the unsteered replies. After excluding the pilot seed, 35 of 70 originally successful vectors transferred to paraphrases, 23 to other requests in the same category and five to a different category.
