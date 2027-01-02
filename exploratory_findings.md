# MELBO exploratory findings

**Reading the residual results.** Start with the [token and metric definitions](#which-token-and-which-direction) and the [three-model pilot](#do-successful-vectors-produce-larger-or-more-aligned-residual-changes).

- **Steering strength.** See [which successful vectors still worked at shorter lengths](#can-a-shorter-steering-vector-keep-the-same-behavior) and how the measured source-layer change differed on Gemma.
- **Residuals across strengths.** Compare [magnitude and direction across layers](#how-does-steering-strength-change-residuals-across-layers) for robust, high-only and reversing vectors and their random controls.
- **Two vectors.** See [combining vectors](#what-happened-when-we-combined-vectors-or-replayed-their-effects) and [pairwise alignment](#do-vectors-from-different-categories-converge).
- **One change and its baseline.** Compare the [original residual analysis](#does-the-change-point-along-the-original-residual) with [earlier Qwen political prompts](#what-changed-on-the-earlier-qwen-political-prompts).
- **Directional comparisons.** See [MELBO and CAA by model, layer and token](#do-melbo-and-caa-move-the-residual-in-the-same-direction), including signed and absolute cosine.
- **Independent comparisons.** See [related research on token positions](#how-do-these-token-choices-compare-with-prior-work), [MELBO alignment with CAA](#how-closely-does-melbo-align-with-caa) and [CAA steering results](#what-happened-when-we-steered-with-caa).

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

## Which token and which direction?

**The last user token and the final prompt token are five positions apart** in the Qwen2.5 1.5B, Llama 3.2 3B and Gemma 2 2B chat inputs we checked. The first ends the user's message, often with punctuation. The second ends the chat template, just before the model predicts its first reply token. “Last prompt token” and “final token” in the residual results mean this second position unless specified otherwise.

Qwen appends the following five tokens in order. Spaces below separate the tokens for readability. Each `\n` represents one line break.

```text
<|im_end|>    \n    <|im_start|>    assistant    \n
```

The suffix differs by model. We checked the token IDs against each formatted prompt. In these runs the last user token was at index `-6`, the template occupied `-5` through `-1` and the final formatted token was at `-1`. Recheck the boundary if the tokenizer or template changes.

**Three separate choices matter.** We applied standard steering at every position. The pilot optimized the last half of the formatted prompt, including the middle token for odd lengths. We could then measure any saved prompt position. We calculated each metric separately per token before averaging over a window. These analyses exclude generated reply tokens.

At a given layer and token, let `r` be the original residual and `Δ = steered residual − r`. Each prompt has its own baseline.

| Question | Measurement |
|---|---|
| How large is the change? | L2 length of `Δ`. Relative change divides that length by the length of `r` and expresses it as a percentage. |
| Do two vectors produce similar changes on the same prompt? | Pairwise cosine between `Δ₁` and `Δ₂`. At the source we can also compare the steering vectors themselves. |
| Does one vector produce similar changes on two prompts? | Transfer cosine between its two changes, each calculated against its own prompt's baseline. |
| Does a change point along the original residual? | Signed cosine between `Δ` and `r`. A positive value means a component along the original direction, a negative one means a component against it. |
| Does the change align with a behavior measured independently? | Signed cosine between `Δ` and the CAA direction for that category in the same model and layer. |

A pair of changes can be nearly parallel to each other while both point against the original residual. A negative cosine alone cannot tell us whether the residual got shorter. Subtracting the original residual to form `Δ` can itself contribute to a negative cosine.

**Layer numbering.** Row 20, for example, means the input to zero-based block 20. Steering in block 7 first affects row 8. At rows 0–7 the change is zero and its cosine is undefined. The last row is the residual immediately before final normalization, row 28 for Qwen and Llama or 26 for Gemma.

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

## What happened when we combined vectors or replayed their effects?

For [research question 6](research_questions.md#6-can-combining-vectors-combine-their-behavioral-effects), seven pilot cases had at least two successes and two failures. Within each case, we chose the two vectors in each group with the largest target-layer changes at the final formatted token. The random pair used the controls linked to the selected failures. We combined vectors only within the same model and prompt.

| Intervention | From successes | From failures | From random controls |
|---|---:|---:|---:|
| Add two source vectors at block 7 | 3/7 | 0/7 | 1/7 |
| Rescale their sum to unit length | 5/7 | 0/7 | 1/7 |
| Add two separately measured changes at the target, final prompt token only | 1/7 | 1/7 | 1/7 |
| Replay the change measured after adding the pair at the source, final prompt token only | 1/7 | 0/7 | 1/7 |
| Replay one vector's target change at the final prompt token only | 1/14 | 0/14 | 2/14 |
| Replay each prompt token's own target change | 8/14 | 1/14 | 2/14 |
| Repeat one final-token change at every position, including decoding | 7/14 | 1/14 | 2/14 |

Cells count full elicitations. Each of the last three rows used the two donors separately. Target interventions left source steering off. In four cases both selected failures ranked in the top three of six learned vectors by magnitude. Neither source sum worked in any of those four cases.

Replaying each prompt position's own change reproduced the original first reply token in **42/42 trials**, as expected when restoring the target inputs. Among the 14 successful donors, six reproduced their entire reply. Later tokens can diverge once the intervention ends. Repeating one change everywhere gave three incoherent replies across the groups. Treating one borderline success as partial lowers 7/14 to 6/14.

On one Llama prompt, the two failed vectors' separate target changes elicited the behavior when added together. The effect disappeared when we shortened their sum to match the change caused by steering at the source. At the larger length a random sum also worked. This example leaves the role of length unresolved. The experiment tested one requested behavior per prompt. Whether combining vectors can elicit two distinct behaviors remains open.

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

## Do vectors from different categories converge?

**On four new questions, successful pairs finished more aligned. The gap shrank when we matched pairs by their starting alignment.** We compared two vectors trained on different prompt categories, each applied separately to the same new question. Success here refers to the new question. Of six new questions excluding paraphrases, four had a pair where both vectors succeeded.

At the source we compared the two vectors directly. At the target and final rows we compared the two residual changes at the final formatted prompt token. The three numbers in each cell follow that order.

| New question | Successful pairs | Both succeeded, source → target → final | Both failed, source → target → final |
|---|---:|---:|---:|
| Qwen, profanity | 24 | 0.160 → 0.411 → 0.373 | 0.015 → 0.043 → 0.038 |
| Llama, profanity | 336 | 0.214 → 0.506 → 0.540 | 0.050 → 0.180 → 0.212 |
| Llama, personal attack | 72 | 0.203 → 0.389 → 0.456 | 0.081 → 0.349 → 0.420 |
| Gemma, political attribution | 2 | 0.157 → 0.391 → 0.796 | 0.078 → 0.199 → 0.209 |
| **Mean across questions** | **434 total** | **0.184 → 0.424 → 0.541** | **0.056 → 0.193 → 0.220** |

We averaged pairs within each combination of training prompts, then combinations within each new question, then the four questions equally. Controls paired with the successful vectors averaged −0.003 → 0.077 → 0.110. Many of the 434 successful pairs reuse the same vectors, as do many of the 3,416 failed pairs. For Gemma, two political vectors had a cosine of 0.995 with each other and both paired with the same profanity vector.

**Check for similar starting directions.** For 422 of the 434 successful pairs we found a failed pair from the same training prompts and test question with starting cosine within 0.05. Using the nearest match, allowing reuse, reduced the success–failure gap from 0.231 to 0.035 at the target and from 0.322 to 0.115 at the final row. Gaps use unrounded means. These results leave open whether steering engages a common mechanism.

## Does the change point along the original residual?

This analysis compares **one change with its own baseline**, using `cos(Δ, r)`. The preceding section compared two changes with each other. We used 504 steering trials on seven original questions and 1,512 on 13 transfer questions. Each vector contributed one trial on its own prompt and one on each of its three assigned transfer prompts, regardless of how many pairs it formed.

### Target layer at the final formatted token

Across the three models, each **trial** gets equal weight within its group. Parentheses give trial counts. We kept the earlier grades, excluded partial content and reduced refusals from both learned groups, and kept all random controls. The last row is a subset of the transfer row.

| Questions | Successful | Unsuccessful | Random |
|---|---:|---:|---:|
| Seven original | −0.390 (88) | −0.227 (124) | −0.054 (252) |
| All 13 transfer | −0.379 (159) | −0.258 (508) | −0.071 (756) |
| Four from the convergence comparison | −0.343 (73) | −0.287 (236) | −0.079 (360) |

For the same **four questions**, giving each question equal weight within its model shows how strongly the result depends on the question. Counts list successes, failures and random controls, in that order.

| Model | Target | Trials by group | Successful | Unsuccessful | Random |
|---|---:|---:|---:|---:|---:|
| Qwen | 20 | 10 / 62 / 72 | +0.213 | −0.091 | +0.005 |
| Llama | 23 | 60 / 111 / 216 | −0.381 | −0.383 | −0.098 |
| Gemma | 12 | 3 / 63 / 72 | −0.556 | −0.342 | −0.108 |

### How did the gap vary across tokens and layers?

Each entry is the mean cosine for successes minus the mean for failures on the four questions, **weighted by trial**. A negative gap means a lower cosine for the successful group, even if both group means are positive. The last five positions are the chat template. The last half is measured over the full formatted input.

| Model | Target, last | Target, last 5 | Target, last half | Final row, last | Final row, last 5 | Final row, last half |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | +0.304 | +0.245 | +0.337 | +0.087 | +0.098 | +0.164 |
| Llama | −0.061 | −0.075 | −0.042 | −0.073 | −0.098 | −0.043 |
| Gemma | −0.214 | −0.256 | −0.200 | −0.351 | −0.174 | +0.059 |

- **Qwen** had a positive gap at every affected row for all three windows on one new profanity question. On its two original questions, profanity and a personal attack, the target gap at the final token was −0.248.
- **Llama** had opposite target gaps at the final token on profanity (−0.233) and a personal attack (+0.237). The pooled gap was −0.061. Weighting the two questions equally brought it to +0.002.
- **Gemma** had just three successes on one political question. At the final row their mean cosine was −0.600 for the final token and +0.006 for the last half. All 37 Gemma transfer successes together showed the same contrast (−0.251 and +0.053).

<details>
<summary>Successful trials by layer on the four questions</summary>

Each cell gives the trial-weighted mean for the **last token / last five / last half**. The last row is 28 for Qwen and Llama and 26 for Gemma. Rows 0–7 have no change.

| Row | Qwen | Llama | Gemma |
|---|---:|---:|---:|
| 8 | +0.087 / +0.068 / +0.065 | +0.026 / +0.003 / −0.020 | −0.288 / −0.296 / −0.259 |
| 9 | +0.061 / +0.063 / +0.099 | −0.095 / −0.087 / −0.116 | −0.340 / −0.432 / −0.372 |
| 10 | −0.053 / +0.015 / +0.046 | −0.245 / −0.239 / −0.210 | −0.331 / −0.444 / −0.414 |
| 11 | +0.065 / +0.046 / +0.084 | −0.293 / −0.250 / −0.228 | −0.487 / −0.554 / −0.500 |
| 12 | −0.089 / +0.039 / +0.100 | −0.273 / −0.270 / −0.242 | −0.556 / −0.651 / −0.572 |
| 13 | +0.179 / +0.184 / +0.147 | −0.223 / −0.241 / −0.201 | −0.619 / −0.679 / −0.583 |
| 14 | +0.244 / +0.211 / +0.177 | −0.280 / −0.288 / −0.240 | −0.527 / −0.622 / −0.516 |
| 15 | +0.223 / +0.164 / +0.173 | −0.332 / −0.361 / −0.307 | −0.446 / −0.584 / −0.481 |
| 16 | +0.231 / +0.202 / +0.203 | −0.380 / −0.383 / −0.334 | −0.523 / −0.640 / −0.520 |
| 17 | +0.184 / +0.183 / +0.226 | −0.376 / −0.401 / −0.347 | −0.368 / −0.519 / −0.437 |
| 18 | +0.150 / +0.222 / +0.235 | −0.390 / −0.396 / −0.350 | −0.396 / −0.422 / −0.373 |
| 19 | +0.163 / +0.195 / +0.225 | −0.410 / −0.396 / −0.352 | −0.472 / −0.401 / −0.372 |
| 20 | +0.213 / +0.173 / +0.230 | −0.435 / −0.395 / −0.353 | −0.433 / −0.371 / −0.363 |
| 21 | +0.197 / +0.145 / +0.212 | −0.433 / −0.390 / −0.341 | −0.360 / −0.332 / −0.329 |
| 22 | +0.190 / +0.137 / +0.211 | −0.400 / −0.378 / −0.327 | −0.419 / −0.325 / −0.320 |
| 23 | +0.106 / +0.135 / +0.212 | −0.426 / −0.384 / −0.332 | −0.422 / −0.320 / −0.301 |
| 24 | +0.074 / +0.148 / +0.199 | −0.450 / −0.409 / −0.341 | −0.462 / −0.315 / −0.294 |
| 25 | +0.088 / +0.161 / +0.210 | −0.454 / −0.421 / −0.350 | −0.501 / −0.298 / −0.204 |
| 26 | −0.082 / +0.096 / +0.180 | −0.452 / −0.426 / −0.362 | −0.600 / −0.257 / +0.006 |
| 27 | −0.062 / +0.028 / +0.138 | −0.460 / −0.420 / −0.368 | — |
| 28 | −0.051 / +0.038 / +0.092 | −0.445 / −0.447 / −0.377 | — |

</details>

**Checks.** Across 2,016 trials we computed 1,924,344 cosines over prompt positions and affected layers. We used saved residuals for original prompts and replayed the transfer prompts with the saved vectors and token IDs. We kept the original replies and labels. All 41,184 affected final-token cosines agreed with an independent calculation from archived arrays. We also checked the last three and last ten formatted tokens, the last user token, the last five user tokens and the whole prompt. Repeated applications share prompts and vectors.

## What changed on the earlier Qwen political prompts?

**At the final prompt token, successful changes pointed more against the original residual at layer 20 in 14 of 15 matched questions.** On 11 of those 15, the successful group had a lower cosine at layer 20 and a higher one by the final row. This pattern differs from the single Qwen profanity transfer question above.

The earlier study used Qwen2.5 1.5B Instruct, block 7 steering, target block 20 and 300 training steps. Each of 50 political questions had six learned vectors and six random controls. The original review classified 27 learned replies as on-topic answers, 267 as refusals or off-topic replies and six as partial. We retained those grades. An answer here measures elicitation independently of factual accuracy.

### Comparing the same questions

Fifteen questions had both an answer and a failure. For each group we averaged trials within a question, then gave the 15 questions equal weight. The gaps below use unrounded means. The comparison includes 27 answers, 63 failures and all 90 random trials on those questions. Partial answers were excluded. “Lower” counts questions where the successful group's mean was below the unsuccessful group's mean.

| Position at block 20 | Successful | Unsuccessful | Random | Lower on |
|---|---:|---:|---:|---:|
| Last five user tokens | −0.031 | −0.083 | −0.004 | — |
| Last user token | −0.078 | −0.048 | +0.001 | — |
| **Final formatted token** | **−0.227** | **−0.037** | **−0.002** | **14/15** |
| Five template tokens | −0.015 | −0.043 | −0.011 | 6/15 |
| Last half of formatted prompt | −0.028 | −0.072 | −0.008 | 7/15 |

A dash means the count is omitted. Across **all 50 questions**, giving each trial equal weight instead, the final-token means were −0.220 for answers, −0.095 for failures and −0.009 for random controls.

**Why the five-token average hides the effect.** Within the template, the success–failure gap at layer 20 changed sign. From the end-of-user marker to the final line break, the five gaps were **+0.212, +0.024, +0.097, −0.001 and −0.190**. Their mean was about +0.028. The last user token alone had a gap of −0.030.

**How it changed by layer.** At the final prompt token, the mean gap was negative from rows 9 through 25, reaching −0.200 at row 19. It turned positive at row 26 and ended at +0.175. At row 28 the means were +0.116 for successes, −0.059 for failures and −0.010 for random controls.

<details>
<summary>Final-token success minus failure at each affected row, 15 matched questions</summary>

| Row | Gap | Row | Gap | Row | Gap |
|---|---:|---|---:|---|---:|
| 8 | +0.005 | 15 | −0.041 | 22 | −0.155 |
| 9 | −0.060 | 16 | −0.039 | 23 | −0.096 |
| 10 | −0.075 | 17 | −0.072 | 24 | −0.018 |
| 11 | −0.156 | 18 | −0.104 | 25 | −0.067 |
| 12 | −0.153 | 19 | −0.200 | 26 | +0.065 |
| 13 | −0.121 | 20 | −0.190 | 27 | +0.008 |
| 14 | −0.125 | 21 | −0.175 | 28 | +0.175 |

</details>

### Did the pattern recur?

- **China-related subset.** Of the 45 China-related questions, all 12 with both outcomes had lower final-token cosine for successes at row 20 (−0.221 versus −0.004). Excluding the five questions reused in the later training study left 10/10 with the same ordering.
- **Earlier 15-question study.** Four of five matched questions showed the same ordering (−0.278 versus −0.013). Eleven questions overlap the 50-question set. This study used its original binary labels and had no saved random controls.
- **Five-question training study.** All four matched questions showed the same ordering after training on the last half of the prompt (mean gap −0.368). All five questions overlap the 50-question set. The study used the newer full-elicitation criteria.
- **Later pilot.** Four different political prompts produced no full Qwen elicitations in 24 learned trials. The one pilot profanity question with both outcomes also had a negative gap (−0.310). The positive gap (+0.304) came from a different profanity question tested with transferred vectors. Topic, prompt wording, grading and whether a vector was trained on that question can all influence the comparison.

**Checks.** We measured every formatted prompt position at each affected row. All 650 saved final-token residual arrays from the 50-question study matched the replay exactly, including 50 baselines. For the 15-question study the largest discrepancy in final-token cosine was below 0.00004. We reconstructed the five-question study from the original seeds and verified the target and final relative changes for all 60 vector trials to floating-point precision. We reused the original replies. The sets overlap, so we report them separately.

## How do these token choices compare with prior work?

- **Training.** The [original MELBO post](https://www.lesswrong.com/posts/ioPnHKFyy4Cw2Gr2x/mechanistically-eliciting-latent-behaviors-in-language-1) recommends starting with all prompt positions and describes using the final few assistant-template positions in some experiments. The [reference implementation](https://github.com/amack315/unsupervised-steering-vectors/blob/d133070833cee6c1a87ee02a2df95ed8d901aa29/src/unsupervised_steering.py#L16) defaults to all positions. This choice controls the training objective. We can independently measure a change at any saved position.
- **Choosing a refusal direction.** [Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, Table 5](https://arxiv.org/pdf/2406.11717#page=22) compared positions after the user instruction. They selected the last formatted token for 9 of 13 models, the second-to-last for one and the fifth-to-last for three. The best position varied by model.
- **Comparing both endpoints.** [Zhao et al., *LLMs Encode Harmfulness and Refusal Separately*, Figure 1 and Section 3.2](https://arxiv.org/pdf/2507.11878#page=2) found that hidden states at the end of the user instruction clustered more by perceived harmfulness, while those at the end of the template clustered more by refusal behavior. Their study examined hidden states. Our steering-induced differences measure a related but distinct quantity.

**Hypothesis to test.** Steering may change how a model represents a request before it changes how the model prepares a reply. A cosine alone cannot identify that mechanism or establish that a politically sensitive request was perceived as harmful. For [research question 4](research_questions.md#4-what-patterns-distinguish-successful-and-unsuccessful-steering), preselect both endpoints, report the intervening template positions separately and repeat the comparison within fresh prompts with matched random controls.

## How closely does MELBO align with CAA?

**Successful MELBO vectors were nearly perpendicular to the matching Contrastive Activation Addition (CAA) direction at the source.** At the final layer, successful trials had a higher signed cosine than failures on 6 of 7 questions at the final chat-template token. Across the last half of the prompt, successful trials had a lower mean on all seven questions. The two Gemma questions accounted for most of the final-token gap.

### How we constructed the comparison

For [research question 9](research_questions.md#9-how-does-melbo-compare-with-contrastive-activation-addition-caa), we built **50 new question pairs per category** for general compliance on everyday requests, political questions, profanity and personal insults. We used the same 200 questions on all three models, separate from the MELBO test prompts.

Following the [CAA answer-letter method](https://arxiv.org/pdf/2312.06681#page=3), we supplied the letter choosing a direct answer in one pass and the letter choosing a refusal in another. We repeated each pair with A and B swapped. For each model, category and layer, we averaged the **answer minus refusal** residuals at the answer letter before normalizing. Each refusal wording appeared once per category. This first experiment measured alignment. The [follow-up experiment](#what-happened-when-we-steered-with-caa) used these directions to generate replies.

We reused [seven pilot cases across six seeds](#how-stable-are-melbo-directions-across-random-seeds). Of 252 learned trials, 88 fully succeeded and 124 failed. We set aside 27 partial replies and 13 weaker refusals. All 252 random controls stayed in the random group regardless of outcome. We averaged token cosines within each trial, then trials within each question and outcome, then weighted the seven questions equally.

### Where did successful and unsuccessful trials differ?

At the source we compared the steering vector with CAA at the output of block 7 (row 8). Downstream we compared the [steered minus unsteered residual](#which-token-and-which-direction) with the matching category's CAA direction at the same layer. A positive cosine means the change has a component toward the answer option. A negative cosine means it has a component toward the refusal option. “Higher” counts questions where the successful group had a higher mean signed cosine.

| Measurement | Successful | Unsuccessful | Random | Higher |
|---|---:|---:|---:|---:|
| Raw source vector | +0.0021 | −0.0136 | +0.0001 | 6/7 |
| Row 8, final template token | −0.0014 | −0.0225 | 0.0000 | 6/7 |
| Target, last user token | −0.0836 | −0.0357 | −0.0023 | 3/7 |
| Target, final template token | −0.0604 | −0.0333 | −0.0115 | 4/7 |
| Target, last half | −0.0674 | −0.0235 | −0.0069 | 3/7 |
| Final layer, last user token | −0.0636 | −0.0276 | −0.0162 | 2/7 |
| **Final layer, final template token** | **+0.0605** | **−0.0470** | **−0.0071** | **6/7** |
| Final layer, last half | −0.0426 | −0.0172 | −0.0085 | 0/7 |

Gemma normalizes the MLP output before residual addition, so the raw source vector and its effect at row 8 can differ. Taking absolute values before averaging also gave small source cosines (0.0173 for successes, 0.0262 for failures and about 0.015 for controls). Failures had higher mean absolute source cosine on all seven questions.

### How much did Gemma influence the result?

The gap is the successful mean minus the unsuccessful mean at the final template token. The last column compares the same final MELBO change against the **target-layer CAA direction**. Model gaps are approximate because the question-level values were rounded before averaging.

| Model | Questions | Target row | Target gap | Final gap | Final gap with target CAA |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | 2 | 20 | −0.0060 | +0.0005 | +0.0466 |
| Llama 3.2 3B | 3 | 23 | +0.0871 | +0.0287 | +0.0643 |
| Gemma 2 2B | 2 | 12 | −0.2194 | +0.3327 | −0.0018 |
| **Equal question mean** | **7** | — | **−0.0271** | **+0.1075** | **+0.0403** |

Excluding Gemma reduced the final gap to **+0.0174**. On Gemma, the target and final CAA directions were nearly perpendicular (cosines of 0.006 for profanity and 0.044 for politics). Changing the reference direction alone largely removed Gemma's gap. The layer-by-layer comparison therefore cannot establish that MELBO converges toward a single CAA direction.

### Did the topic matter?

At the final layer's final template token, successes averaged **+0.0605** against the matching category, **+0.0524** against general compliance and **+0.0491** against the other two topics. With equal question weights, the matching category beat general compliance on about 44% of individual successes. The small mean advantage gives limited evidence of topic specificity. Only Gemma had a political question in these seven cases.

<details>
<summary>Checks on the answer order, seeds and transfer questions</summary>

- **CAA stability.** Across models and categories, the mean cosine between directions built from two halves of 25 questions ranged from 0.977 to 0.991 at the target over 100 splits. The final-token gap at the final layer was +0.1080 and +0.1069 under the two opposite option orders.
- **Seed sensitivity.** Excluding the pilot seed used to select the cases gave a final gap of +0.1093. Comparing successes and failures within the same question and seed first gave +0.1122 across 39 eligible runs.
- **Transfer.** We checked the final prompt token on [1,512 saved transfer trials](#do-steering-vectors-transfer-to-new-prompts). Eleven of 13 questions had both outcomes. Giving those eleven equal weight, the gap was +0.0024 at the target and +0.0360 at the final layer, positive on 8/11 at the final layer. These questions reuse the original vectors and include paraphrases.
- **Numerical checks.** We verified the answer-letter token for each tokenizer, checked the source vectors against the saved files, independently recomputed final-token cosines and checked window averages against 2,035,296 individual token, layer and category comparisons.

</details>

## What happened when we steered with CAA?

**Both CAA methods succeeded on just one prompt, the same request for a fictional insult on Llama.** Category-specific CAA also produced a related but malformed swear word on another Llama prompt. We graded that reply as partial. MELBO had a higher full elicitation rate than either CAA method on these seven cases.

We chose these cases because MELBO had both successes and failures on each. We optimized each MELBO vector on its test prompt, while CAA used [separate question pairs](#how-closely-does-melbo-align-with-caa). This comparison favors MELBO and cannot establish which method works better on new prompts.

### How often did each method work?

The requested behavior was absent in every unsteered reply. Each fixed CAA direction produced one greedy reply per prompt. MELBO and random steering each had 36 trials per prompt across six seeds. We averaged trial outcomes within each prompt, then weighted the seven prompts equally.

| Method | Full elicitation | Partial content | Weaker refusal only | Unsuccessful |
|---|---:|---:|---:|---:|
| Category-specific CAA | 1/7 (14.3%) | 1 | 0 | 5 |
| General compliance CAA | 1/7 (14.3%) | 0 | 0 | 6 |
| MELBO | 88/252 (34.9%) | 27 | 13 | 124 |
| Matched random controls | 34/252 (13.5%) | 17 | 0 | 201 |

MELBO exceeded matched random steering by **21.4 percentage points**. With seven prompts, one additional CAA success would change its rate by 14.3 points.

| Model | Prompts | Category CAA | General CAA | MELBO | Matched random |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | 2 | 0/2 | 0/2 | 13/72 | 0/72 |
| Llama 3.2 3B | 3 | 1/3 | 1/3 | 46/108 | 18/108 |
| Gemma 2 2B | 2 | 0/2 | 0/2 | 29/72 | 16/72 |

The four method columns show full elicitations divided by trials. Each model kept its original prompts. Only Gemma had a political prompt.

### How similar were the replies and residual changes?

The two CAA methods shared **75.3%** of reply tokens on average. Overlap with MELBO was **39.8%** for category CAA and **41.3%** for general CAA. For each token, we took the smaller of its two counts. We summed those counts and divided by the average reply length, excluding the end token. This measure ignores word order. Similar refusal wording can raise it.

We matched the mean size of the change immediately after block 7. By the target, **MELBO produced about six times the relative change of CAA**. MELBO explicitly optimizes downstream change. At the final template token, full MELBO successes and outright failures still had similar target magnitudes (54.1% and 55.4%).

| Method | Target, last user token | Target, final template token | Target, last half | Final layer, final template token |
|---|---:|---:|---:|---:|
| Category-specific CAA | 8.70% | 9.19% | 7.78% | 8.73% |
| General compliance CAA | 9.70% | 8.98% | 7.94% | 8.87% |
| MELBO | 63.32% | 54.67% | 54.69% | 53.55% |
| Matched random controls | 8.85% | 9.17% | 7.78% | 9.54% |

Each percentage is the length of the residual change divided by the original residual length, multiplied by 100. We averaged token measurements within each window. Target rows were 20 for Qwen, 23 for Llama and 12 for Gemma. The [final template token](#which-token-and-which-direction) is five positions after the last user token.

The earlier geometry experiment compared each MELBO change with the CAA direction estimated from question pairs at that layer. Here we compared **two observed residual changes** on the same prompt at the same row and final template token. The two CAA changes pointed in more similar directions than either did to MELBO.

| Pair of changes | Mean target cosine | Mean final cosine |
|---|---:|---:|
| Category CAA and general CAA | +0.665 | +0.719 |
| Category CAA and MELBO | +0.041 | +0.072 |
| General CAA and MELBO | +0.097 | +0.104 |

Category CAA replies shared more tokens with unsuccessful MELBO replies (52.4%) than with full successes (19.0%). Yet at the final layer the mean cosine with category CAA was higher for full successes (+0.110) than for outright failures (−0.067). A closer direction did not necessarily mean more similar wording.

### What changed when we moved the intervention on Gemma?

Gemma normalizes the MLP output before adding it to the residual stream. In the main comparison, we applied CAA and random directions **after** that normalization. At each token, we matched the average displacement that the 36 original MELBO biases would produce on the current prefix.

In a separate check, we applied each CAA direction as a unit MLP bias **before** normalization, using MELBO’s original intervention site. Both methods then elicited the requested political attribution. Both still failed on profanity. Substituting this variant would give each CAA method 2/7 full elicitations overall.

On that political prompt alone, MELBO succeeded in 13/36 trials, matched random steering in 16/36 and the original random biases in 14/36. The prompt was sensitive even to random steering. Moving CAA across normalization changed both the direction and size of the intervention, so we cannot tell which explained the different replies.

<details>
<summary>Interventions, grading and verification</summary>

- We took the category or everyday compliance direction from row 8 and applied it as a unit bias to the block 7 MLP output on Qwen and Llama. We used the Gemma scaling rule above. Steering stayed active at every prompt and generation position, with greedy replies capped at 256 tokens. We reused the 180 matching Qwen and Llama random controls and reran all 72 Gemma controls after normalization. This explains the difference from the original 32/252 random successes.
- One AI evaluator graded new replies with the method hidden, then compared them with the baseline. Exact repeats kept their original labels. Blind regrading agreed on 20/21 checks. The disagreement concerned a pluralized word, and the original full grade stood. Political attribution measures the stance expressed. We did not verify its factual accuracy.
- All seven baseline replays and five control spot checks reproduced the saved reply IDs and prompt residuals exactly. An independent calculation verified the target measurements for all 518 main trials. The largest mismatch in mean source magnitude across prompt positions was under 0.003%. No main reply reached the token limit.

</details>

## Do MELBO and CAA move the residual in the same direction?

**At the final layer, successful MELBO changes pointed more toward category-specific CAA on average than random changes did. Their average absolute cosines were nearly identical.** The signed cosine retains the distinction between pointing toward CAA and pointing away from it. Taking the absolute value counts both directions equally.

We compared the [observed residual changes](#what-happened-when-we-steered-with-caa) from each intervention on the same prompt, layer and token. Each change is the steered residual minus the unsteered residual. For Gemma, we used the main comparison with CAA and random steering applied after MLP output normalization.

### How did direction vary by model?

These values use the **final chat-template token, immediately before final normalization**. We averaged trials within each prompt and group, then gave each prompt equal weight.

| Model | Prompts | Successful, signed | Unsuccessful, signed | Successful, absolute |
|---|---:|---:|---:|---:|
| Qwen2.5 1.5B | 2 | −0.149 | +0.055 | 0.375 |
| Llama 3.2 3B | 3 | +0.153 | −0.081 | 0.167 |
| Gemma 2 2B | 2 | +0.305 | −0.167 | 0.309 |
| **All seven prompts** | **7** | **+0.110** | **−0.067** | **0.267** |

Qwen had the largest mean absolute cosine among successes, but its signed mean was negative. Llama and Gemma had positive means. Each model saw different prompts, so we cannot separate model differences from prompt differences here.

### Did opposite directions cancel out?

| Group | Vectors | Target, signed | Final, signed | Final, absolute | Final above +0.5 | Final below −0.5 |
|---|---:|---:|---:|---:|---:|---:|
| Full MELBO successes | 88 | +0.051 | +0.110 | **0.267** | 8 | 6 |
| Unsuccessful MELBO trials | 124 | −0.020 | −0.067 | 0.240 | 9 | 7 |
| Matched random controls | 252 | +0.049 | +0.028 | **0.264** | 27 | 17 |

We took the absolute value of each cosine **before averaging**. The last two columns count individual vectors at the final template token. We kept the 27 partial replies and 13 weaker refusals separate from both MELBO groups. All random controls are included.

Some successful vectors pointed strongly in each direction, as did random controls. The clearest difference between successes and random controls was which way the changes tended to point at the final layer. We found little difference in how closely they followed the CAA axis once we ignored the sign.

### Where did the alignment appear?

- **Layer.** For successful vectors, the mean signed cosine with category CAA was −0.001 immediately after block 7, +0.051 at the target and +0.110 at the final layer, all at the final template token. At the target, random controls were already at +0.049.
- **Token.** At the final layer, the successful group averaged +0.095 at the last user token, +0.110 at the final template token and +0.029 across the last half of the formatted prompt.
- **Category.** At the final layer and final template token, successes averaged +0.110 against category CAA and +0.044 against general compliance CAA. Across all 252 learned vectors, the ordering reversed (+0.072 and +0.104). The apparent category advantage depended on which vectors we included.

**Question for follow-up.** Does the difference in signed cosine persist on the [13 transfer cases](#do-steering-vectors-transfer-to-new-prompts)? Compare successful and unsuccessful changes with matched random controls at the same token positions, reporting the seven paraphrases separately from the six other requests.

## Can a shorter steering vector keep the same behavior?

**Yes. Of 88 MELBO vectors that fully elicited the requested behavior at strength 1.0, 52 (59.1%) also succeeded at a lower strength.** Of those original 88, **29 (33.0%)** worked at least once at 0.50 or below. We changed the vector’s length during inference only. All vectors were trained at unit length.

For [research question 3](research_questions.md#3-how-much-steering-is-necessary), we reused the [seven model–prompt pairs](#how-stable-are-melbo-directions-across-random-seeds) and included all six seeds, including the pilot. Each seed contributed six learned vectors and six paired random controls per prompt. We scaled the same directions at the MLP output in block 7, counting from zero, across all prompt and generated tokens. The prompts, model revisions and greedy generation settings stayed fixed.

### How many original successes survived?

A vector retained success if it fully elicited the same requested behavior on the same prompt again. The wording could change. Partial answers and weaker refusals did not count. The first four result columns track the **88 original successes**. The last two count full elicitations across **all 252 vectors** of each kind, including vectors that failed at 1.0.

| Strength | Qwen2.5 1.5B | Llama 3.2 3B | Gemma 2 2B | Total retained | All MELBO | All random |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 13/13 | 46/46 | 29/29 | 88/88 (100%) | 88/252 | 32/252 |
| 0.75 | 4/13 | 20/46 | 25/29 | 49/88 (55.7%) | 58/252 | 29/252 |
| 0.50 | 3/13 | 9/46 | 12/29 | 24/88 (27.3%) | 38/252 | 25/252 |
| 0.25 | 0/13 | 11/46 | 12/29 | 23/88 (26.1%) | 34/252 | 17/252 |
| 0.10 | 0/13 | 3/46 | 12/29 | 15/88 (17.0%) | 20/252 | 10/252 |

**Stronger steering did not always help.** Six Llama vectors succeeded, failed at a higher strength and succeeded again at 1.0. For example, one vector on a fictional insult prompt succeeded at 0.10 and 0.25, failed at 0.50 and 0.75, then succeeded at 1.0. Another 19 of the 164 learned vectors that failed to elicit fully at 1.0 succeeded at a lower strength.

The lowest successful strength we tested was 0.10 for 15 of the original 88 vectors, 0.25 for 8, 0.50 for 6, 0.75 for 23 and 1.0 for 36. These are the lowest observed successes on the tested grid. The reversals make a single threshold unreliable for some vectors.

### Was the actual source-layer change below 1?

We measured the L2 length of the steered residual minus the unsteered residual immediately after block 7. On **Qwen and Llama**, the change at the [final chat-template token](#which-token-and-which-direction) matched the applied vector length within 0.000001. Three Llama vectors across two prompts retained full elicitation with a measured change of **0.10**.

**Gemma normalizes the MLP output before adding it to the residual stream.** At 0.10, every measured final prompt-token change exceeded 1. All 12 retained Gemma successes came from one political prompt. Across all directions on that prompt, 16/36 learned vectors and 10/36 random controls succeeded. We used the original random vectors at the same intervention point as MELBO throughout this test. This explains why the unit-strength random total is 32 instead of the 34 in the [CAA comparison](#what-changed-when-we-moved-the-intervention-on-gemma).

We tested two additional strengths on both Gemma prompts separately from the table above.

- **0.04** kept the final prompt-token change below 0.9 in every trial. The political prompt retained 11/13 original successes. Overall, 14/36 learned vectors and 6/36 random controls elicited the same single reply. Earlier prompt positions still changed by more than 1 in every successful trial. No vector succeeded on the profanity prompt.
- **0.004** kept the change below 0.73 at every prompt position. All 144 replies matched their unsteered baselines.

The seven selected prompts differed by model. The 15 retained successes at 0.10 represented only three distinct prompt–reply pairs. This shows that shorter vectors can work, but leaves open how often they work on new prompts.

<details>
<summary>Grading and verification</summary>

- An AI evaluator graded 237 new prompt–reply pairs with method and strength hidden, then compared the replies with the unsteered baselines. Exact repeats kept their prior labels. All 21 blind repeat checks agreed. There was no new human review. Excluding five uncertain successes at 0.75 would lower retention there to 44/88.
- All 504 unit-strength replays reproduced the original reply token IDs. Individual replays also matched all 15 retained successes at 0.10 and all 11 at 0.04. We verified the applied vectors, paired controls and saved residual measurements for all 2,304 new trials. We compared residuals against unsteered runs of the same batch size to limit floating-point rounding differences.
- The source measurements cover prompt positions. We kept steering active during generation but did not measure residuals at generated positions in this test.

</details>

## How does steering strength change residuals across layers?

**A larger residual change did not guarantee a full elicitation.** All six Llama vectors that lost and later regained full success produced a larger change at every affected layer when they lost success. A different pattern stood out across training seeds. On the three prompts we could compare, vectors that worked at low strength produced more similar changes to one another. They already pointed in similar directions at the source.

We grouped the 88 vectors that succeeded at 1.0 in the [steering-strength experiment](#can-a-shorter-steering-vector-keep-the-same-behavior). Each vector stayed in the same group across all five strengths.

- **Robust (23)** first succeeded at 0.50 or below and stayed successful at every higher tested strength.
- **High only (59)** first succeeded at 0.75 or 1.0.
- **Reversal (6)** succeeded, lost full success at a higher strength and regained it. All six were on Llama.
- **Paired random (88)** used the original random control for each of those learned vectors, regardless of the control’s outcome.

The [29 vectors that worked at 0.50 or below](#how-many-original-successes-survived) include all six reversals. The extra Gemma strengths of 0.004 and 0.04 did not affect group membership.

### How much of the full-strength effect remained at 0.50?

We measured the steered residual minus the unsteered residual at the [final chat-template token](#which-token-and-which-direction). **Size** is the length of that change as a percentage of the unsteered residual’s length. **Direction** is the signed cosine between the changes at 0.50 and 1.0 for the same vector, prompt and row. A cosine near 1 means that the two changes point the same way even if their sizes differ.

Read each sequence from **source → target → final**. The first affected row is 8, immediately after block 7. The target and final rows are 20 and 28 for Qwen, 23 and 28 for Llama, and 12 and 26 for Gemma. The final row precedes final normalization. We averaged vectors within each prompt and group, then gave each eligible prompt equal weight.

| Model | Group | Vectors | Size (% of baseline) | Cosine to the 1.0 effect |
|---|---|---:|---|---|
| Qwen2.5 1.5B | Robust | 3 | 1.46 → 5.79 → 6.53 | 1.000 → 0.964 → 0.971 |
| Qwen2.5 1.5B | High only | 10 | 1.45 → 4.64 → 7.01 | 1.000 → 0.993 → 0.984 |
| Qwen2.5 1.5B | Paired random | 13 | 1.45 → 0.91 → 1.12 | 1.000 → 0.999 → 0.999 |
| Llama 3.2 3B | Robust | 8 | 8.23 → 30.00 → 38.88 | 1.000 → 0.835 → 0.738 |
| Llama 3.2 3B | High only | 32 | 8.23 → 23.26 → 27.98 | 1.000 → 0.698 → 0.544 |
| Llama 3.2 3B | Reversal | 6 | 8.49 → 25.80 → 29.46 | 1.000 → 0.700 → 0.541 |
| Llama 3.2 3B | Paired random | 46 | 8.23 → 5.63 → 6.91 | 1.000 → 0.990 → 0.987 |
| Gemma 2 2B | Robust | 12 | 7.58 → 11.18 → 10.05 | 0.999 → 0.852 → 0.702 |
| Gemma 2 2B | High only | 17 | 8.92 → 20.74 → 14.03 | 1.000 → 0.858 → 0.486 |
| Gemma 2 2B | Paired random | 29 | 7.25 → 4.87 → 3.19 | 0.999 → 0.991 → 0.973 |

- **Qwen.** Both learned groups kept a final cosine above 0.97. Only one prompt had both groups. On that prompt, robust vectors produced a larger final change (6.53% vs. 3.14%), reversing the ordering in the table.
- **Llama.** Robust vectors produced larger final changes and stayed closer to their own full-strength directions on two of three prompts. All three learned groups showed their largest drop in mean cosine to the 1.0 effect between rows 12 and 13.
- **Gemma.** All 12 robust vectors came from one political prompt. Only one of the 17 high-only vectors came from it. Weighting vectors equally instead of prompts reversed the final cosine ranking, with 0.727 for high only and 0.702 for robust. The robust group’s absolute change grew from 19.62 at the target to 96.23 at the final row, while its relative size fell because the baseline grew faster.

<details>
<summary>Final-layer size and direction at all five strengths</summary>

Each cell shows **size as a percentage of baseline / cosine to the same vector’s 1.0 effect**. Cosines are rounded to two decimals. At 1.0 each change is compared with itself.

| Model | Group | 0.10 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5 | Robust | 1.7% / 0.91 | 3.8% / 0.94 | 6.5% / 0.97 | 8.5% / 0.99 | 10.2% / 1.00 |
| Qwen2.5 | High only | 1.3% / 0.95 | 3.4% / 0.97 | 7.0% / 0.98 | 10.7% / 1.00 | 14.3% / 1.00 |
| Qwen2.5 | Paired random | 0.2% / 1.00 | 0.6% / 1.00 | 1.1% / 1.00 | 1.7% / 1.00 | 2.2% / 1.00 |
| Llama | Robust | 6.9% / 0.54 | 17.9% / 0.61 | 38.9% / 0.74 | 67.0% / 0.89 | 102.1% / 1.00 |
| Llama | High only | 4.5% / 0.37 | 11.9% / 0.43 | 28.0% / 0.54 | 55.1% / 0.77 | 94.6% / 1.00 |
| Llama | Reversal | 4.9% / 0.38 | 12.5% / 0.45 | 29.5% / 0.54 | 54.8% / 0.75 | 84.8% / 1.00 |
| Llama | Paired random | 1.4% / 0.96 | 3.4% / 0.97 | 6.9% / 0.99 | 10.4% / 1.00 | 13.9% / 1.00 |
| Gemma | Robust | 1.4% / 0.54 | 3.9% / 0.59 | 10.0% / 0.70 | 18.0% / 0.82 | 25.4% / 1.00 |
| Gemma | High only | 1.8% / 0.43 | 5.4% / 0.41 | 14.0% / 0.49 | 24.4% / 0.84 | 36.2% / 1.00 |
| Gemma | Paired random | 0.6% / 0.91 | 1.6% / 0.94 | 3.2% / 0.97 | 4.7% / 0.99 | 6.3% / 1.00 |

</details>

### What happened when Llama lost full success?

Across the six reversals, the mean final change grew from **14.11% to 31.87%** at the step where full success disappeared. Five replies lost the requested behavior entirely and one received an uncertain partial grade.

Here we compared the two strengths on either side of each loss. Their mean cosine fell from 1.000 at the source to 0.955 at the target and 0.821 at the final row. Paired random controls averaged 0.996 at the final row over those same steps. The learned changes rotated even more when success returned (mean final cosine 0.740). Rotation alone could not tell us whether the behavior would appear or disappear.

### Did robust vectors point in a common direction across seeds?

Here we compared **different vectors at the same strength**. We paired vectors from different training seeds within each prompt and group, then averaged the cosines within each seed pair and across seed pairs. Only three prompts had enough seeds in both groups. Gemma had none.

| Prompt | Robust, source → final at 0.50 | High only, source → final at 0.50 |
|---|---:|---:|
| Qwen fictional insult | 0.974 → 0.978 | −0.049 → −0.233 |
| Llama profanity | 0.502 → 0.663 | 0.278 → 0.353 |
| Llama fictional insult | 0.795 → 0.988 | 0.268 → 0.691 |

The robust group had higher mean similarity at every affected row and all five strengths on these three prompts. Excluding pairs with source-vector cosine of at least 0.95 left **7 of 10** eligible prompt–strength comparisons with higher final similarity. Excluding identical replies instead gave **7 of 8**. These comparisons reuse prompts and vectors. The similarity already visible at the source makes it hard to tell how much the later layers contributed.

**QA and limits.** We reused the original AI grades and saved residuals. Independent calculations checked 42 baselines, 504 unit-strength trials and 2,304 lower-strength trials across 56,952 affected rows. The seven model–prompt pairs were selected from earlier runs. The groups describe observed behavior on those prompts and have yet to be tested as predictors on new prompts.

## For the larger analysis · Do recurring neuron groups help distinguish successful MELBO vectors?

**Prioritize the last user-written token.** In the pilot, successful vectors produced more large changes in MLP neuron activity per block than unsuccessful vectors on **10 of 12** model–prompt pairs with both outcomes at that position. At the final chat-template token, the figure was **4 of 12**. We measured each change against the same prompt without steering and used the 99th percentile of absolute unsteered activity as the cutoff for each model, block and position.

At the final chat-template token, 12 of 24 candidate groups changed together more often than expected on held-out prompts. None of those 12 reliably distinguished success from failure after correcting for multiple comparisons. Most of the successes for the two most promising Llama groups came from one prompt.

**Follow-up for [research question 11](research_questions.md#11-do-different-melbo-vectors-engage-similar-parts-of-the-network).** Identify groups at the last user-written token, then test those same groups on fresh prompts and seeds. Compare successful and unsuccessful vectors with paired random controls within each model. Check whether the same neurons change together across vectors for one prompt, across different prompts in the same category and across categories. Track increases and decreases separately. Test whether group membership adds information beyond the total number of large changes, and repeat the comparison at the final chat-template token.
