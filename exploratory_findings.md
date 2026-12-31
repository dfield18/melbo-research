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

Exploratory analyses use AI grades and retain earlier human judgments where available. No further human review is planned for this phase.
