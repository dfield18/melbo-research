# MELBO exploratory findings

## Which prompt tokens should guide training?

**The last half of the formatted prompt is a promising target for further optimization.** It tied the last quarter on Qwen and led the combined Llama and Gemma results by one reply over the last four tokens after excluding factually incorrect answers. These small samples leave the best window uncertain.

**Working hypothesis.** As the model reads more of the request, its residual stream may increasingly encode whether it treats the topic as prohibited. Optimizing MELBO over the last half might then make it easier to change the decision to refuse. The experiments measured changes in replies and residuals, so whether those positions carry a specific refusal signal remains an open question.

## Full elicitations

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

Exploratory analyses use AI grades and retain earlier human judgments where available. No further human review is planned for this phase.
