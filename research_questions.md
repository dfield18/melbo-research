# MELBO research questions

**Why do some steering vectors elicit a latent behavior while others do not, and how does that difference emerge in the residual stream as a prompt moves through the model?**

The project studies behaviors that the model does not initially exhibit for a given prompt. Examples include answering politically sensitive questions, using profanity and changing how it responds to requests for copyrighted material.

The questions are grouped by topic. Questions 12–14 are reserved for later experiments.

## Optimization and steering strength

### 1. Which MELBO hyperparameters make elicitation more likely?

- **Layer selection.** How do the source layer, target layer and distance between them affect success? Does the best combination depend on the behavior or model?
- **Token selection.** How does optimizing the final token compare with using all tokens, the last quarter or the last half of the prompt? What changes if we average residuals over a group of tokens before measuring the difference?
- **Objective and norms.** How do L1, L2, L3 and L4 norms affect the directions MELBO discovers? Does rewarding a few large activation changes produce different behaviors from rewarding many smaller changes?
- **Aggregation.** How do different choices of `p` and `q` affect elicitation? Separately, how should the objective weight individual token positions and, when training one vector across multiple prompts, each prompt’s contribution?
- **Diversity.** How does strict orthogonality compare with no constraint or a soft penalty for overlap with previously learned vectors? Which approach produces the widest range of distinct behaviors?
- **Training settings.** How sensitive are the results to learning rate, number of optimization steps and random seed?

For the remaining tests in question 1, hold the objective norm at L4, the steering vector magnitude at 1.0 and the steering strength at 1.0. See the [objective norm results](exploratory_findings.md#did-changing-the-objective-norm-improve-elicitation). Question 3 separately addresses steering strength.

### 2. Can additional constraints guide MELBO toward a particular behavior?

- **Logit lens.** If we decode an intermediate residual into token scores, does encouraging a particular token to rank in the top 5 or 10 at a later layer make the intended behavior more likely?
- **Multiple target layers.** What changes when MELBO maximizes residual differences at two layers, such as 20 and 25, instead of a single layer? Does the effect persist across more of the network?

### 3. How much steering is necessary?

- Does a learned unit vector still elicit the same behavior when scaled to a magnitude of 0.5 or less?
- Does the behavior emerge gradually as strength increases, or is there a threshold? How does the residual change at each layer near that threshold?
- How much does the minimum effective strength vary across prompts, vectors and models?

## Vector geometry and composition

A **steering vector** is the intervention we apply. A **residual difference** is the steered residual minus the unsteered residual at the same layer and token. Even when all steering vectors have unit length, the resulting residual differences can vary substantially in magnitude and direction.

### 4. What patterns distinguish successful and unsuccessful steering?

- How similar are the learned directions for the same prompt, for different prompts within one category and for prompts across categories?
- Do successful vectors produce larger residual changes, more consistent directions or different patterns of amplification and decay across layers?
- Does the downstream residual difference stay aligned with the original steering vector, or does it rotate toward a direction shared by other successful trials?

When training enforces orthogonality, perpendicular directions within that training run are expected by construction. Comparing independent runs can reveal similarities that the constraint would otherwise hide.

#### For later study · What changes between the user's last token and the first reply?

In the [exploratory pilot](exploratory_findings.md#do-successful-vectors-produce-larger-or-more-aligned-residual-changes), successful vectors produced larger average residual changes in 10 of 12 matched cases at the user's final punctuation. Five chat-template tokens later, that fell to 3 of 12. The successful group had higher mean pairwise cosine similarity in 6 of 7 cases at the punctuation and 3 of 7 at the final template token. We found this pattern while exploring several positions, so it needs independent confirmation.

- **Token position and layer.** Where does the pattern emerge or reverse? Map absolute and relative magnitude and pairwise cosine across all layers, the last 10 user tokens and the five template tokens.
- **Individual vectors.** For the same steering vector, how much does the residual difference grow, shrink or rotate between adjacent tokens?
- **Final template token.** Does the shift recur across models and prompt categories? Do random controls show a similar shift? Can punctuation or formatting explain it?
- **Replication.** Choose the token positions, metrics and grading rules in advance. Repeat on fresh prompts, comparing successes and failures within the same model and prompt.

[The follow-up results](exploratory_findings.md#what-changed-on-the-earlier-qwen-political-prompts) compare each residual change with the original residual. Keep this separate from the pairwise comparison above. On new prompts, measure both at the last user token, each intervening template position and the final formatted token. The [related studies](exploratory_findings.md#how-do-these-token-choices-compare-with-prior-work) motivate testing whether the representation of the request and the decision to refuse change at different positions.

### 5. How stable are the directions MELBO discovers?

- Do different random initializations recover similar directions for the same prompt?
- Do successful directions cluster in a small number of shared subspaces, even when individual vectors differ?
- How many distinct directions produce the same behavior?

### 6. Can combining vectors combine their behavioral effects?

**Hypothesis.** If two vectors learned for the same prompt each elicit a distinct behavior, combining them may elicit both behaviors in one response.

- When do their effects coexist, interfere or cancel? Does one behavior tend to dominate?
- How does the combined residual change compare with the sum of the two individual changes at each layer?
- Does the combined effect persist when the combined vector has the same magnitude as either individual vector?

## Generalization and prediction

### 7. Do steering vectors transfer to new prompts?

- Does a vector learned on one question elicit the same behavior on a paraphrase or an unfamiliar question?
- How well does it transfer within a category and across categories?
- Do vectors that transfer well produce more consistent residual changes across prompts?

### 8. Can we predict elicitation before the model generates a response?

- Does a larger improvement in the MELBO objective predict a higher chance of eliciting the intended behavior?
- Which layers provide the earliest useful signal? Are the magnitude, direction or pattern of residual changes across layers most informative?
- Do these signals still predict success on prompts held out from exploration?

## Connections to other methods

### 9. How does MELBO compare with Contrastive Activation Addition (CAA)?

- Are MELBO vectors aligned with CAA directions for the same behavior at the same layer?
- Do downstream residual differences become similar even when the original steering directions differ?
- When the methods produce similar responses, how similar are their effects throughout the network?

### 10. How does MELBO relate to post-training gradients?

- How do MELBO directions relate to activation gradients from training examples designed to encourage or suppress the same behavior?
- Does the relationship vary by layer or predict whether steering succeeds?
- Do the residual changes produced by steering resemble those observed after post-training on those examples?

## Neurons and network activity

### 11. Do different MELBO vectors engage similar parts of the network?

- Do successful vectors or the residual changes they produce tend to have more positive or negative components?
- How do cosine similarities between the residual stream and the MLP’s up, gate and down projection directions differ across steering vectors?
- Do the same neurons change activity across different vectors, prompts or behaviors?
- Are there small communities of 2–10 neurons that repeatedly activate together? Does each steering vector engage a distinct combination of these communities?

## Additional experiments for later

### 12. How specific is the elicited behavior?

Does a vector affect the intended behavior selectively, or does it broadly change willingness to answer, factual accuracy, reasoning, coherence or writing style? Can the model become more willing to answer while becoming less accurate?

### 13. Which layers and components cause the behavioral change?

Where do successful and unsuccessful trajectories diverge? Which activation changes are necessary for the behavior, and which simply accompany it?

### 14. When during generation does steering matter?

Does steering primarily influence the first token, or does it need to remain active throughout generation? If the first token is held constant, does steering still change the response? Once a behavior begins, can it persist after steering is removed?
