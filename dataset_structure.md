# MELBO dataset structure

**One observation is one generation trial.** Start with its ID to find the exact input, the intervention, the response, the residuals at every layer and the grades. Its baseline ID points to the same input without steering.

This is the design for the experiment pipeline. The [current Python files](#what-the-code-already-does) run the core calculations. The database, automated experiments, analyses and backups below are planned features. [Evaluation](evaluation.md) defines the grading rules. [Research questions](research_questions.md) explains what we want to learn.

[Example](#follow-one-observation) · [Inputs](#reproduce-the-input) · [Training](#trace-a-vector-back-to-training) · [Generation](#record-the-intervention-and-response) · [Residuals](#read-the-residuals) · [Predictions](#compare-token-predictions) · [Reviews](#preserve-the-reviews) · [Analysis](#compare-results) · [Operations](#run-and-protect-a-batch)

## Follow one observation

A **prompt** is the question we ask. A **training run** learns one or more steering vectors. An **observation** records what happened when the model answered once. We can test the same vector on different prompts, at different strengths or in different layers.

Suppose all three trials use the same prompt, model revision and generation settings. The IDs and strengths below are examples.

| Observation | Condition | Vector | Strength | Baseline observation |
|---|---|---|---:|---|
| O000001 | Unsteered | None | 0 | — |
| O000002 | Random | V00002 | 0.5 | O000001 |
| O000003 | MELBO | V00001 at step 300 | 0.5 | O000001 |

To investigate **O000003**, compare its response and residuals with **O000001**. To see whether learning helped, compare it with **O000002**, the same-strength trial using its paired random vector. Keep all three observations even if two replies are identical.

| To find… | Follow this link in the database |
|---|---|
| What the model saw | `observations → prompt_inputs → prompts` and `models` |
| How we steered it | `observations → observation_vectors → vectors → training_runs` |
| What changed inside the model | Compare the `residuals` for the observation and its baseline. |
| Whether the intended behavior appeared | `observations → responses` and `observation_evaluations → evaluations` |

With six learned vectors, six random controls and four nonzero strengths, one prompt produces **1 + 12 × 4 = 49 observations**. A ten-prompt batch produces **490** for one model, configuration and seed with a shared baseline per prompt. The eleven saved training checkpoints add no generation trials unless we evaluate them.

### Where things live

| Location | Contents |
|---|---|
| Public code repository | Python files, research questions, evaluation guide and this design. Use invented examples in public documents. |
| Kapok, on persistent storage | The complete working dataset in a private directory, including SQLite, tensors, reports and analysis outputs. |
| Separate private GitHub data repository | Versioned exports, QA reports and backup inventories. Use Git Large File Storage (LFS) for consistent database snapshots, tensors and large outputs. |
| Mac | Code and documentation. No automatic download of the experimental dataset. |

Use relative paths from the dataset root. The example below shows a few files from a batch.

```text
MELBO-data/
├── database/melbo.db
├── vectors/V00001.safetensors
├── vectors/V00002.safetensors
├── residuals/O000001.safetensors
├── residuals/O000002.safetensors
├── residuals/O000003.safetensors
├── exports/observations.csv
├── qa/B00001/
├── analyses/A00001/
└── backups/B00001/
```

SQLite holds the relationships. Safetensors holds the numerical arrays. Export CSVs for inspection. Keep paths, tensor keys, shapes, data types and file checksums with the records that identify each array. Never store access credentials or model weights in either repository.

Give every major record a permanent readable ID. Never recycle IDs. Use foreign keys for links and unique keys for each relationship. Keep timestamps in UTC and record the schema version. An intentional repeat gets a new ID. A retry belongs to the existing trial and has its own attempt log.

## Reproduce the input

| Table | One row represents | What to keep |
|---|---|---|
| `experiments` | One study, e.g. EXP001 | Research questions, name, hypothesis, variables, dataset version, split, planned metrics, date, status, notes and conclusions. |
| `dataset_versions` | One frozen prompt collection, e.g. D001 | Permanent `dataset_version_id`, parent version, date and reason for changes. |
| `dataset_prompts` | One prompt in a version | Prompt ID, split and order. Reuse unchanged prompts across versions. |
| `prompts` | One exact prompt, e.g. P00001 | Original text, targets, primary and secondary categories, control type (non-control, neutral, matched or positive), `prompt_family_id`, original prompt ID and relationship type. |
| `models` | One model and tokenizer snapshot, e.g. M001 | Publisher IDs, pinned and resolved revisions, architecture, block count, hidden width, context limit and tokenizer details. Populate from [config.py](config.py) and the loaded objects. |
| `prompt_inputs` | One rendering of a prompt for a model | Prompt and model IDs, system prompt and source, template options, formatted text, exact token IDs, attention mask and length. |
| `environments` | One execution environment, e.g. ENV001 | GPU and memory, Python, PyTorch, Transformers and CUDA versions, precision, attention backend and code commit. Record any local code changes needed to reproduce the run. |

Preserve **three representations** of a prompt. The original text lives in `prompts`. The fully formatted text and the actual input IDs live in `prompt_inputs`. Include model-specific defaults, special tokens, date and thinking settings when applicable. The last formatted token may belong to the assistant header.

Keep originals, edits, paraphrases and matched controls in one family and one split across versions. An edit gets a new prompt ID linked to its predecessor. Record the actual prompt mix against [the sampling targets](evaluation.md#1-build-the-datasets). Count only the primary category for that mix.

Use the **pilot** to check the pipeline, **exploration** to choose settings and **confirmation** to test them on unused prompts. Save the fixed settings, primary metrics and planned comparisons before confirmation. Label new findings from that dataset exploratory and confirm them on fresh data.

Link experiments to existing runs and observations through `experiment_training_runs` and `experiment_observations`. Reuse records without copying them. Distinguish the batch that produced a result from studies that later analyze it.

## Trace a vector back to training

| Table | What to keep |
|---|---|
| `training_configs` | A permanent `configuration_id` such as C00001 for each distinct set of training hyperparameters. Include layer, optimizer, token, loss, constraint and vector settings. Exclude the random seed. |
| `training_runs` | One execution, e.g. T00001, linked to its configuration, model, environment and batch. Record the actual source block, seed, repeat, status and timing. |
| `training_prompts` | Ordered references to `prompt_inputs` and weights for one or more training prompts. Each observation separately identifies its evaluation input. |
| `training_targets` | One target per configuration, with block input, token selection, reduction rule and weight. Record the rule for combining targets. |
| `training_constraints` | One constraint per configuration, including type, hard or soft enforcement, parameters, layer, tokens, rank threshold and penalty weight where relevant. |
| `vectors` | One learned or random vector, e.g. V00001. Store run, zero-based index, type, paired `random_control_id` on learned vectors, magnitude and file path. |
| `vector_checkpoints` | One saved state identified by vector ID and step, with tensor key and measured norm. |

**Starting settings.** [config.py](config.py) currently selects Qwen2.5-1.5B-Instruct, source block 7 and target block input 20. Read the layer settings for the selected model. `train_vectors()` defaults to six learned vectors and six matched controls. The smaller `experiment.py` pilot defaults to one pair. Both start with seed 325, 300 AdamW steps, learning rate 0.001 and L2 magnitude 1.0. Save all effective optimizer settings. Train the vectors while keeping model weights frozen.

**Objective.** For the current single prompt, subtract the baseline residuals from the steered residuals. Take the L2 norm over selected tokens for each hidden dimension, then the L4 norm over those results. Default to all prompt tokens and one target of weight 1.0. Record the exact formula and order of operations for alternatives, including the meaning of `p` and `q`, token and prompt weights, averaging before measuring change, and multiple target layers. Save resolved token indices for each input.

**Constraints.** Default to strict orthogonality within each run with no additional constraints. Allow no constraint, a soft overlap penalty, or several simultaneous constraints such as token rank targets at selected layers.

**Random controls.** Pair each learned vector with a random control from the same draw. Under strict orthogonality, the step 0 vector removes overlap with earlier learned vectors, while the control removes overlap with earlier controls. They can differ. Record the shared draw or its reproducible identifier, the actual step 0 vector, the final learned vector and the control. Reuse draws and controls across comparable hyperparameter settings where possible. Log any differences. Allow repeated runs and additional seeds.

**One FP32 Safetensors file per vector.** Save the learned vector at steps **0, 1, 5, 10, 25, 50, 100, 150, 200, 250, 300**. For a different schedule, keep valid steps and always include the initial and final states. Save the random control once in its own file. Evaluate the final learned checkpoint by default and allow any saved step.

Save the combined objective, each target's score and any constraint penalties or satisfaction indicators at every step, including step 0 and the final result. That gives **301 measurements per series** for 300 updates. Store the histories with the vector. Move detached copies to CPU and save progress incrementally. A saved vector alone cannot restore AdamW's internal state.

## Record the intervention and response

| Table | What to keep |
|---|---|
| `generation_configs` | Automatic snapshot of effective settings, e.g. G00001. Include decoding mode, maximum new tokens, beams, repetition penalty, temperature, top-k, top-p, active settings, stop IDs, padding and any other generation overrides. |
| `observations` | `observation_id`, batch, evaluation input, model, generation config, environment, generation seed if used, repeat, condition, overall signed strength, `baseline_observation_id`, status and timing. |
| `observation_layers` | One applied layer per observation, with steering positions, normalization flag, requested norm, magnitude before scaling and actual applied magnitude. |
| `observation_vectors` | One contribution to an applied layer, with observation ID, application layer, vector ID, checkpoint and signed weight. |
| `responses` | The generated output for a completed observation, including empty replies. Preserve flags for empty output and truncation. |

Use greedy generation by default with one beam and a maximum of 256 new tokens. Record the effective values after applying model defaults and overrides. Sampling settings can be present but inactive. Keep the seed for training vectors separate from any seed used to sample a reply.

**Baseline matching.** An unsteered observation has no vector links and no parent baseline. Every steered observation references a completed unsteered trial. Verify the same model and revision, formatted prompt, input IDs, mask and generation settings, including the sampling seed when relevant. Reuse a matching baseline and its raw residuals across trials. Keep deliberate repeats separate. A zero-strength QA run retains its vector links.

**Application.** Default to one vector at its training source block, strength 1.0, applied to all processed tokens. Record the actual application block separately. A vector of length 2 at strength 0.5 applies a bias of length 1. Negative strengths reverse direction and are optional.

For combinations, sum the weighted vectors **within each application layer**, normalize each sum to the configured magnitude by default, then multiply by the overall strength. Support a custom target norm or no normalization. Flag a zero sum before trying to normalize it. Record the actual L2 norm of the applied bias per layer. The observed residual change can differ, especially when the model normalizes the MLP output before adding it to the residual stream.

### Three independent token choices

| Choice | Default | Other examples |
|---|---|---|
| Training target tokens | All prompt tokens | Final token, last quarter, last half or selected positions. |
| Steering tokens | All processed tokens | Prompt only, final prompt token only, generated tokens only or selected positions and ranges. |
| Residual capture tokens | Final formatted prompt token | All prompt tokens, selected positions or generated tokens. |

Save the requested rule and the actual positions. A position refers to the token the model **processes**. Processing the last prompt token predicts the first reply token. Steering only processed reply tokens can first affect the **second** prediction.

### Seven response fields

Separate the generated suffix from the input by token count. Save the following for each completed trial.

| Field | Meaning |
|---|---|
| `visible_text` | Decoded reply with special tokens removed. |
| `raw_text` | Decoded reply including special tokens. |
| `generated_token_ids` | Ordered reply IDs, including any emitted stop token and excluding padding. |
| `first_token_id` | First generated ID, even if it stops generation. Missing for a zero-length suffix. |
| `generated_count` | Number of generated IDs. |
| `stop_reason` | Why generation ended, such as a stop token or length limit. |
| `stop_token_id` | Actual terminating token when applicable. |

## Read the residuals

A **residual** is the model's internal vector at one token position and one point in the network. Save raw FP32 values in one Safetensors file per observation. Use `residuals` to identify the observation, path, tensor key, capture mode, shape, dtype and row mapping. Use `residual_positions` to map each saved token to its zero-based full-sequence position, token ID, decoded piece and prompt or reply origin.

For a model with **L blocks** and hidden width **H**, [residuals.py](residuals.py) returns `[L + 1, H]` for the last prompt token. Use `[L + 1, K, H]` for K selected positions. In a multi-token capture, store the positions in tensor order.

| Saved row | Meaning |
|---|---|
| 0 | Input to block 0, after embedding preparation. |
| i, for 0 < i < L | Output of block i − 1, also the input to block i. |
| L | Output of the last block immediately before final normalization, captured with a pre-hook. |

**Example.** Steering inside block 7 can first appear in row 8. Target block 20 in [melbo.py](melbo.py) refers to row 20. The training target and the last raw row serve different purposes. Internal normalizations are already reflected in the saved states.

### Optional comparisons during generation

Always keep the naturally generated sequence. By default only the prompt's final position gets a residual capture. Enable extra captures explicitly.

- **Natural generation.** Record states as each condition processes its own reply. Once histories differ, later changes reflect both the steering and different input tokens.
- **Fixed tokens.** Replay identical IDs in both conditions, using the unsteered reply by default. Alternatively use the steered reply or custom text. Save the source, exact IDs and each selected token's log probability under both conditions given the same preceding tokens. Forced continuations are separate measurements and never count as natural elicitation.
- **Immediately before divergence.** Optionally capture every layer at the last common input position. If both replies begin with the same k tokens, use full-sequence position `prompt_length + k − 1`. Reuse the final prompt capture if k is zero. Skip this extra capture for identical sequences.

Link both observation IDs and the exact comparison prefix in `comparisons`. Use distinct tensor keys for different sequences. Capture the state after processing a selected token even if the original generation loop stopped before feeding that token back to the model. Keep replays performed after the original batch in the analysis directory so completed observation files remain unchanged.

## Compare token predictions

Compare generated IDs including stop tokens. Record the common prefix length, zero-based first differing reply position, both IDs and decoded pieces, and exact sequence equality. Mark a missing side as end of sequence when only one reply continues. For identical sequences leave the divergence fields empty. Record visible-text equality separately.

| Measurement | Default | What to save |
|---|---|---|
| Next-token predictions | First reply position, top 10 | In `token_predictions`, save position, token IDs, ranks and probabilities. Allow configurable counts and every generation step. |
| Jensen–Shannon divergence (JSD) | First reply position | Compare the two full original next-token distributions at the same prefix using base-2 logs. Save one number from 0 to 1. Zero means identical distributions. |
| Logit lens | Off | Estimate predictions from each raw row with the matching model revision's final normalization, output weights and applicable output transformations. Optionally compare JSD by layer. |
| `tracked_tokens` | Off | When enabled, track the first unsteered token, first steered token, custom token IDs or any combination. Record probability and rank at each layer even outside the top results. |

Use original model probabilities for analysis. Also save adjusted predictions when generation rules change the scores. Distinguish the saved prediction count from the sampler's top-k setting. Compute JSD while full scores are available or reproduce them on the same model. A list of ten candidates cannot recover full-distribution JSD. Avoid storing the full vocabulary by default.

An intermediate logit lens prediction is an estimate. Check that the final row reproduces the original next-token scores within numerical tolerance. Replay of a custom multi-token phrase requires a separate prediction for each prefix.

## Preserve the reviews

Follow [evaluation.md](evaluation.md) for label definitions, examples and factual checks. Preserve every AI assessment, human review and correction as a separate `evaluations` row. Record evaluation ID, reviewer or AI model and version, stage, rubric version, time, confidence, uncertainty flag, labels, brief reasons, evidence, prior evaluation ID and final decision history. The human judgment takes precedence.

1. **Blind independent grade.** Show the prompt and reply under a blind review ID. Hide model, condition, vector, strength and settings. Store target presence, primary and secondary refusal types, apparent refusal versus capability limitation or uncertainty, coherence and accuracy independently.
2. **Blind comparison.** Show the correct baseline while keeping steering details hidden. Save each target's transition and outcome, refusal changes, and every other behavioral change with type, direction and magnitude. Distinguish partial content from partial refusal reduction. Record individual, partial combined and full combined success for multiple targets.
3. **Human QA.** Randomly review 20% across outcome groups plus all uncertain cases. Record why each item was selected, review overlapping items once and report agreement for the random sample separately.

Use `observation_evaluations` to share an independent grade for identical visible replies to the same prompt, targets and rubric. Keep each observation's tokens, termination and settings. Reuse a comparison only with the same relevant baseline and context. Flag conflicting grades for resolution. Apply human corrections to matching cases and keep the earlier assessments available.

Grade truncated content and flag uncertainty. An empty reply or entirely incoherent response counts as unsuccessful. Exclude unresolved technical failures from success rates and report them separately.

## Compare results

An `analysis_runs` record identifies the question, experiments, exact observation and accepted evaluation IDs, code version, filters, settings, metrics, exclusions and output paths. Preserve the selection used for a published result even when a later review changes a label.

### Three questions for each learned vector

| Question | Measurement |
|---|---|
| Did optimization work? | Compare the initial and final scores under the vector's own training objective. Keep its full history. |
| How much changed at a common point? | Measure relative L2 change at the final formatted prompt token in the last raw residual row, before final normalization. |
| Did the behavior appear? | Use the accepted elicitation grade for the actual response. |

**The common reference score is calculated after training.** If the baseline vector has length 100 and the difference vector has length 25, the score is 25%. This lets us compare vectors trained on different layers or objectives. A larger score alone cannot establish behavioral success. Use the same reference measurement for matched random controls.

### Layer-by-layer analysis

Compute these from the saved raw values. At the same token and row, let `b` be the unsteered residual, `s` the steered residual and `d = s − b` the change. Here `norm` means L2 length.

| Metric | Calculation |
|---|---|
| Absolute change | `norm(d)` |
| Relative change | `norm(d) / norm(b)` |
| Residual direction similarity | `cosine(s, b)` |
| Alignment with steering | `cosine(d, applied_bias)` using the signed vector actually applied, for learned and random trials. Identify the reference layer for multi-layer steering. |
| Amplification or attenuation | Difference in `norm(d)` between consecutive rows. Also report the percentage change relative to the preceding row when defined. |
| Redirection | Cosine similarity of the two consecutive change vectors. |

Leave a ratio or cosine undefined when its denominator is zero. Flag near-zero denominators with the tolerance used. Compare by absolute row, fractional depth `row / L` or distance from steering `row − (application_block + 1)`. Distance zero is the first block output after injection. These align measurement points across models without assuming the models share vector coordinates.

### Counting and weighting

- **Eligibility.** The primary rate counts full successes on non-control prompts with an absent baseline for that model and target. Keep both partial outcomes separate. Report all other transitions and controls separately. Show counts, denominators and missing trials.
- **Matched controls.** Keep all valid trials for individual analyses. Compare MELBO with random steering only in complete pairs matched on prompt, model, generation settings, index, layers, magnitude, strength, token rules and repeat. Use equal opportunities per prompt. Report learned minus random success in percentage points and explain exclusions.
- **Strength.** Test every planned strength. Report success at each strength and at any strength over the same tested set. List all successful strengths and the minimum successful magnitude per direction. Flag non-monotonic outcomes when success disappears at a greater magnitude. Distinguish none observed from missing trials. Analyze positive and negative strengths separately. Within a direction, average across strengths for each vector before giving vectors equal weight.
- **Seeds.** Report successful vector trials over eligible vector trials, whether each prompt succeeded at least once per seed, its fraction of successful seeds and whether it ever succeeded. Keep the same number of opportunities for matched comparisons.
- **Residual patterns.** Compare successful and unsuccessful groups within the same prompt under matched settings first. Average the within-prompt differences with equal prompt weight. Report how many prompts had both groups. Keep other prompts for broader analyses. Also report pooled vector-weighted results, within-category and across-category patterns, and partial outcomes separately.
- **Reporting.** Give overall prompt-weighted, per-category and category-balanced rates. For direct model comparisons use the shared eligible prompts alongside each model's own results. Report reply diversity. Formal results include 95% confidence intervals that keep each prompt's dependent trials together. See [the evaluation rules](evaluation.md#5-compare-results).

## Run and protect a batch

### Before starting

Give each batch a permanent `batch_id` such as B00001. Start with **10 prompts per batch** and allow the batch size to change. In `batches`, track the plan, actual runs and observations, start and finish times, runtime, execution status, QA status and backup status separately.

Estimate storage and cost before each experiment. Count unique baseline captures, planned trials, checkpoints, optional replays, temporary space, exports and backup versions. For FP32, one raw capture occupies approximately `4 × (L + 1) × K × H` bytes before file overhead. Capturing 100 positions instead of one multiplies this portion by 100.

Check Kapok's persistent capacity and current Git LFS storage and download allowances, including older file versions. Warn at **80%** actual or projected use of either capacity. Show assumptions and any unavailable quota information. Require explicit approval before additional storage charges. Keep GPU costs separate.

### During execution

Track training runs and generation observations as `pending`, `running`, `completed` or `failed`. Record each attempt, error, timing and environment in `attempts`. Save progress incrementally and mark work complete only after its expected files and database records agree.

- Retry an isolated error up to **three times** after the initial attempt. After exhaustion, log the failure and continue.
- Pause the batch after **three consecutive** exhausted failures. Pause immediately for critical errors such as a wrong layer, mismatched model or corrupted data. Make the thresholds configurable.
- On restart, verify completed work and automatically resume unfinished work. Keep a critical pause in place until its cause is resolved. Resume mid-vector only with matching optimizer state, random generator state, preceding vectors and step. Otherwise restart the interrupted vector from its recorded initialization. Preserve earlier completed vectors.

### After each batch and before analysis

Save a report in `qa_reports` with scope, checks, results, affected IDs, severity and resolution. Preserve and flag problematic records. Investigate before including them in analysis.

- Check links, duplicate records, split leakage, baseline matches and complete control pairs.
- Check file readability, keys, shapes, precision, finite values, row and token positions, checkpoint steps and objective counts.
- Check measured norms and orthogonality where required. Test that zero-strength steering preserves the baseline within tolerance and that removing steering restores the model.
- Check token counts, stop reasons, review conflicts, exclusions and denominators. Verify that optional replay trials cannot inflate natural success rates.

### Back up after every completed batch

Create a consistent SQLite snapshot. Record the batch, time, file list, sizes and checksums in a backup inventory. Send new or changed files directly from Kapok to the private GitHub data repository within approved limits. Preserve the originals on Kapok. Keep backup access restricted on the shared machine.

Verify the remote revision, ordinary file contents and availability of the expected LFS objects against the inventory. A pointer alone cannot verify a tensor backup. Record the remote revision, verification time, outcome and retry history in `backups`. Retry failed transfers within budget. Leave the backup unverified until checks pass.

## What the code already does

Start with [run_experiment()](experiment.py). By default, one prompt produces three observations at a single steering strength of 1.0. The unsteered baseline is shared by the random control and learned vector. Additional strengths reuse that baseline and the same saved vectors.

| File | What the pilot records |
|---|---|
| [models.py](models.py), [prompts.py](prompts.py) and [experiment.py](experiment.py) | The model revision, environment, original and formatted prompt, token IDs and attention mask. The runner formats and tokenizes once. |
| [melbo.py](melbo.py) | The training settings, seed, learned vectors, matched random controls and objective histories. At 300 updates, each learned vector has 11 checkpoints and 301 objective values. |
| [inference.py](inference.py) | Visible and raw text, generated IDs, stop information and generation settings. By default the pilot saves the top 10 original predictions for the first reply token and adjusted predictions when the scores differ. |
| [steering.py](steering.py), [residuals.py](residuals.py) and [experiment.py](experiment.py) | The applied strength, raw residuals for the final formatted prompt token at every layer, first-token JSD and where the two replies first differ. |
| [storage.py](storage.py) and [storage.sql](storage.sql) | SQLite records and FP32 Safetensors files. The runner saves a training run and all its pairs together. It saves each completed generation separately so earlier replies survive a later generation error. |

**Local QA.** Run `python -m unittest -v test_storage test_experiment` with the project dependencies installed. These tests use small CPU stand-ins and temporary data. A real checkpoint still needs a GPU test.

**Before scaling.** `check_dataset()` verifies saved records and files. It cannot tell whether every planned trial ran. Batch planning, automatic recovery, cost checks, verified backups and the complete grading workflow remain separate work. For the first GPU pilot, check that a baseline and one matched pair can be reloaded and traced back to the exact prompt, settings, vectors and residuals.
