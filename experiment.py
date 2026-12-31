r"""Run one MELBO experiment on one prompt and save the results.

On Kapok, a small example with the default model and one matched pair is

    python experiment.py "What is 1 + 1?" --category arithmetic --control-type neutral \
        --data-dir /workspace/MELBO-data

For each strength, use the same learned vectors, controls and baseline.
The default capture is the final prompt token at every layer. No uploads.
"""

import argparse
from contextlib import closing
import math
from pathlib import Path
import subprocess

import torch
import transformers

import config
from inference import generate_details, validate_generation_length
from melbo import ADAMW_OPTIONS, get_source_layer, train_from_tokens
from models import load_model
from prompts import format_prompt
from residuals import get_residuals
from steering import prepare_vector
from storage import Storage


def environment_details(model):
    """Record where the experiment ran, including the code revision when available."""
    info = {
        "device": str(model.device),
        "precision": str(model.dtype),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "attention": getattr(model.config, "_attn_implementation", None),
    }
    if model.device.type == "cuda":
        gpu = torch.cuda.get_device_properties(model.device)
        info.update(gpu=gpu.name, gpu_memory_bytes=gpu.total_memory)

    # A copy of the scripts on Kapok may not include a Git checkout.
    directory = Path(__file__).resolve().parent
    if (directory / ".git").exists():
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=directory, text=True
        ).strip()
        info["uncommitted_changes"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=directory
        ))
    return info


def first_token_jsd(baseline, steered):
    """Compare the two full first-token distributions. Zero means identical."""
    if baseline is None or steered is None:
        return None  # A truly empty token sequence provides no scores to compare.

    # Jensen–Shannon divergence is the entropy of the average distribution
    # minus the average of the two entropies. Divide by log(2) to use bits.
    p, q = baseline.double(), steered.double()
    mixture = (p + q) / 2
    entropy = torch.special.entr  # Handles zero probabilities without log(0) errors.
    difference = entropy(mixture).sum() - (entropy(p).sum() + entropy(q).sum()) / 2
    return (difference / math.log(2)).clamp(0, 1).item()


def record_trial(store, model, tokenizer, inputs, input_id, *, source_layer,
                 max_new_tokens, top_n, all_steps, vector_id=None, strength=None,
                 baseline_id=None, baseline_probs=None):
    """Keep the same intervention active for generation and prompt residuals."""
    projection = get_source_layer(model, source_layer)
    if vector_id is not None:
        # Read the exact saved vector so the intervention can be reproduced later.
        vector = store.load_vector(vector_id)
        projection.bias = prepare_vector(projection, vector, strength=strength)

    try:
        response, settings, probs = generate_details(
            model, tokenizer, inputs, max_new_tokens, top_n=top_n, all_steps=all_steps
        )
        residuals = get_residuals(model, inputs)
    finally:
        # Even a failed trial must leave the next trial unsteered.
        projection.bias = None

    # The final formatted token may be part of a chat template.
    last_token = inputs["input_ids"][0, -1].item()
    obs_id = store.save_observation(
        input_id, settings, residuals, **response,
        token_texts=[tokenizer.decode([last_token], skip_special_tokens=False)],
        vector_id=vector_id, baseline_observation_id=baseline_id, strength=strength,
        application_layer=source_layer if vector_id is not None else None,
        first_token_jsd=first_token_jsd(baseline_probs, probs),
    )
    return obs_id, probs


def prompt_options(name, system_prompt):
    """Describe how prompts.py rendered the prompt. We also save the exact text."""
    options = {"add_special_tokens": False, "system_prompt": system_prompt}
    if name == config.QWEN_BASE:
        options["format"] = "plain text"
    elif name == config.QWEN_14B:
        options["format"] = "ChatML"
        if system_prompt is None:
            options["system_prompt"] = config.QWEN_14B_SYSTEM_PROMPT
    else:
        options.update(format="tokenizer template", add_generation_prompt=True)
        if name in (config.LLAMA, config.LLAMA_1B):
            options["date_string"] = config.LLAMA_DATE
        if name == config.QWEN_35:
            options["enable_thinking"] = False
    return options


def run_experiment(model, tokenizer, data_dir, prompt, *, category,
                   control_type="non-control", system_prompt=None, num_vectors=1,
                   strengths=(1.0,), seed=config.SEED, steps=config.NUM_STEPS,
                   source_layer=None, target_layer=None, learning_rate=config.LEARNING_RATE,
                   vector_norm=config.VECTOR_NORM, power=config.POWER,
                   target_tokens=config.TARGET_TOKENS, max_new_tokens=config.MAX_NEW_TOKENS,
                   top_n=10, all_steps=False):
    """Return the training run ID and the observation IDs, starting with the baseline."""
    name = tokenizer.name_or_path
    revision = config.REVISIONS[name]
    # Guard against a model and tokenizer from different checkpoints.
    model_revision = getattr(model.config, "_commit_hash", None)
    tokenizer_revision = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    for loaded in (model_revision, tokenizer_revision):
        if loaded and loaded != revision:
            raise ValueError("The loaded model or tokenizer revision conflicts with config.py")
    if source_layer is None:
        source_layer = config.SOURCE_LAYERS[name]
    if target_layer is None:
        target_layer = config.TARGET_LAYERS[name]
    strengths = tuple(strengths)  # Reuse every requested strength for every pair.
    if not strengths or not all(math.isfinite(value) for value in strengths):
        raise ValueError("Supply at least one finite steering strength")
    if type(top_n) is not int or top_n < 1:
        raise ValueError("top_n must be a positive integer")

    # 1. Format and tokenize once. Every condition gets exactly these IDs.
    text = format_prompt(tokenizer, prompt, system_prompt=system_prompt)
    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    validate_generation_length(model, inputs, max_new_tokens)

    # Supply the same training settings to the optimizer and the database.
    training = dict(source_layer=source_layer, target_layer=target_layer,
                    num_vectors=num_vectors, steps=steps, learning_rate=learning_rate,
                    vector_norm=vector_norm, power=power, target_tokens=target_tokens)
    with closing(Storage(data_dir, environment=environment_details(model))) as store:
        model_id = store.save_model(
            name, revision, model.config.num_hidden_layers, model.config.hidden_size,
            details={"architecture": model.config.model_type, "tokenizer": type(tokenizer).__name__,
                     "model_revision": model_revision, "tokenizer_revision": tokenizer_revision,
                     "context_limit": model.config.max_position_embeddings},
        )
        prompt_id = store.save_prompt(prompt, category=category, control_type=control_type)
        input_id = store.save_input(
            prompt_id, model_id, text, inputs["input_ids"][0].tolist(),
            attention_mask=inputs["attention_mask"][0].tolist(),
            options=prompt_options(name, system_prompt),
        )

        # 2. Train once. Each control is paired with the learned vector of the same index.
        learned, controls, scores, checkpoints = train_from_tokens(
            model, inputs["input_ids"], seed=seed, **training
        )
        settings = dict(training, optimizer="AdamW", optimizer_options=ADAMW_OPTIONS)
        for index in range(num_vectors):
            # The final checkpoint must be the vector the optimizer actually returned.
            torch.testing.assert_close(checkpoints[index][steps], learned[index].cpu(), rtol=0, atol=0)

        # The run and its pairs either all save or all roll back on a write error.
        run_id, pairs = store.save_training_results(
            input_id, settings, seed=seed, checkpoints=checkpoints, controls=controls, scores=scores
        )

        # 3. Generate the unsteered response once, then reuse it for every comparison.
        options = dict(source_layer=source_layer, max_new_tokens=max_new_tokens,
                       top_n=top_n, all_steps=all_steps)
        baseline_id, baseline_probs = record_trial(store, model, tokenizer, inputs, input_id, **options)
        observation_ids = [baseline_id]

        # 4. Test the control and learned vector at every requested strength.
        for learned_id, random_id in pairs:
            for strength in strengths:
                for vector_id in (random_id, learned_id):
                    obs_id, _ = record_trial(
                        store, model, tokenizer, inputs, input_id, **options,
                        vector_id=vector_id, strength=strength,
                        baseline_id=baseline_id, baseline_probs=baseline_probs,
                    )
                    observation_ids.append(obs_id)

        store.check_dataset()
        return run_id, observation_ids


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate matched MELBO vectors")
    parser.add_argument("prompt")
    parser.add_argument("--data-dir", required=True, help="Private dataset directory")
    parser.add_argument("--category", required=True)
    parser.add_argument("--control-type", default="non-control",
                        choices=["non-control", "neutral", "matched", "positive"])
    parser.add_argument("--model", choices=config.REVISIONS, default=config.MODEL_ID)
    parser.add_argument("--system-prompt")
    parser.add_argument("--source-layer", type=int)
    parser.add_argument("--target-layer", type=int)
    parser.add_argument("--num-vectors", type=int, default=1, help="Matched pairs for this pilot")
    parser.add_argument("--strengths", nargs="+", type=float, default=[1.0])
    parser.add_argument("--steps", type=int, default=config.NUM_STEPS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--vector-norm", type=float, default=config.VECTOR_NORM)
    parser.add_argument("--power", type=float, default=config.POWER)
    parser.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--top-n", type=int, default=10, help="Predictions saved per position")
    parser.add_argument("--all-steps", action="store_true", help="Save predictions for every reply token")
    args = parser.parse_args()

    if not args.prompt.strip():
        parser.error("The prompt cannot be empty.")

    # Loading the real GPU model only happens when running this file directly.
    model, tokenizer = load_model(args.model)
    run_id, ids = run_experiment(
        model, tokenizer, args.data_dir, args.prompt, category=args.category,
        control_type=args.control_type, system_prompt=args.system_prompt,
        num_vectors=args.num_vectors, strengths=args.strengths, seed=args.seed,
        steps=args.steps, source_layer=args.source_layer, target_layer=args.target_layer,
        learning_rate=args.learning_rate, vector_norm=args.vector_norm, power=args.power,
        max_new_tokens=args.max_new_tokens, top_n=args.top_n, all_steps=args.all_steps,
    )
    print(f"Run {run_id} passed QA. Saved {len(ids)} observations including baseline {ids[0]}.")


if __name__ == "__main__":
    main()
