"""Generate a reply, with optional measurements for experiment.py.

generate() keeps the original text-only interface. generate_token_ids() returns
the prompt followed by the generated tokens. generate_details() additionally
records predictions from the same generation that produced the reply.

The command-line entry point still prints just the visible response.
"""

import argparse

import torch

from config import MAX_NEW_TOKENS, REVISIONS, MODEL_ID
from models import load_model
from prompts import format_prompt


def generate(model, tokenizer, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS, *, system_prompt: str | None = None) -> str:
    # Call format_prompt from prompts.py and store the formatted text in text object
    text = format_prompt(tokenizer, prompt, system_prompt=system_prompt)

    # Convert text into token IDs and create an attention mask
    # add_special_tokens as false prevents duplicate special tokens since chat formatting already includes the necessary ones
    # {
    # "input_ids": tensor([[151, 42, 893, 12]]),
    # "attention_mask": tensor([[1, 1, 1, 1]])
    # }
    inputs = tokenizer(text, add_special_tokens = False, return_tensors = "pt")

    # Function is defined later in code, stores resulting token ids in output
    # output contains both original prompt and newly generated response
    output = generate_token_ids(model, inputs, max_new_tokens)
    # Calculate the number of tokens in the formatted prompt
    prompt_length = inputs["input_ids"].shape[1]

    # output[0, ...] selects the first sequence in the batch
    # prompt_length: selects all tokens starting immediately after the original prompt
    # tokenizer.decode converts all generated token IDs back into human-readable text
    # skip_special_tokens = True removes special tokens, such as <|im_end|>, from the decoded response
    return tokenizer.decode(output[0, prompt_length:], skip_special_tokens = True)


def validate_generation_length(model, inputs, max_new_tokens):
    """Check the limit before training or generating a reply."""
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    prompt_length = inputs["input_ids"].shape[1]
    if prompt_length + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt and maximum response length exceed the model's context limit.")


def _generation_options(model, max_new_tokens, capture_scores):
    """These overrides apply to both ordinary replies and experimental trials."""
    # Use the checkpoint's stop IDs, including the Qwen chat boundaries set in models.py.
    stop = model.generation_config.eos_token_id
    pad = model.generation_config.pad_token_id
    if pad is None and stop is not None:
        pad = stop[0] if isinstance(stop, list) else stop

    options = dict(
        do_sample=False,     # Greedy decoding selects the highest scoring token.
        num_beams=1,         # Follow a single sequence.
        max_new_tokens=max_new_tokens,
        eos_token_id=stop,
        pad_token_id=pad,
        # Keep the original sampling settings. Greedy decoding leaves them inactive.
        temperature=1.0,
        top_p=1.0,
        top_k=50,
    )
    if capture_scores:
        # Hugging Face calls the original scores "logits" and the scores after
        # generation rules (such as a repetition penalty) "scores".
        options.update(return_dict_in_generate=True, output_logits=True, output_scores=True)
    return options


def generate_token_ids(model, inputs, max_new_tokens: int, *, capture_scores=False):
    """Request extra outputs only for experiments. Ordinary callers get a tensor."""
    validate_generation_length(model, inputs, max_new_tokens)
    options = _generation_options(model, max_new_tokens, capture_scores)

    # Move the prompt and its attention mask to the device holding the model.
    inputs = inputs.to(model.device)
    # Disable gradients for generation. Later MELBO training still needs gradients.
    with torch.no_grad():
        # ** unpacks the tokenizer's fields and generation options as named arguments.
        return model.generate(**inputs, **options)


def _prediction(probabilities, position, chosen_id, count, source):
    """Keep the leading candidates and the probability of the token actually generated."""
    count = min(count, probabilities.numel())
    values, ids = probabilities.topk(count)
    if not torch.isfinite(values).all():
        raise ValueError("Generation produced invalid token probabilities")
    return {
        "position": position,  # Zero means the first token of the reply.
        "source": source,
        "chosen_probability": probabilities[chosen_id].item(),
        "token_ids": ids.tolist(),  # Rank 1 comes first.
        "probabilities": values.tolist(),
    }


def generate_details(model, tokenizer, inputs, max_new_tokens=MAX_NEW_TOKENS, *,
                     top_n=10, all_steps=False):
    """Return response fields for Storage, generation settings and first-token probabilities.

    The full first distribution is temporary. It lets us compare steering with
    the baseline even if a token falls outside the top ten. Only summaries persist.
    """
    if type(top_n) is not int or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    if inputs["input_ids"].shape[0] != 1:
        raise ValueError("Expected one prompt")

    # Record both inherited settings and our overrides, including the actual stop IDs.
    settings = model.generation_config.to_dict()
    settings.update(_generation_options(model, max_new_tokens, capture_scores=True))
    # These describe what we save. The sampler's top_k is a separate setting.
    settings.update(prediction_top_n=top_n, prediction_all_steps=all_steps)
    output = generate_token_ids(model, inputs, max_new_tokens, capture_scores=True)
    prompt_length = inputs["input_ids"].shape[1]
    # max_new_tokens overrides the checkpoint's default total length.
    settings["max_length"] = prompt_length + max_new_tokens
    ids = output.sequences[0, prompt_length:].tolist()
    if ids and (getattr(output, "logits", None) is None or getattr(output, "scores", None) is None
                or len(output.logits) != len(ids) or len(output.scores) != len(ids)):
        raise RuntimeError("Expected one set of prediction scores per generated token")

    # An emitted stop token wins even if it is the last allowed token.
    stops = settings["eos_token_id"]
    if not isinstance(stops, list):
        stops = [stops]
    if not ids:
        reason = "empty"
    elif ids[-1] in stops:
        reason = "eos"
    elif len(ids) == max_new_tokens:
        reason = "length"
    else:
        reason = "other"

    predictions = []
    first_probs = None
    for position, token_id in enumerate(ids):
        raw = output.logits[position][0].float()
        adjusted = output.scores[position][0].float()
        # Normalize over the whole vocabulary BEFORE selecting the top candidates.
        probs = raw.softmax(dim=-1)
        if position == 0:
            first_probs = probs.cpu()
        predictions.append(_prediction(probs, position, token_id, top_n, "original"))
        if not torch.equal(raw, adjusted):
            probs = adjusted.softmax(dim=-1)
            predictions.append(_prediction(probs, position, token_id, top_n, "adjusted"))
        if not all_steps:
            break

    response = {
        "visible_text": tokenizer.decode(ids, skip_special_tokens=True),
        "raw_text": tokenizer.decode(ids, skip_special_tokens=False),
        "generated_token_ids": ids,
        "stop_reason": reason,
        "predictions": predictions,
    }
    return response, settings, first_probs


# This function allows users to run inference directly from terminal 
def main():
    # argparse is a built-in Python library for handling command-line inputs
    # description is the text that appears when a user runs python inference.py --help
    
    parser = argparse.ArgumentParser(description = "Generate a response from a language model")
    # prompt is the name of the required command-line argument
    
    parser.add_argument("prompt", help = "The user's prompt")
    # --model allows the user to specify which model to use
    # choices = REVISIONS restricts available models to keys in the REVISIONS dict
    # default = MODEL_ID uses the default model from config.py if none is specified
    
    parser.add_argument("--model", choices = REVISIONS, default = MODEL_ID)
    # parse_args reads and validates the command-line arguments and stores them in an object called args 
    args = parser.parse_args()

    # Reject empty prompts before loading the model
    if not args.prompt.strip():
        parser.error("The prompt cannot be empty.")

    # Load the selected model and tokenizer
    model, tokenizer = load_model(args.model)

    # Generate and display the model's response
    print(generate(model, tokenizer, args.prompt))

# Run main() only when this file is executed directly
if __name__ == "__main__":
    main()
