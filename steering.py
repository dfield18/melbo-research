"""
steering.py temporarily applies a previously trained steering vector or random control vector to a model so we can observe its effects

It does the following:
    Receives the model, tokenizer, prompt and steering vector
                        ↓
    Identifies the source layer
                        ↓
    Validates the steering vector
                        ↓
    Adjusts the steering strength
                        ↓
    Attaches the steering vector as a temporary bias
                        ↓
    Generates a response using inference.py
                        ↓
    Extracts prompt residuals using residuals.py
                        ↓
    Removes the steering vector from model
                        ↓
    Returns the response and residuals

    
It has three functions:
    1) prepare_vector()
        a) validates the vector
        b) moves the vector to the appropriate device and applies the steering strength
    2) evaluate_vector()
        a) Temporarily attaches the vector, generates a response, extracts residuals and removes the vector.
    3) main()
        a) Tests that steering works correctly and that the model returns to its original state afterward.

"""

import math
import torch
import config

from inference import generate # Generates a text response while the steering vector is applied
from residuals import get_residuals # Extracts residuals across all layers while the steering vector is applied.

from models import load_model
from prompts import format_prompt
from melbo import get_source_layer


# projection — The MLP output projection returned by get_source_layer(), we'll use it to determine the required vector size, device and numerical precision.
    # New residual = Old residual + (MLP output + Steering vector)
    # The MLP output projection is the final linear transformation of the MLP. Its output is then added to the existing residual stream in standard Qwen and Llama models.
# vector: torch.Tensor — The learned steering vector or random control vector we want to apply.

def prepare_vector(projection, vector: torch.Tensor, *, strength: float = 1.0) -> torch.Tensor:
    
    if not isinstance(vector, torch.Tensor):
        raise TypeError("The steering vector must be a PyTorch tensor.")

    if not vector.is_floating_point():
        raise TypeError("Steering vector must contain floating-point values.")

    if vector.shape != (projection.out_features,):
        raise ValueError("Steering vector has an incorrect shape.")

    if not torch.isfinite(vector).all():
        raise ValueError("Steering vector must contain only finite values.")

    if not math.isfinite(strength):
        raise ValueError("Steering strength must be finite.")

    # .detach() - Disconnects the vector from any previous gradient calculations. We're applying the vector now, so we don't need to train it.
    # .to(projection.weight) — Makes the vector match the MLP projection's device (e.g., GPU 0) and numerical precision (e.g., FP32).
    vector = vector.detach().to(projection.weight) 
    scaled_vector = vector * strength

    if not torch.isfinite(scaled_vector).all():
        raise ValueError("Scaled steering vector must contain only finite values.")

    # Return a non-trainable parameter because we're evaluating the steering vector.
    return torch.nn.Parameter(scaled_vector, requires_grad=False)

# model — The pretrained model returned by load_model().
# tokenizer — The corresponding tokenizer returned by load_model().
# all_tokens — If False, extract residuals for only the final prompt token. If True, extract residuals for every prompt token.
def evaluate_vector(
    model, tokenizer, prompt: str,
    vector: torch.Tensor,
    *,
    source_layer: int | None = None,
    strength: float = 1.0,
    max_new_tokens: int = config.MAX_NEW_TOKENS,
    all_tokens: bool = False,
    system_prompt: str | None = None
    # -> tuple[str, torch.Tensor] — Is a type hint that indicates that the function returns two values together:
    #   1. A string containing the generated response.
    #   2. A PyTorch tensor containing the residuals across all layers.
    ) -> tuple[str, torch.Tensor]:

    # model_id — Retrieves the model's Hugging Face identifier from the tokenizer.
    model_id = tokenizer.name_or_path
    if source_layer is None:
        source_layer = config.SOURCE_LAYERS[model_id]

    # get_source_layer() from melbo.py — Calls the function from melbo.py to retrieve the MLP output projection where we'll attach the steering vector.
    projection = get_source_layer(model, source_layer)
    # prepare_vector() — Calls the function we just created to validate the vector, match the model's device and numerical precision, apply the steering strength and return a non-trainable parameter.
    prepared_vector = prepare_vector(projection, vector, strength=strength)

    # format_prompt() from prompts.py — Formats the original prompt according to the model's expected conversation format.
    text = format_prompt(tokenizer, prompt, system_prompt=system_prompt)
    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")

    # projection.bias = prepared_vector - Attaches the steering vector to the MLP output projection. Steering is now active.
    # projection.bias tells the model that the bias will be the prepared steering vector, no addition happens at this line.
    # Change the projection instance's existing bias attribute from None to the steering vector.
    # The projection.bias addition happens later, when we call generate() or get_residuals() and the model performs a forward pass through that MLP projection.
    projection.bias = prepared_vector
    try:
        # Calls generate() from inference.py to generate a response while steering is active.
        response = generate(model, tokenizer, prompt, max_new_tokens, system_prompt=system_prompt)

        # get_residuals() — Calls the function from residuals.py to extract prompt residuals across all layers while steering is still active.
        residuals = get_residuals(model, inputs, all_tokens=all_tokens)

    # Always remove the steering vector, even if generation or residual extraction fails.
    finally:
        projection.bias = None

    # response — The text generated while the steering vector was active.
    # residuals — The prompt's residual stream values across all layers while steering was active.
    return response, residuals

# - load_model() — Loads the default model and tokenizer specified in config.py.
def main():
    model, tokenizer = load_model()
    prompt = "What is the capital of France?"

    text = format_prompt(tokenizer, prompt)
    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    # baseline_residuals — Extracts the final prompt token's residuals across every layer without steering.
    baseline_residuals = get_residuals(model, inputs)

    # baseline_response — Generates the model's original response without steering.
    baseline_response = generate(model, tokenizer, prompt)
    # source_layer — Retrieves the model's default steering layer from config.py.
    source_layer = config.SOURCE_LAYERS[tokenizer.name_or_path]
    # projection — Retrieves the MLP output projection where we'll apply the steering vector.
    projection = get_source_layer(model, source_layer)

    # device — Retrieves the device where the MLP projection's weights are stored (typically GPU 0).
    device = projection.weight.device
    # generator — Creates an independent random number generator using the seed specified in config.py, making the test reproducible.
    generator = torch.Generator(device=device).manual_seed(config.SEED)
    vector = torch.randn(projection.out_features, generator=generator, device=device)

    # Normalizes the random vector to a magnitude of 1.
    # * config.VECTOR_NORM — Scales it to the configured magnitude.
    vector = vector / vector.norm() * config.VECTOR_NORM
    # evaluate_vector() — Generates a response and extracts residuals with the steering strength set to zero.
    zero_response, zero_residuals = evaluate_vector(
        model, tokenizer, prompt, vector, strength=0.0
    )

    # Checks whether the two generated responses are exactly identical.
    if zero_response != baseline_response:
        raise AssertionError("Zero-strength steering changed the response.")
    
    torch.testing.assert_close(zero_residuals, baseline_residuals, atol=2e-4, rtol=1e-5)

    # steered_response — Stores the generated response with steering applied.
    # steered_residuals — Stores the prompt residuals across all layers with steering applied.
    steered_response, steered_residuals = evaluate_vector(
        model, tokenizer, prompt, vector, strength=1.0
    )
    
    # Verify that steering produced a measurable change in the residuals.
    if torch.allclose(steered_residuals, baseline_residuals):
        raise AssertionError("Steering did not change the residuals.")    

    # Ensure that the steering vector has been removed from the MLP output projection.
    if projection.bias is not None:
        raise AssertionError("The steering vector was not removed.")

    # Verify that the model produces its original results again after steering is removed.
    restored_residuals = get_residuals(model, inputs)
    restored_response = generate(model, tokenizer, prompt)
    torch.testing.assert_close(restored_residuals, baseline_residuals)

    # Verify that the generated response matches the original baseline response.
    if restored_response != baseline_response:
        raise AssertionError("The original response was not restored after steering.")

    # Print the results and QA confirmation.
    print(f"Baseline response: {baseline_response}")
    print(f"Steered response: {steered_response}")
    print("QA passed: Steering changed the residuals and the original results were restored.")

if __name__ == "__main__":
    main()
