# Allows user to see how model's internal representation of a prompt (residual by layer) changes as it passes through network


"""
get_residuals() does the following steps:
    1) Validate that:
        a) The number of input_ids dimensions is 2 (batch size and sequence length) 
        b) Function only takes 1 prompt as input
        c) Ensure the prompt contains no padding tokens when an attention mask is provided 
    2) Specify whether to take residuals for all tokens or just the final token
    3) Move input_ids and attention_mask to GPU
    4) Extract model backbone values (the part of the model containing the internal representations for the embeddings and transformer layers)
        a) Run model without gradient tracking
        b) Register a forward pre-hook to capture the raw residual before final normalization
        c) Collect embeddings and intermediate residuals in rows list, then append the tensor captured in raw_last 
        d) Stack the residual tensors, move them to the CPU and return the result
        e) Check that the actual dimensions of residual match the expected dimensions

capture_final_residual() captures final raw residual before normalization - need separate function to capture last residual



"""
import torch
from functools import partial

from models import load_model
from prompts import format_prompt

# The model argument is the pretrained model loaded by models.py
# inputs is tokenized prompt containing token IDs and an attention mask
# get_residuals(model, inputs) only extracts final token, but get_residuals(model, inputs, all_tokens=True) extracts all tokens
def get_residuals(model, inputs, *, all_tokens: bool = False):
    # Extract numerical representation of the formatted prompt
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")

    # Restrict to just one prompt to ensure each saved residual vector corresponds to the correct prompt. 
    # input_ids.ndim returns the number of dimensions in the tensor 
    # the two input_ids dims are: number of prompts (batch size) and the number of tokens per prompt (sequence length)
    # The check for the first dimension of input_ids restricts residual extraction to just one prompt at a time
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Expected a single tokenized prompt.")

    if input_ids.shape[1] == 0:
        raise ValueError("The prompt contains no tokens.")

    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("Attention mask and token IDs must have matching shapes.")

    # Ensure that the prompt does not contain padding tokens
    # We want to extract residual for the final token at every layer - if sequence ends with padding, would accidentally extract the residual vector of the padding token
    # attention_mask == 0 checks each position for a padding token
    # .any() returns True if at least one position meets that condition
    if attention_mask is not None and (attention_mask == 0).any():
        raise ValueError("Expected a prompt without padding tokens.")

    # extract all tokens or just final token, slice(None) extracts every token and -1 is the last token of the sequence
    token_positions = slice(None) if all_tokens else -1

    # Move token IDs to GPU
    input_ids = input_ids.to(model.device)

    # Move attention_mask to GPU
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    # model.config.model_type retrieves the model's architecture identifier 
    # legacy_qwen checks whether model is Qwen-1.8B or Qwen-14B-Chat
    legacy_qwen = model.config.model_type == "qwen"
    # The backbone is the part of the model containing the internal representations for embeddings and transformer layers for which we want to extract the residuals 
    # Different models store their backbones under different attribute names
    # Legacy Qwen models store backbone in transformer, other models store backbone in model.model
    backbone = model.transformer if legacy_qwen else model.model

    # Specify legacy Qwen models
    # backbone.h is where legacy Qwen models store their transformer layers
    # backbone.layers is where the other supported models store their transformer layers
    layers = backbone.h if legacy_qwen else backbone.layers
    # final_norm is the final normalization layer
    final_norm = backbone.ln_f if legacy_qwen else backbone.norm

    # raw_last list temporarily stores the final raw residual before normalization, is populated by capture_final_residual function
    # final raw residual comes from different extraction mechanism than other residuals 
    raw_last = []
    capture = partial(capture_final_residual, raw_last, token_positions)
    # disable gradient computation to save memory and computation
    with torch.no_grad():
        # Register a forward pre-hook
        # A hook is a function that PyTorch automatically calls at a specific point during model execution
        # register_forward_pre_hook() tells PyTorch to run a function immediately before this layer executes
        # "with" automatically removes the hook when we exit this block
        # capture is the function we prepared to save the raw residual stream
        with final_norm.register_forward_pre_hook(capture):
            outputs = backbone(
                input_ids = input_ids, # left input_ids is the parameter expected by the backbone and the right input_ids is the variable containing the tokenized prompt
                attention_mask = attention_mask,
                output_hidden_states = True, # request hidden states from every transformer layer
                # Prevent the model from storing attention keys and values for reuse during subsequent token generation
                use_cache = False,
                # Tell HuggingFace to return an object with named attributes that we can easily access (for example, outputs.hidden_states)
                return_dict = True
                )

        # rows will store the residual vectors we extract from each layer
        rows = []
        # Loop through the hidden states to extract and append the residuals
        # hidden_states contains the hidden-state tensors returned by the model 
        for state in outputs.hidden_states[:-1]:
            rows.append(state[0, token_positions, :])

        # Check the number of entries in the list populated by our pre-hook is 1
        if len(raw_last) != 1:
            raise RuntimeError("Expected to capture exactly one final residual")
        # Adds that tensor to the end of the residual list
        rows.append(raw_last[0])

        # Stacking creates a new dimension representing the residual states
        residuals = torch.stack(rows).cpu() 

        # Determine the expected dimensions of residual tensor for QA
        num_states = len(layers) + 1 
        num_tokens = input_ids.shape[1] # retrieves the seq length of the formatted prompt
        hidden_size = model.config.hidden_size # retrieves how many numbers make up each residual vector

        expected_shape = (num_states, hidden_size)
        # Define the expected shape of the residual tensor based on whether we're extracting the final or all tokens
        # If all tokens, include additional dimension for the number of tokens
        if all_tokens:
            expected_shape = (num_states, num_tokens, hidden_size)

        if residuals.shape != expected_shape:
            raise RuntimeError(f"Expected shape {expected_shape}, got {residuals.shape}.")

        if not torch.isfinite(residuals).all():    # Checks whether each number in the tensor is finite.
            raise RuntimeError("Residuals contain NaN or infinite values.")

        return residuals
    
# raw_last is the list where captured residuals are stored
# token_positions specifies which tokens to extract
# module is final normalization layer supplied by PyTorch
# args is a tuple containing the inputs entering the normalization layer
def capture_final_residual(raw_last, token_positions, module, args):
    # retrieve the raw hidden states before final normalization
    hidden_states = args[0]
    # extract and save the residuals
    raw_last.append(hidden_states[0, token_positions, :].detach().clone())
            

def main():
    # load_model is function defined in models.py
    model, tokenizer = load_model()
    prompt = "What is the capital of France?"

    # Calls format_prompt() from prompts.py to convert the sample prompt into the model's preferred text format
    text = format_prompt(tokenizer, prompt)
    # Convert formatted text into token IDs and an attention mask as PyTorch tensors
    inputs = tokenizer(text, add_special_tokens = False, return_tensors="pt")

    # Run above get_residuals() in order to extract residuals for the final token
    residuals = get_residuals(model, inputs)
    print(f"Residual tensor shape: {residuals.shape}")

    # Extract residuals for all tokens
    all_residuals = get_residuals(model, inputs, all_tokens= True)
    print(f"All-token residual tensor shape: {all_residuals.shape}")

    # Verify that both extraction methods (residuals and all_residuals) produce matching results for the final token
    # Check whether two tensors have the same values within a small numerical tolerance. Raises an error if they differ.
    torch.testing.assert_close(residuals, all_residuals[:, -1, :])
    print("QA passed: final-token residuals match.")

if __name__ == "__main__":
    main()



