import argparse

import torch 

from config import MAX_NEW_TOKENS, REVISIONS, MODEL_ID
from models import load_model
from prompts import format_prompt

"""
Inference.py takes a user's prompt and returns a response from the model

generate() does the following:
    1) Ensures that max_new_tokens is a positive int
    2) Creates text object using format_prompt from prompts.py
    3) Converts formatted text object (from step 2) into token IDs with an attention mask
    4) Generates output with generate_token_ids()
    5) Converts output back into human-readable text

generate_token_ids() does the following:
    1) Ensure prompt length and max_new_tokens do not exceed context limit
    2) Move inputs object to device (GPU 0)
    3) Turn off gradient tracking and use HuggingFace method generate to generate new tokens

main() does the following:
    1) Uses argparse to read input from command-line
    2) Loads the selected model and tokenizer 
    3) Calls generate() to generate a response
    4) Prints the model's response in the terminal

"""

def generate(model, tokenizer, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS, *, system_prompt: str | None = None) -> str:
    # Check that max_new_tokens is a positive int
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    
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

# Receive the loaded model, tokenized inputs (token IDs and attention mask created in generate())
def generate_token_ids(model, inputs, max_new_tokens: int):
    # Retrieve the number of tokens in the formatted prompt
    prompt_length = inputs["input_ids"].shape[1]
    # Retrieve the maximum sequence length from the model's configuration (the model's own configuration and not the config file)
    context_limit = model.config.max_position_embeddings

    # Prevent model from trying to process more tokens than its context window allows
    if prompt_length + max_new_tokens > context_limit:
        raise ValueError("Prompt and maximum response length exceed the model's context limit.")

    # Move token IDs and attention mask to specified device - in this case GPU 0
    inputs = inputs.to(model.device)
    
    # Disable gradient tracking
    # 'with...' temporarily applies a setting to all code indented below it (in this case, no gradient tracking)
    with torch.no_grad():
        # model.generate is a method provided by HuggingFace that generates new tokens
        return model.generate(
            # **inputs unpacks the tokenizer's output into individual named arguments 
            **inputs,
            # Prevent model from randomly sampling its next token
            do_sample = False,
            max_new_tokens = max_new_tokens,
            # num_beams determines how many candidate sequences the model explores simultaneously
            num_beams = 1,
            temperature = 1.0,
            # top_p restricts sampling to tokens whose cumulative probability reaches specified threshold 
            top_p = 1.0,
            # top_k restricts sampling to 50 highest probability tokens
            top_k = 50
        )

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




    
