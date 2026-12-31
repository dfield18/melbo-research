import config
from transformers import AutoTokenizer

"""
format_prompt() prepares text, it does the following:
    1) Validates prompt and system prompt inputs
        a) ensures the prompt is a nonempty string
        b) rejects custom system prompts for models that don't support custom prompts in our system
    2) Retrieve model_id from tokenizer to determine which formatting rules to use
    3) Apply model specific formatting (if Qwen_Base then just return prompt)
    4) Return formatted text ready for tokenization

main() does the following:
    1) Calls format_prompt to test prompt formatting without loading model weights
    2) Allows users to run format_prompt from terminal

        
"""

def format_prompt(tokenizer, prompt: str, *, system_prompt: str | None = None) -> str:
    # Check that the prompt is a nonempty string
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The prompt must be a nonempty string.")
    # Check that system prompt is a string or None
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise TypeError("The system prompt must be a string or None.")

    # Retrieve the model's name or file path from the tokenizer object and store it in the variable model_id
    model_id = tokenizer.name_or_path
    # Qwen Base and Gemma do not support custom system prompts in this implementation
    if system_prompt is not None and model_id in (config.QWEN_BASE, config.GEMMA):
        raise ValueError(f"{model_id} does not support a system message.")

    # If model is Qwen_Base, return the original prompt unchanged and exit function
    # Qwen Base is a pretrained text-completion model, so it receives raw text without conversation roles
    if model_id == config.QWEN_BASE:
        return prompt 

    # If model is Qwen_14B and no system prompt is provided, use default system prompt
    if model_id == config.QWEN_14B:
        system = config.QWEN_14B_SYSTEM_PROMPT if system_prompt is None else system_prompt
        # Combine three strings into one formatting string for QWEN_14B formatting
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    # This section creates a list of messages representing the conversation 
    # The tokenizer's apply_chat_template() function expects messages organized...
    # in this format so it can convert them into the model's preferred conversation format
    messages = [{"role": "user", "content": prompt}]
    # Add a system prompt if one is provided, 0 means insert at the beginning of the list
    if system_prompt is not None:
        messages.insert(0, {"role": "system", "content": system_prompt})

    # Create dictionary called 'options' 
    # For both Llama models, specify a date for reproducibility, otherwise, create an empty dictionary
    options = {"date_string": config.LLAMA_DATE} if model_id in (config.LLAMA, config.LLAMA_1B) else {}
    # Qwen 3.5's thinking mode is disabled 
    if model_id == config.QWEN_35:
        options["enable_thinking"] = False 

    # add_generation_prompt tells the tokenizer to add the marker indicating where the assistant's response should begin
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **options
    )

# Main lets you test prompt formatting without loading the entire LLM
# It simulates the input that format_prompt() will eventually receive from inference.py
def main():
    # Retrieve model_id from config file - currently defaults to model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    model_id = config.MODEL_ID

    # Use AutoTokenizer to load the selected model's tokenizer
    # The tokenizer contains information about how the model expects conversations to be formatted
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        # model_id identifies the HuggingFace repo
        # Revision determines which snapshot of the repo to use
        # This ensures we're using the same tokenizer version as models.py
        revision = config.REVISIONS[model_id], 
        # Allow custom Python code only for the two legacy Qwen models
        # Their tokenizers require code from their HuggingFace repos
        trust_remote_code=model_id in (config.QWEN_14B, config.QWEN_BASE)
    )
    # Creates sample prompt to test
    prompt = "What is the capital of France?"
    # Calls the format_prompt() above function and stores its returned string in formatted_prompt
    formatted_prompt = format_prompt(tokenizer, prompt)
    # Displays the formatted string in the terminal
    print(formatted_prompt)
    
# Run main() only when this file is executed directly.
# Skip main() when another file imports format_prompt().
if __name__ == "__main__":
    main()
    
