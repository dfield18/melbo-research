import torch
import transformers

from packaging.version import Version

import config

"""
Loads and prepares the model and tokenizer.

load_model function does following:

    1) Ensures that:
        a) model_id in config file
        b) Transformers version is 5.2 or later for Qwen 3.5 model
        c) CUDA is available 
    2) Create 'options' dict with model parameters, including:
        a) revisions - HuggingFace commit id
        b) trust remote code - whether to run custom Python code from HuggingFace repo (for Qwen-14B and Qwen-1.8B)
        c) floating point precision settings for model weights (for Qwen-14B and Qwen-1.8B)
        d) whether to use eager attention implementation (for Gemma)
    3) Load tokenizer from HuggingFace based on model_id and options to CPU 
    4) Load pretrained HuggingFace model onto GPU 0 with parameters for:
        a) model_id 
        b) options dict values
        c) floating point precision value
        d) safetensors (file format to store model's weights) as true 
    5) Set to evaluation mode and freeze model weights
    6) Configure generation stopping tokens and padding

"""

def load_model(model_id: str = config.MODEL_ID):
    # check that model_id exists in config.REVISIONS
    if model_id not in config.REVISIONS:
        raise ValueError(f"Unsupported model: {model_id}")

    # check that if using Qwen3.5, transformers library is 5.2 or later
    if model_id == config.QWEN_35 and Version(transformers.__version__) < Version("5.2"):
        raise RuntimeError("Qwen 3.5 requires Transformers 5.2 or later.")

    # CUDA GPU is required
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Run inference on RunPod.")

    # create options dict with revision and trust remote code, FP32 are added to model optoins
    # floating point weights type and eager attention (for Gemma)
    # options contains shared settings and model_options contains additional model-specific settings
    revision = config.REVISIONS[model_id]
    legacy = model_id in (config.QWEN_14B, config.QWEN_BASE)
    options = dict(revision = revision, trust_remote_code=legacy)
    model_options = options.copy()

    if legacy:
        model_options["fp32"] = True
    if model_id == config.GEMMA:
        model_options["attn_implementation"] = "eager"

    #load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **options)

    # create model  
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, **model_options, device_map={"": 0}, torch_dtype=torch.float32,
        use_safetensors=True,
    )

    # disable training-specific behaviour, such as dropout
    model.eval()
    # Freeze model weights while allowing steering vectors training.
    model.requires_grad_(False)

    # tells model when to stop generating text
    # eos_token_id is checked only against newly generated tokens, so initial input token for im_start_id isn't flagged
    if model_id == config.QWEN_14B:
        model.generation_config.eos_token_id = [tokenizer.im_end_id, tokenizer.im_start_id, tokenizer.eod_id]
    # Tells Llama to use end of sequence token as a padding token during generation (for batch sequences)
    if model_id in (config.LLAMA, config.LLAMA_1B):
        model.generation_config.pad_token_id = tokenizer.eos_token_id

    return model, tokenizer 

def main():
    model, tokenizer = load_model()
    print(f"Loaded {config.MODEL_ID} and its tokenizer.")

if __name__ == "__main__":
    main()