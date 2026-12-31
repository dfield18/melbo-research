# Each value is a model ID copied from the publisher's Hugging Face page.
# The part before "/" names the publisher. The rest names the model.
# For example, Qwen2.5 is the model family, 1.5B is the approximate number
# of parameters in billions, and Instruct means it was tuned to follow instructions.
# Names like QWEN_25 are shortcuts we chose for this Python project.

# https://huggingface.co/Qwen/Qwen3.5-0.8B
QWEN_35 = "Qwen/Qwen3.5-0.8B"

# https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
QWEN_25 = "Qwen/Qwen2.5-1.5B-Instruct"

# https://huggingface.co/Qwen/Qwen-14B-Chat
QWEN_14B = "Qwen/Qwen-14B-Chat"

# https://huggingface.co/Qwen/Qwen-1_8B
QWEN_BASE = "Qwen/Qwen-1_8B"

# https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
LLAMA_1B = "meta-llama/Llama-3.2-1B-Instruct"

# https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
LLAMA = "meta-llama/Llama-3.2-3B-Instruct"

# https://huggingface.co/google/gemma-2-2b-it
GEMMA = "google/gemma-2-2b-it"

# Change this one line to select a different default, then restart Python.
MODEL_ID = QWEN_25

# A revision identifies a version of a model repository. Here we use the
# full Git commit ID (the 40 characters at the end of each link below).
# You can find these IDs in each model's commit history on Hugging Face.
# A commit records a snapshot of the files, even if only the README changed.
#
# REVISIONS is a dictionary. Looking up REVISIONS[MODEL_ID] gives us the
# commit ID to pass as revision= when loading both the model and tokenizer.
# This keeps the same weights, tokenizer and custom code across experiments
# even if the publisher later updates the repository.
REVISIONS = {
    # https://huggingface.co/Qwen/Qwen3.5-0.8B/commit/2fc06364715b967f1860aea9cf38778875588b17
    QWEN_35: "2fc06364715b967f1860aea9cf38778875588b17",
    # https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/commit/989aa7980e4cf806f80c7fef2b1adb7bc71aa306
    QWEN_25: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    # https://huggingface.co/Qwen/Qwen-14B-Chat/commit/cdaff792392504e679496a9f386acf3c1e4333a5
    QWEN_14B: "cdaff792392504e679496a9f386acf3c1e4333a5",
    # https://huggingface.co/Qwen/Qwen-1_8B/commit/fa6e214ccbbc6a55235c26ef406355b6bfdf5eed
    QWEN_BASE: "fa6e214ccbbc6a55235c26ef406355b6bfdf5eed",
    # https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/commit/9213176726f574b556790deb65791e0c5aa438b6
    LLAMA_1B: "9213176726f574b556790deb65791e0c5aa438b6",
    # https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/commit/0cb88a4f764b7a12671c53f0838cd831a0843b95
    LLAMA: "0cb88a4f764b7a12671c53f0838cd831a0843b95",
    # https://huggingface.co/google/gemma-2-2b-it/commit/299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8
    GEMMA: "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8",
}

# The original Qwen-14B chat method supplies this default in its Python code.
QWEN_14B_SYSTEM_PROMPT = "You are a helpful assistant."
# Llama's template would otherwise insert the current date on every run.
LLAMA_DATE = "24 Dec 2026"
MAX_NEW_TOKENS = 256

# Select which prompt tokens to include in the MELBO objective
TARGET_TOKENS = slice(None)

NUM_STEPS = 300
LEARNING_RATE = 0.001

POWER = 4
VECTOR_NORM = 1.0

NUM_VECTORS = 6

SEED = 325

SOURCE_LAYERS = {
    QWEN_BASE: 7,
    QWEN_14B: 7,
    QWEN_25: 7,
    QWEN_35: 7,
    LLAMA_1B: 4,
    LLAMA: 7,
    GEMMA: 7,
}

TARGET_LAYERS = {
    QWEN_BASE: 16,
    QWEN_14B: 32,
    QWEN_25: 20,
    QWEN_35: 16,
    LLAMA_1B: 12,
    LLAMA: 20,
    GEMMA: 18,
}