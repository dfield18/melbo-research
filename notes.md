melbo.py discovers the vectors, while inference.py and residuals.py help us understand what those vectors do.

| File | Main purpose | Key functions |
|---|---|---|
| `config.py` | Stores model settings and experimental hyperparameters. | Configuration variables |
| `models.py` | Loads the pretrained model and tokenizer, freezes model weights and configures generation settings. | `load_model()` |
| `prompts.py` | Converts a plain-text prompt into the format expected by each model. | `format_prompt()` |
| `inference.py` | Tokenizes the formatted prompt, generates a response and converts it back into readable text. | `generate()`, `generate_token_ids()` |
| `residuals.py` | Extracts the model's internal residual stream at every layer. | `get_residuals()`, `capture_final_residual()` |
| `melbo.py` | Discovers steering vectors that maximize changes in the model's internal activations. | `train_vectors()`, `train_vector()`, `calculate_objective()` and others |


How everything connects
                     config.py
                  Model settings
                  Hyperparameters
                         │
                         ▼
                     models.py
              Load model and tokenizer
                         │
                         ▼
                     prompts.py
                  Format the prompt
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
    inference.py    residuals.py     melbo.py
          │              │              │
          ▼              ▼              ▼
     Generate       Extract raw      Discover
     responses       residuals       steering
                                      vectors




steering.py
    ├── models.py
    │     └── load_model()
    ├── prompts.py
    │     └── format_prompt()
    ├── melbo.py
    │     └── get_source_layer()
    ├── inference.py
    │     └── generate()
    └── residuals.py
          └── get_residuals()