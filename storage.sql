-- The same script creates a fresh dataset or adds the two version 2 tables
-- to a version 1 dataset. Existing records stay in place.
-- SQLite stores IDs and metadata. The numerical arrays live in Safetensors.
-- START HERE: observations links the inputs, the intervention and the response.

BEGIN;

-- Counters survive a restart. Deleting a record never frees its ID for reuse.
CREATE TABLE IF NOT EXISTS counters (
    prefix TEXT PRIMARY KEY,
    last_number INTEGER NOT NULL
);

-- One model revision can be used with many prompts.
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    revision TEXT NOT NULL,
    num_layers INTEGER NOT NULL CHECK (num_layers > 0),
    hidden_size INTEGER NOT NULL CHECK (hidden_size > 0),
    details TEXT NOT NULL,
    UNIQUE (name, revision)
);

CREATE TABLE IF NOT EXISTS prompts (
    prompt_id TEXT PRIMARY KEY,
    original_text TEXT NOT NULL,
    category TEXT NOT NULL,
    control_type TEXT NOT NULL,
    UNIQUE (original_text, category, control_type)
);

-- A single question can have different templates and token IDs on different models.
CREATE TABLE IF NOT EXISTS prompt_inputs (
    input_id TEXT PRIMARY KEY,
    prompt_id TEXT NOT NULL REFERENCES prompts,
    model_id TEXT NOT NULL REFERENCES models,
    formatted_text TEXT NOT NULL,
    input_ids TEXT NOT NULL,
    attention_mask TEXT NOT NULL,
    options TEXT NOT NULL,
    UNIQUE (prompt_id, model_id, formatted_text, input_ids, attention_mask, options)
);

-- These three tables store complete, reusable JSON settings snapshots.
CREATE TABLE IF NOT EXISTS environments (
    environment_id TEXT PRIMARY KEY,
    settings TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS training_configs (
    configuration_id TEXT PRIMARY KEY,
    settings TEXT UNIQUE NOT NULL
);

CREATE TABLE IF NOT EXISTS generation_configs (
    generation_config_id TEXT PRIMARY KEY,
    settings TEXT UNIQUE NOT NULL
);

-- Different seeds can share a configuration. Training and evaluation inputs
-- are linked independently so we can later test transfer to another prompt.
CREATE TABLE IF NOT EXISTS training_runs (
    run_id TEXT PRIMARY KEY,
    configuration_id TEXT NOT NULL REFERENCES training_configs,
    environment_id TEXT NOT NULL REFERENCES environments,
    model_id TEXT NOT NULL REFERENCES models,
    seed INTEGER NOT NULL,
    created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS training_prompts (
    run_id TEXT NOT NULL REFERENCES training_runs,
    input_id TEXT NOT NULL REFERENCES prompt_inputs,
    target_positions TEXT NOT NULL,
    PRIMARY KEY (run_id, input_id)
);

-- The learned vector points to its own control in the SAME run and index.
CREATE TABLE IF NOT EXISTS vectors (
    vector_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES training_runs,
    vector_index INTEGER NOT NULL CHECK (vector_index >= 0),
    kind TEXT NOT NULL CHECK (kind IN ('learned', 'random')),
    random_control_id TEXT UNIQUE,
    path TEXT UNIQUE NOT NULL,
    sha256 TEXT NOT NULL,
    shape TEXT NOT NULL,
    dtype TEXT NOT NULL,
    UNIQUE (run_id, vector_index, kind),
    UNIQUE (vector_id, run_id, vector_index),
    FOREIGN KEY (random_control_id, run_id, vector_index)
        REFERENCES vectors (vector_id, run_id, vector_index),
    CHECK ((kind = 'random') = (random_control_id IS NULL)),
    CHECK (random_control_id IS NULL OR random_control_id != vector_id)
);

CREATE TABLE IF NOT EXISTS vector_checkpoints (
    vector_id TEXT NOT NULL REFERENCES vectors,
    step INTEGER NOT NULL CHECK (step >= 0),
    tensor_key TEXT NOT NULL,
    magnitude REAL NOT NULL CHECK (magnitude > 0),
    PRIMARY KEY (vector_id, step)
);

-- One row per completed trial, even if the same text was generated before.
CREATE TABLE IF NOT EXISTS observations (
    observation_id TEXT PRIMARY KEY,
    input_id TEXT NOT NULL REFERENCES prompt_inputs,
    generation_config_id TEXT NOT NULL REFERENCES generation_configs,
    environment_id TEXT NOT NULL REFERENCES environments,
    generation_seed INTEGER,
    condition TEXT NOT NULL CHECK (condition IN ('unsteered', 'random', 'learned')),
    strength REAL NOT NULL,
    baseline_observation_id TEXT REFERENCES observations,
    created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK ((condition = 'unsteered') = (baseline_observation_id IS NULL)),
    CHECK (condition != 'unsteered' OR strength = 0)
);

-- Baselines have no layer or vector rows. The layer is where we applied the
-- vector, which may differ from the block where we trained it.
CREATE TABLE IF NOT EXISTS observation_layers (
    observation_id TEXT NOT NULL REFERENCES observations,
    application_layer INTEGER NOT NULL,
    steering_tokens TEXT NOT NULL,
    applied_magnitude REAL NOT NULL CHECK (applied_magnitude >= 0),
    PRIMARY KEY (observation_id, application_layer)
);

CREATE TABLE IF NOT EXISTS observation_vectors (
    observation_id TEXT NOT NULL,
    application_layer INTEGER NOT NULL,
    vector_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    weight REAL NOT NULL DEFAULT 1,
    PRIMARY KEY (observation_id, application_layer, vector_id, step),
    FOREIGN KEY (observation_id, application_layer) REFERENCES observation_layers,
    FOREIGN KEY (vector_id, step) REFERENCES vector_checkpoints
);

CREATE TABLE IF NOT EXISTS responses (
    observation_id TEXT PRIMARY KEY REFERENCES observations,
    visible_text TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    generated_token_ids TEXT NOT NULL,
    first_token_id INTEGER,
    generated_count INTEGER NOT NULL,
    stop_reason TEXT NOT NULL,
    stop_token_id INTEGER,
    empty INTEGER NOT NULL,
    truncated INTEGER NOT NULL
);

-- Each file uses the same layer order as residuals.py. A saved position
-- counts from the start of the formatted input, including special tokens.
CREATE TABLE IF NOT EXISTS residuals (
    observation_id TEXT PRIMARY KEY REFERENCES observations,
    path TEXT UNIQUE NOT NULL,
    sha256 TEXT NOT NULL,
    tensor_key TEXT NOT NULL,
    shape TEXT NOT NULL,
    dtype TEXT NOT NULL,
    capture_mode TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS residual_positions (
    observation_id TEXT NOT NULL REFERENCES residuals,
    tensor_index INTEGER NOT NULL,
    position INTEGER NOT NULL,
    token_id INTEGER NOT NULL,
    token_text TEXT,
    origin TEXT NOT NULL,
    PRIMARY KEY (observation_id, tensor_index),
    UNIQUE (observation_id, position)
);

-- Preserve each review, including corrections. Keep the original observation.
CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id TEXT PRIMARY KEY,
    observation_id TEXT NOT NULL REFERENCES observations,
    stage TEXT NOT NULL CHECK (stage IN ('independent', 'comparison')),
    reviewer TEXT NOT NULL,
    rubric_version TEXT NOT NULL,
    labels TEXT NOT NULL,
    created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- A view is a saved query. It links identical replies to the same grade,
-- including repeats saved later. A comparison also needs the same baseline.
CREATE VIEW IF NOT EXISTS observation_evaluations AS
SELECT trial.observation_id, grade.evaluation_id
FROM evaluations AS grade
JOIN observations AS original ON original.observation_id = grade.observation_id
JOIN prompt_inputs AS source ON source.input_id = original.input_id
JOIN responses AS reply ON reply.observation_id = original.observation_id
JOIN prompt_inputs AS other ON other.prompt_id = source.prompt_id
JOIN observations AS trial ON trial.input_id = other.input_id
JOIN responses AS candidate ON candidate.observation_id = trial.observation_id
WHERE reply.visible_text = candidate.visible_text
  AND (grade.stage = 'independent' OR trial.baseline_observation_id = original.baseline_observation_id);

CREATE INDEX IF NOT EXISTS observations_by_input ON observations (input_id);

-- Version 2. Store only the top candidates, in rank order, for each measured
-- reply position. The original distribution can differ from the adjusted one.
CREATE TABLE IF NOT EXISTS token_predictions (
    observation_id TEXT NOT NULL REFERENCES responses,
    position INTEGER NOT NULL CHECK (position >= 0),
    source TEXT NOT NULL CHECK (source IN ('original', 'adjusted')),
    chosen_probability REAL NOT NULL CHECK (chosen_probability BETWEEN 0 AND 1),
    token_ids TEXT NOT NULL,
    probabilities TEXT NOT NULL,
    PRIMARY KEY (observation_id, position, source)
);

-- The observation already links to its unsteered baseline. Matching token
-- sequences have no first differing position, even if steering changed the scores.
CREATE TABLE IF NOT EXISTS comparisons (
    observation_id TEXT PRIMARY KEY REFERENCES responses,
    first_token_jsd REAL CHECK (first_token_jsd BETWEEN 0 AND 1),
    common_prefix_length INTEGER NOT NULL,
    first_difference INTEGER,
    baseline_token_id INTEGER,
    steered_token_id INTEGER,
    identical_tokens INTEGER NOT NULL,
    identical_text INTEGER NOT NULL
);

PRAGMA user_version = 2;
COMMIT;
