"""Save and reload completed MELBO trials without loading a language model.

Use Storage(data_dir) with a separate, private dataset folder. The example in
test_storage.py uses a temporary directory and tiny, invented CPU tensors.
Start with setUp() and test_round_trip() there to follow one prompt.

Read this file in order or jump to the numbered sections.
1. Save the model, original question and exact tokenized input.
2. Record the training settings and seed.
3. Save one learned vector with its random control and objective history.
4. Save a baseline, then the trials that used it for comparison.
5. Keep independent and comparative reviews.
6. Run check_dataset() to verify a completed dataset.

Requires Python 3.10+, SQLite 3.35+, torch and safetensors.

SQLite (storage.sql) links the records. Safetensors stores the actual numbers.
This first version handles one training prompt, one target and one applied
vector per trial. It does not train vectors or contact GitHub or RunPod.
"""

import hashlib
import json
import math
import platform
import sqlite3
from pathlib import Path

import torch
from safetensors.torch import load, save

import config


# Step 0 is the initial vector. Always include the final step, even for short runs.
def checkpoint_steps(steps: int) -> list[int]:
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    schedule = [0, 1, 5, 10, 25, 50, 100, 150, 200, 250, 300]
    return [step for step in schedule if step < steps] + [steps]


def _json(value):
    # Sorting the keys gives identical settings the same ID regardless of key order.
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _check_ids(ids):
    # Expect one flat list of token IDs, with no model batch dimension.
    if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected a list of nonnegative token IDs")


def _fp32(tensor, shape):
    if not tensor.is_floating_point() or tuple(tensor.shape) != shape:
        raise ValueError(f"Expected a floating-point tensor with shape {shape}")
    # Keep saved values independent of the GPU and the training graph.
    result = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not torch.isfinite(result).all():
        raise ValueError("Tensor contains NaN or infinity")
    return result


class Storage:
    """One dataset folder and its database connection. Call close() when done."""

    def __init__(self, data_dir, *, environment=None):
        self.root = Path(data_dir).resolve()
        for folder in ("database", "vectors", "residuals"):
            (self.root / folder).mkdir(mode=0o700, parents=True, exist_ok=True)

        # "with self.db" commits a successful write or rolls back all its SQL on error.
        self.db = sqlite3.connect(self.root / "database/melbo.db")
        self.db.row_factory = sqlite3.Row  # Look up columns by name.
        self.db.execute("PRAGMA foreign_keys = ON")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            schema = Path(__file__).with_name("storage.sql")
            self.db.executescript(schema.read_text(encoding="utf-8"))
        elif version != 1:
            self.close()
            raise ValueError(f"Unsupported dataset version {version}")

        # The experiment runner can supply its GPU, code commit and other details.
        self.environment = {"python": platform.python_version(), "torch": torch.__version__}
        self.environment.update(environment or {})

    def close(self):
        self.db.close()

    def _one(self, sql, *values):
        row = self.db.execute(sql, values).fetchone()
        if row is None:
            raise ValueError(f"Record not found for {values}")
        return dict(row)

    def _new_id(self, prefix):
        # SQLite increments the counter in the same transaction as the new row.
        row = self.db.execute("""
            INSERT INTO counters VALUES (?, 1)
            ON CONFLICT(prefix) DO UPDATE SET last_number = last_number + 1
            RETURNING last_number
        """, (prefix,)).fetchone()
        width = {"M": 3, "ENV": 3, "O": 6}.get(prefix, 5)
        return prefix + str(row[0]).zfill(width)

    def _reuse(self, table, id_column, prefix, **fields):
        """Find an exact match, or insert a new row and return its permanent ID."""
        # Only this module supplies column and table names. All user data goes
        # through SQL placeholders, including prompts containing quotation marks.
        where = " AND ".join(f"{name} = ?" for name in fields)
        query = f"SELECT {id_column} FROM {table} WHERE {where}"
        values = tuple(fields.values())
        existing = self.db.execute(query, values).fetchone()
        if existing:
            return existing[0]

        new_id = self._new_id(prefix)
        columns = ", ".join(fields)
        slots = ", ".join("?" for name in fields)
        self.db.execute(f"INSERT INTO {table} ({id_column}, {columns}) VALUES (?, {slots})",
                        (new_id, *values))
        return new_id

    def _environment_id(self):
        return self._reuse("environments", "environment_id", "ENV",
                           settings=_json(self.environment))

    # 1. Record what went into the model.

    def save_model(self, name, revision, num_layers, hidden_size, *, details=None):
        if type(num_layers) is not int or type(hidden_size) is not int:
            raise ValueError("Model dimensions must be integers")
        if not name or not revision:
            raise ValueError("Supply the model name and its pinned revision")
        with self.db:
            return self._reuse("models", "model_id", "M", name=name, revision=revision,
                               num_layers=num_layers, hidden_size=hidden_size,
                               details=_json(details or {}))

    def save_prompt(self, text, *, category, control_type="non-control"):
        if not text.strip():
            raise ValueError("Prompt cannot be blank")
        with self.db:
            return self._reuse("prompts", "prompt_id", "P", original_text=text,
                               category=category, control_type=control_type)

    def save_input(self, prompt_id, model_id, formatted_text, input_ids, *,
                   attention_mask=None, options=None):
        """Save the exact tokenized prompt. The current residual code excludes padding."""
        _check_ids(input_ids)
        if not input_ids or not formatted_text:
            raise ValueError("Expected a nonempty input")
        mask = [1] * len(input_ids)
        if attention_mask is not None and attention_mask != mask:
            raise ValueError("Expected one unpadded prompt with a matching attention mask")
        with self.db:
            return self._reuse("prompt_inputs", "input_id", "I", prompt_id=prompt_id,
                               model_id=model_id, formatted_text=formatted_text,
                               input_ids=_json(input_ids), attention_mask=_json(mask),
                               options=_json(options or {}))

    def load_input(self, input_id):
        row = self._one("""
            SELECT * FROM prompt_inputs JOIN prompts USING (prompt_id)
            JOIN models USING (model_id) WHERE input_id = ?
        """, input_id)
        for field in ("input_ids", "attention_mask", "options", "details"):
            row[field] = json.loads(row[field])
        return row

    # 2. A new run is a new execution, even if its settings and seed are identical.

    def save_training_run(self, input_id, settings, *, seed=config.SEED):
        """Supply the settings actually used, including any overrides of config.py.

        Use source_layer, target_layer, steps, vector_norm and num_vectors.
        Additional settings such as learning_rate and power are saved as supplied.
        """
        prompt = self.load_input(input_id)
        settings = settings.copy()  # Leave the caller's settings unchanged.
        settings.setdefault("orthogonality", "strict")
        if "seed" in settings:
            raise ValueError("Pass seed separately from the training configuration")
        source, target = settings["source_layer"], settings["target_layer"]
        if type(source) is not int or type(target) is not int:
            raise ValueError("Block indices must be integers")
        if not 0 <= source < target < prompt["num_layers"]:
            raise ValueError("The target block must exist and follow the source block")
        if settings["vector_norm"] <= 0:
            raise ValueError("The configured vector magnitude must be positive")
        count = settings["num_vectors"]
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive number of vectors")
        if settings["orthogonality"] == "strict" and count > prompt["hidden_size"]:
            raise ValueError("Too many orthogonal vectors for this hidden size")
        checkpoint_steps(settings["steps"])  # Check the schedule before saving.

        # Keep the rule in the shared config and its actual positions with this prompt.
        # A Python slice (as used by config.TARGET_TOKENS) needs a JSON representation.
        selection = settings.get("target_tokens", config.TARGET_TOKENS)
        positions = list(range(len(prompt["input_ids"])))
        if isinstance(selection, slice):
            positions = positions[selection]
            settings["target_tokens"] = {"slice": [selection.start, selection.stop, selection.step]}
        elif selection != "all":
            _check_ids(selection)
            if any(i >= len(positions) for i in selection):
                raise ValueError("Training position outside the prompt")
            positions = selection
        if not positions:
            raise ValueError("No training tokens selected")

        with self.db:
            config_id = self._reuse("training_configs", "configuration_id", "C",
                                    settings=_json(settings))
            run_id = self._new_id("T")
            self.db.execute("""
                INSERT INTO training_runs (run_id, configuration_id, environment_id, model_id, seed)
                VALUES (?, ?, ?, ?, ?)
            """, (run_id, config_id, self._environment_id(), prompt["model_id"], seed))
            self.db.execute("INSERT INTO training_prompts VALUES (?, ?, ?)",
                            (run_id, input_id, _json(positions)))
        return run_id

    def load_training_run(self, run_id):
        row = self._one("""
            SELECT training_runs.*, input_id, target_positions, hidden_size,
                   training_configs.settings, environments.settings AS environment
            FROM training_runs JOIN training_prompts USING (run_id)
            JOIN models USING (model_id) JOIN training_configs USING (configuration_id)
            JOIN environments USING (environment_id) WHERE run_id = ?
        """, run_id)
        row["settings"] = json.loads(row["settings"])
        row["target_positions"] = json.loads(row["target_positions"])
        selection = row["settings"]["target_tokens"]
        if isinstance(selection, dict):
            row["settings"]["target_tokens"] = slice(*selection["slice"])
        row["environment"] = json.loads(row["environment"])
        return row

    # 3. Files and SQLite are separate. Track only files we created so a failed
    #    database transaction can safely undo its own file writes.

    def _write(self, path, tensors, created):
        data = save(tensors)
        file = self.root / path
        with file.open("xb") as output:  # Never overwrite another trial's data.
            created.append(file)
            output.write(data)
        return hashlib.sha256(data).hexdigest()

    def _read(self, row):
        file = (self.root / row["path"]).resolve()
        if not file.is_relative_to(self.root):
            raise ValueError("Tensor path points outside the dataset")
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Checksum mismatch for {row['path']}")
        tensors = load(data)
        for key, tensor in tensors.items():
            if tensor.dtype != torch.float32 or row["dtype"] != "float32":
                raise ValueError(f"Expected FP32 in {file.name}")
            if key != "objectives" and list(tensor.shape) != json.loads(row["shape"]):
                raise ValueError(f"Shape mismatch in {file.name}")
        return tensors

    def save_vector_pair(self, run_id, vector_index, checkpoints, random_vector, objectives):
        """Save one complete pair. Return (learned ID, random control ID).

        checkpoints maps update numbers to vectors. objectives contains the
        score at every step, including the score before any optimizer update.
        """
        run = self.load_training_run(run_id)
        settings = run["settings"]
        steps = settings["steps"]
        if type(vector_index) is not int or not 0 <= vector_index < settings["num_vectors"]:
            raise ValueError("Vector index outside the training run")
        _check_ids(list(checkpoints))
        if sorted(checkpoints) != checkpoint_steps(steps):
            raise ValueError("Missing or unexpected checkpoint steps")
        scores = _fp32(torch.as_tensor(objectives), (steps + 1,))

        created = []
        try:
            with self.db:
                learned_id = self._new_id("V")
                random_id = self._new_id("V")
                # The control must exist before the learned row can refer to it.
                self._save_vector(run, vector_index, random_id, {0: random_vector}, created)
                self._save_vector(run, vector_index, learned_id, checkpoints, created,
                                  control_id=random_id, scores=scores)
        except BaseException:
            for file in created:
                file.unlink(missing_ok=True)
            raise
        return learned_id, random_id

    def _save_vector(self, run, index, vector_id, checkpoints, created, *,
                     control_id=None, scores=None):
        kind = "random" if control_id is None else "learned"
        path = f"vectors/{vector_id}.safetensors"
        shape = (run["hidden_size"],)
        tensors = {}
        rows = []
        for step, vector in checkpoints.items():
            key = f"step_{step}"
            vector = _fp32(vector, shape)
            magnitude = vector.norm().item()
            if not math.isclose(magnitude, run["settings"]["vector_norm"], rel_tol=1e-5):
                raise ValueError(f"Unexpected vector magnitude at step {step}")
            tensors[key] = vector.clone()  # Checkpoints can be views into one array.
            rows.append((vector_id, step, key, magnitude))

        if scores is not None:
            tensors["objectives"] = scores
        checksum = self._write(path, tensors, created)
        self.db.execute("""
            INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'float32')
        """, (vector_id, run["run_id"], index, kind, control_id, path, checksum, _json(shape)))
        self.db.executemany("INSERT INTO vector_checkpoints VALUES (?, ?, ?, ?)", rows)

    def _checkpoint(self, vector_id, step):
        # With no step selected, return the last saved vector. A control has step 0 only.
        return self._one("""
            SELECT * FROM vectors JOIN vector_checkpoints USING (vector_id)
            WHERE vector_id = ? AND (? IS NULL OR step = ?) ORDER BY step DESC LIMIT 1
        """, vector_id, step, step)

    def load_vector(self, vector_id, step=None):
        row = self._checkpoint(vector_id, step)
        return self._read(row)[row["tensor_key"]]

    def load_objectives(self, vector_id):
        row = self._checkpoint(vector_id, None)
        if row["kind"] == "random":
            raise ValueError("Random controls have no training history")
        return self._read(row)["objectives"]

    # 4. Link a generated reply and its raw residuals to the same trial.

    def save_observation(self, input_id, generation_settings, residuals, *,
                         visible_text, raw_text, generated_token_ids, stop_reason,
                         vector_id=None, baseline_observation_id=None, strength=None,
                         step=None, application_layer=None, generation_seed=None,
                         positions=None, token_texts=None):
        """Save one generation. Omit the vector and baseline IDs for an unsteered reply.

        Pass the effective generation settings, including max_new_tokens and
        eos_token_id. Use "eos" for a stop token and "length" for the token limit.
        The token IDs are the generated suffix only, including any stop token.
        Residuals default to the last prompt token. For a 3D capture, pass the
        absolute positions in the same order as the tensor's middle dimension.
        """
        prompt = self.load_input(input_id)
        _check_ids(generated_token_ids)
        limit = generation_settings.get("max_new_tokens")
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive max_new_tokens limit")
        if generation_settings.get("do_sample") and generation_seed is None:
            raise ValueError("Record the generation seed when sampling")

        if vector_id is None:
            if any(v is not None for v in (baseline_observation_id, step, application_layer)):
                raise ValueError("An unsteered trial has no parent baseline, checkpoint or layer")
            if strength not in (None, 0):
                raise ValueError("An unsteered trial must have zero strength")
            strength = 0.0
            condition = "unsteered"
        else:
            self._check_baseline(baseline_observation_id, input_id,
                                 generation_settings, generation_seed)
            vector = self._checkpoint(vector_id, step)
            run = self.load_training_run(vector["run_id"])
            if run["model_id"] != prompt["model_id"]:
                raise ValueError("The vector belongs to a different model revision")
            condition = vector["kind"]
            if application_layer is None:
                application_layer = run["settings"]["source_layer"]
            if (type(application_layer) is not int
                    or not 0 <= application_layer < prompt["num_layers"]):
                raise ValueError("Invalid application layer")
            strength = 1.0 if strength is None else strength
            magnitude = abs(strength) * vector["magnitude"]
            if not math.isfinite(magnitude):
                raise ValueError("Invalid steering strength")

        created = []
        try:
            with self.db:
                generation_id = self._reuse("generation_configs", "generation_config_id", "G",
                                            settings=_json(generation_settings))
                obs_id = self._new_id("O")
                self.db.execute("""
                    INSERT INTO observations
                        (observation_id, input_id, generation_config_id, environment_id,
                         generation_seed, condition, strength, baseline_observation_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (obs_id, input_id, generation_id, self._environment_id(),
                      generation_seed, condition, strength, baseline_observation_id))

                # Zero strength is a useful QA trial. Keep its link to the vector.
                if vector_id is not None:
                    self.db.execute("INSERT INTO observation_layers VALUES (?, ?, 'all', ?)",
                                    (obs_id, application_layer, magnitude))
                    self.db.execute("""
                        INSERT INTO observation_vectors VALUES (?, ?, ?, ?, 1)
                    """, (obs_id, application_layer, vector_id, vector["step"]))

                self._save_response(obs_id, visible_text, raw_text, generated_token_ids,
                                    stop_reason, generation_settings)
                self._save_residuals(obs_id, prompt, generated_token_ids, residuals,
                                     positions, token_texts, created)
        except BaseException:
            for file in created:
                file.unlink(missing_ok=True)
            raise
        return obs_id

    def _check_baseline(self, baseline_id, input_id, settings, seed):
        # Matching input_id covers model revision, formatting, token IDs and mask.
        baseline = self._one("""
            SELECT * FROM observations JOIN generation_configs USING (generation_config_id)
            WHERE observation_id = ?
        """, baseline_id)
        if (baseline["condition"] != "unsteered" or baseline["input_id"] != input_id
                or baseline["settings"] != _json(settings) or baseline["generation_seed"] != seed):
            raise ValueError("Expected an unsteered baseline with matching input and generation")

    def _save_response(self, obs_id, text, raw, ids, reason, settings):
        limit = settings["max_new_tokens"]
        if len(ids) > limit or (reason == "length" and len(ids) != limit):
            raise ValueError("Response length conflicts with the token limit")
        stops = settings.get("eos_token_id")
        if not isinstance(stops, list):
            stops = [stops]
        stop_id = ids[-1] if ids and ids[-1] in stops else None
        if any(token in stops for token in ids[:-1]):
            raise ValueError("Generated tokens continue after a stop token")
        if (reason == "eos") != (stop_id is not None):
            raise ValueError("Stop reason disagrees with the final stop token")

        self.db.execute("""
            INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (obs_id, text, raw, _json(ids), ids[0] if ids else None, len(ids),
              reason, stop_id, not text.strip(), reason == "length"))

    def _save_residuals(self, obs_id, prompt, generated, residuals, positions, pieces, created):
        # Row 0 is the input to block 0. The final row precedes final normalization.
        rows = prompt["num_layers"] + 1
        width = prompt["hidden_size"]
        prompt_length = len(prompt["input_ids"])
        tokens = prompt["input_ids"] + generated
        if positions is None:
            positions = [prompt_length - 1]
            shape = (rows, width)
            mode = "final_prompt"
        else:
            _check_ids(positions)
            if (not positions or max(positions) >= len(tokens)
                    or len(set(positions)) != len(positions)):
                raise ValueError("Expected unique in-range token positions")
            shape = (rows, len(positions), width)
            mode = "selected"
        if pieces is not None and len(pieces) != len(positions):
            raise ValueError("Supply one decoded token piece per saved position")

        path = f"residuals/{obs_id}.safetensors"
        tensor = _fp32(residuals, shape)
        checksum = self._write(path, {"residuals": tensor}, created)
        self.db.execute("""
            INSERT INTO residuals VALUES (?, ?, ?, 'residuals', ?, 'float32', ?)
        """, (obs_id, path, checksum, _json(shape), mode))
        for index, position in enumerate(positions):
            origin = "prompt" if position < prompt_length else "generated"
            piece = pieces[index] if pieces is not None else None
            self.db.execute("INSERT INTO residual_positions VALUES (?, ?, ?, ?, ?, ?)",
                            (obs_id, index, position, tokens[position], piece, origin))

    def load_observation(self, observation_id):
        """Read one complete trial. Leave other trials' tensors on disk."""
        row = self._one("""
            SELECT observations.*, responses.*, generation_configs.settings AS generation_settings,
                   environments.settings AS environment, application_layer, steering_tokens,
                   applied_magnitude, vector_id, step, weight, random_control_id, run_id
            FROM observations JOIN responses USING (observation_id)
            JOIN generation_configs USING (generation_config_id)
            JOIN environments USING (environment_id)
            LEFT JOIN observation_layers USING (observation_id)
            LEFT JOIN observation_vectors USING (observation_id, application_layer)
            LEFT JOIN vectors USING (vector_id)
            WHERE observations.observation_id = ?
        """, observation_id)
        for field in ("generated_token_ids", "generation_settings", "environment"):
            row[field] = json.loads(row[field])
        row["input"] = self.load_input(row["input_id"])
        row["positions"] = [dict(item) for item in self.db.execute("""
            SELECT * FROM residual_positions WHERE observation_id = ? ORDER BY tensor_index
        """, (observation_id,))]
        row["residuals"] = self.load_residuals(observation_id)
        return row

    def load_residuals(self, observation_id):
        row = self._one("SELECT * FROM residuals WHERE observation_id = ?", observation_id)
        return self._read(row)[row["tensor_key"]]

    # 5. Store supplied labels. Grading itself happens outside this module.

    def save_evaluation(self, observation_id, *, stage, reviewer, rubric_version, labels):
        """Append a review so a later correction preserves the earlier judgment."""
        if stage == "comparison":
            row = self._one("SELECT * FROM observations WHERE observation_id = ?", observation_id)
            if row["baseline_observation_id"] is None:
                raise ValueError("A comparison needs a baseline")
        with self.db:
            evaluation_id = self._new_id("E")
            self.db.execute("""
                INSERT INTO evaluations
                    (evaluation_id, observation_id, stage, reviewer, rubric_version, labels)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (evaluation_id, observation_id, stage, reviewer, rubric_version, _json(labels)))
        return evaluation_id

    def load_evaluations(self, observation_id):
        rows = self.db.execute("""
            SELECT evaluations.* FROM evaluations JOIN observation_evaluations USING (evaluation_id)
            WHERE observation_evaluations.observation_id = ? ORDER BY evaluations.rowid
        """, (observation_id,))
        reviews = []
        for row in rows:
            review = dict(row)
            review["labels"] = json.loads(review["labels"])
            reviews.append(review)
        return reviews

    # 6. Run this after a completed batch. Fail on the first inconsistency.

    def check_dataset(self):
        """Check SQLite links and read each tensor file back one at a time."""
        if self.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        if self.db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Broken database link")

        for row in self.db.execute("SELECT run_id FROM training_runs"):
            run = self.load_training_run(row["run_id"])
            # Check each group separately. A control can equal a learned vector.
            self._check_vectors(run, "learned")
            self._check_vectors(run, "random")

        for row in self.db.execute("SELECT observation_id FROM observations"):
            trial = self.load_observation(row["observation_id"])
            self._check_trial(trial)

    def _check_vectors(self, run, kind):
        settings = run["settings"]
        steps = checkpoint_steps(settings["steps"]) if kind == "learned" else [0]
        final_vectors = []
        for index in range(settings["num_vectors"]):
            record = self._one("""
                SELECT * FROM vectors WHERE run_id = ? AND vector_index = ? AND kind = ?
            """, run["run_id"], index, kind)
            data = self._read(record)
            if kind == "learned":
                _fp32(data["objectives"], (settings["steps"] + 1,))
            for step in steps:
                state = self._checkpoint(record["vector_id"], step)
                vector = _fp32(data[state["tensor_key"]], (run["hidden_size"],))
                norm = vector.norm().item()
                if not math.isclose(norm, settings["vector_norm"], rel_tol=1e-5):
                    raise ValueError(f"Unexpected vector norm in {record['vector_id']}")
                if not math.isclose(norm, state["magnitude"], rel_tol=1e-5):
                    raise ValueError(f"Incorrect recorded norm in {record['vector_id']}")
            final_vectors.append(data[f"step_{steps[-1]}"])

        # Unit vectors at right angles have a dot product of zero with each other.
        if settings["orthogonality"] == "strict":
            unit = torch.stack(final_vectors) / settings["vector_norm"]
            identity = torch.eye(len(unit))
            torch.testing.assert_close(unit @ unit.T, identity, atol=1e-5, rtol=1e-5)

    def _check_trial(self, trial):
        obs_id = trial["observation_id"]
        if trial["condition"] == "unsteered":
            if trial["vector_id"] is not None:
                raise ValueError(f"Unexpected steering on baseline {obs_id}")
        else:
            self._check_baseline(trial["baseline_observation_id"], trial["input_id"],
                                 trial["generation_settings"], trial["generation_seed"])
            vector = self._checkpoint(trial["vector_id"], trial["step"])
            applied = abs(trial["strength"]) * vector["magnitude"]
            if (trial["condition"] != vector["kind"]
                    or not math.isclose(applied, trial["applied_magnitude"])):
                raise ValueError(f"Incorrect steering metadata in {obs_id}")

        prompt = trial["input"]
        reply = trial["generated_token_ids"]
        first_id = reply[0] if reply else None
        if len(reply) != trial["generated_count"] or first_id != trial["first_token_id"]:
            raise ValueError(f"Incorrect response metadata in {obs_id}")

        tokens = prompt["input_ids"] + reply
        for item in trial["positions"]:
            if item["token_id"] != tokens[item["position"]]:
                raise ValueError(f"Wrong residual token in {obs_id}")

        rows = prompt["num_layers"] + 1
        width = prompt["hidden_size"]
        count = len(trial["positions"])
        residuals = trial["residuals"]
        if not count or (residuals.ndim == 2 and count != 1):
            raise ValueError(f"Wrong number of saved positions in {obs_id}")
        shape = (rows, width) if residuals.ndim == 2 else (rows, count, width)
        _fp32(residuals, shape)
