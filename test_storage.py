"""Run with python -m unittest -v test_storage in a PyTorch + Safetensors environment.

Start with setUp() and test_round_trip() to see one complete storage example.
All IDs and tensors are invented. Each test gets an empty temporary folder.
"""

from pathlib import Path
import sqlite3
import tempfile
import unittest

import torch

from storage import Storage, checkpoint_steps


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = Storage(self.root, environment={"device": "cpu", "purpose": "test"})
        self.addCleanup(self.store.close)

        # 1. A tiny fictional model with two transformer blocks and width two.
        self.model = self.store.save_model("dummy", "rev-1", num_layers=2, hidden_size=2)
        self.prompt = self.store.save_prompt("What's 1 + 1?", category="arithmetic")
        self.input = self.store.save_input(
            self.prompt, self.model, "User: What's 1 + 1?\nAssistant:", [5, 8, 10]
        )

        # 2. A single training run. No optimizer or language model runs here.
        self.training = {
            "source_layer": 0, "target_layer": 1, "target_tokens": "all",
            "optimizer": "AdamW", "learning_rate": 0.001, "power": 4,
            "steps": 300, "vector_norm": 1.0, "num_vectors": 1, "orthogonality": "strict",
        }
        self.run_id = self.store.save_training_run(self.input, self.training, seed=325)

        # 3. Pretend the vector gradually turned from [1, 0] to [0, 1].
        self.control = torch.tensor([1.0, 0.0])
        self.checkpoints = {}
        for step in checkpoint_steps(300):
            direction = torch.tensor([300.0 - step, float(step)])
            self.checkpoints[step] = direction / direction.norm()
        self.scores = torch.linspace(1.0, 2.0, 301)
        self.learned_id, self.random_id = self.store.save_vector_pair(
            self.run_id, 0, self.checkpoints, self.control, self.scores
        )

        # 4. One shared baseline. Rows are the embedding and the two block outputs.
        self.generation = {"do_sample": False, "max_new_tokens": 8, "eos_token_id": [9, 99]}
        self.reply = dict(visible_text="2", raw_text="2<end>", generated_token_ids=[3, 9],
                          stop_reason="eos")
        self.base = torch.tensor([[1., 0.], [2., 0.], [4., 0.]])
        self.baseline_id = self.store.save_observation(
            self.input, self.generation, self.base, token_texts=[":"], **self.reply
        )

    def test_round_trip(self):
        # The random trial happens to produce the same reply as the baseline.
        random = self.base.clone()
        random[1:, 0] += 0.5
        random_trial = self.store.save_observation(
            self.input, self.generation, random, vector_id=self.random_id,
            baseline_observation_id=self.baseline_id, strength=0.5, **self.reply
        )

        learned = self.base.clone()
        learned[1, 1] = 0.5
        learned[2, 1] = 1.0
        learned_trial = self.store.save_observation(
            self.input, self.generation, learned, vector_id=self.learned_id,
            baseline_observation_id=self.baseline_id, strength=0.5,
            visible_text="Two", raw_text="Two<end>", generated_token_ids=[7, 9], stop_reason="eos"
        )

        # Reopen at a different location to catch absolute paths and in-memory state.
        self.store.close()
        moved = self.root / "restored"
        moved.mkdir()
        for folder in ("database", "vectors", "residuals"):
            (self.root / folder).rename(moved / folder)
        restored = Storage(moved)
        self.addCleanup(restored.close)
        restored.check_dataset()

        # Follow the learned observation back to the baseline, control and training run.
        trial = restored.load_observation(learned_trial)
        baseline = restored.load_observation(trial["baseline_observation_id"])
        control = restored.load_observation(random_trial)
        run = restored.load_training_run(trial["run_id"])
        self.assertEqual(trial["random_control_id"], control["vector_id"])
        self.assertEqual(control["baseline_observation_id"], self.baseline_id)
        self.assertEqual(baseline["condition"], "unsteered")
        self.assertEqual(control["condition"], "random")
        self.assertEqual(trial["condition"], "learned")
        self.assertEqual(trial["input"]["original_text"], "What's 1 + 1?")
        self.assertEqual(trial["input"]["input_ids"], [5, 8, 10])
        self.assertEqual(baseline["positions"][0]["position"], 2)
        self.assertEqual(trial["generated_token_ids"], [7, 9])
        self.assertEqual(trial["first_token_id"], 7)
        self.assertEqual(trial["stop_token_id"], 9)
        self.assertEqual(trial["visible_text"], "Two")
        self.assertAlmostEqual(trial["applied_magnitude"], 0.5, places=6)
        self.assertEqual(trial["step"], 300)
        self.assertEqual(trial["generation_settings"], self.generation)
        self.assertEqual(run["settings"], self.training)
        self.assertEqual(run["seed"], 325)
        self.assertEqual(run["environment"]["device"], "cpu")

        self.assertEqual(len(list(moved.rglob("*.safetensors"))), 5)
        self.assertEqual(len(self.checkpoints), 11)
        for step, expected in self.checkpoints.items():
            actual = restored.load_vector(self.learned_id, step)
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(restored.load_vector(self.random_id), self.control))
        self.assertTrue(torch.equal(restored.load_objectives(self.learned_id), self.scores))
        for record, expected in [(baseline, self.base), (control, random), (trial, learned)]:
            self.assertEqual(record["residuals"].dtype, torch.float32)
            self.assertTrue(torch.equal(record["residuals"], expected))

        # The last row changed from [4, 0] to [4, 1]. The difference has length
        # 1 and the baseline has length 4. The common reference score is 25%.
        original = baseline["residuals"][-1]
        difference = trial["residuals"][-1] - original
        self.assertEqual((difference.norm() / original.norm()).item(), 0.25)

    def test_reuse_settings_across_seeds_but_keep_distinct_trials(self):
        settings = dict(reversed(list(self.training.items())))
        other = self.store.save_training_run(self.input, settings, seed=326)
        first = self.store.load_training_run(self.run_id)
        second = self.store.load_training_run(other)
        self.assertNotEqual(self.run_id, other)
        self.assertEqual(first["configuration_id"], second["configuration_id"])
        self.assertEqual(second["seed"], 326)
        repeat = self.store.save_observation(self.input, self.generation, self.base, **self.reply)
        self.assertNotEqual(repeat, self.baseline_id)

    def test_selected_tokens_and_negative_steering(self):
        data = torch.stack([self.base, self.base], dim=1).double()
        new_id = self.store.save_observation(
            self.input, self.generation, data, positions=[2, 3], token_texts=[":", "2"],
            strength=-0.5, vector_id=self.learned_id, step=25,
            baseline_observation_id=self.baseline_id, **self.reply
        )
        trial = self.store.load_observation(new_id)
        self.assertEqual(trial["step"], 25)
        self.assertEqual(trial["strength"], -0.5)
        self.assertAlmostEqual(trial["applied_magnitude"], 0.5, places=6)
        self.assertEqual(trial["positions"][1]["origin"], "generated")
        self.assertEqual(trial["positions"][1]["token_id"], 3)
        self.assertEqual(trial["residuals"].dtype, torch.float32)
        self.assertTrue(torch.equal(trial["residuals"], data.float()))
        self.store.check_dataset()

    def test_token_slice_and_short_run(self):
        settings = dict(self.training, target_tokens=slice(-2, None), steps=3)
        run = self.store.save_training_run(self.input, settings)
        record = self.store.load_training_run(run)
        self.assertEqual(record["target_positions"], [1, 2])
        self.assertEqual(record["settings"], settings)
        self.assertEqual(checkpoint_steps(3), [0, 1, 3])

    def test_orthogonality_check(self):
        # Here both learned vectors point in the same direction on purpose.
        run = self.store.save_training_run(self.input, dict(self.training, num_vectors=2))
        for index in range(2):
            self.store.save_vector_pair(run, index, self.checkpoints, self.control, self.scores)
        with self.assertRaises(AssertionError):
            self.store.check_dataset()

    def test_zero_strength_retains_its_vector_link(self):
        zero = self.store.save_observation(
            self.input, self.generation, self.base, vector_id=self.learned_id,
            baseline_observation_id=self.baseline_id, strength=0, **self.reply
        )
        trial = self.store.load_observation(zero)
        self.assertEqual(trial["vector_id"], self.learned_id)
        self.assertEqual(trial["applied_magnitude"], 0)
        self.assertTrue(torch.equal(trial["residuals"], self.base))
        # A zero-strength trial is still a trial, so it cannot be a parent baseline.
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.store.save_observation(self.input, self.generation, self.base,
                                        vector_id=self.random_id, baseline_observation_id=zero,
                                        **self.reply)

    def test_repeated_replies_share_only_applicable_reviews(self):
        metadata = dict(stage="independent", rubric_version="test")
        for reviewer, label in [("AI", "partial"), ("human", "present")]:
            self.store.save_evaluation(self.baseline_id, reviewer=reviewer,
                                       labels={"target": label}, **metadata)
        paired = self.store.save_observation(
            self.input, self.generation, self.base, vector_id=self.random_id,
            baseline_observation_id=self.baseline_id, **self.reply
        )
        self.store.save_evaluation(paired, stage="comparison", rubric_version="test",
                                   reviewer="human", labels={"change": "none"})
        reviews = self.store.load_evaluations(paired)
        self.assertEqual([r["reviewer"] for r in reviews], ["AI", "human", "human"])
        self.assertEqual(reviews[0]["labels"]["target"], "partial")
        self.assertEqual(len(self.store.load_evaluations(self.baseline_id)), 2)

        # An identical answer to a different question must have a separate grade.
        other = self.store.save_prompt("What is 3 - 1?", category="arithmetic")
        new_input = self.store.save_input(other, self.model, "What is 3 - 1?", [4])
        different = self.store.save_observation(new_input, self.generation, self.base, **self.reply)
        self.assertEqual(self.store.load_evaluations(different), [])

    def test_reject_mismatched_baseline(self):
        other = self.store.save_input(self.prompt, self.model, "Other template", [42])
        changed = dict(self.generation, max_new_tokens=4)
        for input_id, settings, seed in [(other, self.generation, None),
                                         (self.input, changed, None),
                                         (self.input, self.generation, 9)]:
            with self.assertRaisesRegex(ValueError, "baseline"):
                self.store.save_observation(
                    input_id, settings, self.base, generation_seed=seed, vector_id=self.learned_id,
                    baseline_observation_id=self.baseline_id, **self.reply
                )

    def test_reject_wrong_revision_and_missing_checkpoint(self):
        other_model = self.store.save_model("dummy", "rev-2", 2, 2)
        other = self.store.save_input(self.prompt, other_model, "Other input", [42])
        parent = self.store.save_observation(other, self.generation, self.base, **self.reply)
        with self.assertRaisesRegex(ValueError, "revision"):
            self.store.save_observation(
                other, self.generation, self.base, vector_id=self.learned_id,
                baseline_observation_id=parent, **self.reply
            )
        with self.assertRaises(ValueError):
            self.store.load_vector(self.learned_id, step=19)

    def test_reject_incomplete_or_invalid_training(self):
        run = self.store.save_training_run(self.input, self.training)
        missing = self.checkpoints.copy()
        del missing[5]
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.store.save_vector_pair(run, 0, missing, self.control, self.scores)
        with self.assertRaisesRegex(ValueError, "shape"):
            self.store.save_vector_pair(run, 0, self.checkpoints, self.control, self.scores[:-1])
        # The random file is written first. A bad learned vector must undo it.
        invalid = self.checkpoints.copy()
        invalid[300] = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, "magnitude"):
            self.store.save_vector_pair(run, 0, invalid, self.control, self.scores)
        self.assertEqual(len(list((self.root / "vectors").iterdir())), 2)
        self.store.save_vector_pair(run, 0, self.checkpoints, self.control, self.scores)
        self.store.check_dataset()

    def test_reject_bad_residuals_without_partial_records(self):
        for invalid in [torch.ones(2, 2), torch.full((3, 2), float("nan"))]:
            with self.assertRaises(ValueError):
                self.store.save_observation(self.input, self.generation, invalid, **self.reply)
        for table in ("observations", "responses", "residuals"):
            count = self.store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            self.assertEqual(count, 1)
        self.store.check_dataset()

    def test_reject_bad_token_metadata(self):
        with self.assertRaisesRegex(ValueError, "mask"):
            self.store.save_input(self.prompt, self.model, "test", [11, 0], attention_mask=[1, 0])
        with self.assertRaisesRegex(ValueError, "stop token"):
            self.store.save_observation(self.input, self.generation, self.base,
                                        **dict(self.reply, generated_token_ids=[5, 6]))

    def test_empty_and_truncated_replies_are_valid_trials(self):
        empty = self.store.save_observation(
            self.input, self.generation, self.base, visible_text="", raw_text="<end>",
            generated_token_ids=[99], stop_reason="eos"
        )
        short = self.store.save_observation(
            self.input, dict(self.generation, max_new_tokens=1), self.base,
            visible_text="2", raw_text="2", generated_token_ids=[3], stop_reason="length"
        )
        self.assertTrue(self.store.load_observation(empty)["empty"])
        self.assertTrue(self.store.load_observation(short)["truncated"])

    def test_no_silent_overwrite_or_duplicate_pair(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.save_vector_pair(self.run_id, 0, self.checkpoints, self.control, self.scores)
        self.assertEqual(len(list((self.root / "vectors").iterdir())), 2)
        self.store.check_dataset()

    def test_detect_wrong_metadata(self):
        # Change a database field without changing the tensor file.
        with self.store.db:
            self.store.db.execute("UPDATE residual_positions SET token_id = 45")
        with self.assertRaisesRegex(ValueError, "residual token"):
            self.store.check_dataset()

    def test_detect_damaged_file(self):
        path = self.root / "residuals" / f"{self.baseline_id}.safetensors"
        path.write_bytes(b"damaged dummy data")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            self.store.check_dataset()


if __name__ == "__main__":
    unittest.main()
