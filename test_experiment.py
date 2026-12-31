"""CPU-only checks for the pipeline. No downloaded weights, network or GPU.

Run python -m unittest -v test_storage test_experiment from the MELBO folder.
The stand-ins below do tiny pieces of arithmetic. The optimizer, temporary
bias, residual hook, checkpoint capture and SQLite writes are the real code.
"""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import BatchEncoding, GenerationConfig

import config
from experiment import first_token_jsd, run_experiment
from inference import generate, generate_details
from melbo import calculate_objective, get_target_residual, train_vectors
from storage import Storage, checkpoint_steps


class DummyTokenizer:
    # Use the real formatting branch with invented token IDs.
    name_or_path = config.QWEN_25

    def apply_chat_template(self, messages, **options):
        return messages[-1]["content"] + " Assistant:"

    def __call__(self, text, **options):
        # Stop ID 3 also appears in the prompt. Only new tokens should stop a reply.
        return BatchEncoding({"input_ids": torch.tensor([[3, 0]]),
                              "attention_mask": torch.ones(1, 2, dtype=torch.long)})

    def decode(self, ids, skip_special_tokens=True):
        words = ["a", "b", "<end>", "<stop>"]
        return "".join(words[i] for i in ids if not skip_special_tokens or i < 2)


class DummyBackbone(torch.nn.Module):
    """Each block adds only its bias. Final normalization deliberately changes the result."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for _ in range(2):
            block = torch.nn.Module()
            block.mlp = torch.nn.Module()
            block.mlp.down_proj = torch.nn.Linear(4, 4, bias=False)
            block.mlp.down_proj.weight.data.zero_()
            self.layers.append(block)
        self.norm = torch.nn.LayerNorm(4)

    def forward(self, input_ids, **options):
        state = torch.nn.functional.one_hot(input_ids, num_classes=4).float()
        states = []
        for block in self.layers:
            states.append(state)
            state = state + block.mlp.down_proj(state)
        states.append(self.norm(state))
        return SimpleNamespace(hidden_states=states)


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(model_type="dummy", hidden_size=4, num_hidden_layers=2,
                                      max_position_embeddings=512)
        self.generation_config = GenerationConfig(eos_token_id=[2, 3], repetition_penalty=2.0)
        self.model = DummyBackbone()
        self.eval()
        self.requires_grad_(False)
        self.calls = 0
        self.fail_on_call = None

    def generate(self, input_ids, **options):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("Simulated generation failure")

        # The first raw prediction favors 'a'. Penalizing that repeated token
        # makes 'b' win in the unsteered trial. The next prediction ends the reply.
        state = self.model(input_ids).hidden_states[1][:, -1, :]
        raw = state + torch.tensor([[1.0, 1.5, -3.0, -3.0]])
        adjusted = raw.clone()
        adjusted[:, 0] /= 2
        stop = torch.tensor([[0.0, 0.0, 0.0, 5.0]])
        limit = options["max_new_tokens"]
        scores = [adjusted, stop][:limit]
        generated = torch.stack([s.argmax(dim=-1) for s in scores], dim=1)
        ids = torch.cat([input_ids, generated], dim=1)
        if options.get("return_dict_in_generate"):
            return SimpleNamespace(sequences=ids, logits=[raw, stop][:limit], scores=scores)
        return ids


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.model = DummyModel()
        self.tokenizer = DummyTokenizer()
        self.projection = self.model.model.layers[0].mlp.down_proj
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_pilot(self, **options):
        return run_experiment(self.model, self.tokenizer, self.root, "Test", category="dummy",
                              source_layer=0, target_layer=1, **options)

    def test_default_pilot(self):
        run_id, ids = self.run_pilot()
        self.assertEqual(len(ids), 3)
        self.assertEqual(self.model.calls, 3)
        self.assertIsNone(self.projection.bias)

        # Reopen the database. Each trial should point back to the same prompt.
        store = Storage(self.root)
        self.addCleanup(store.close)
        baseline, random, learned = [store.load_observation(i) for i in ids]
        self.assertEqual(learned["run_id"], run_id)
        self.assertEqual(learned["random_control_id"], random["vector_id"])
        self.assertEqual(baseline["generated_token_ids"], [1, 3])
        self.assertEqual(baseline["raw_text"], "b<stop>")
        self.assertEqual(baseline["visible_text"], "b")
        self.assertEqual(baseline["stop_reason"], "eos")
        self.assertEqual(baseline["stop_token_id"], 3)
        self.assertEqual(baseline["input"]["input_ids"], [3, 0])
        self.assertEqual(baseline["generation_settings"]["repetition_penalty"], 2.0)
        self.assertEqual(baseline["residuals"].shape, (3, 4))
        self.assertEqual(baseline["generation_settings"]["prediction_top_n"], 10)
        self.assertEqual([p["source"] for p in baseline["predictions"]], ["original", "adjusted"])
        self.assertEqual([p["position"] for p in baseline["predictions"]], [0, 0])
        self.assertIsNone(baseline["comparison"])

        # Both conditions must change the raw residual by their exact applied bias.
        # Row 0 is upstream of steering and must remain unchanged.
        for trial in (random, learned):
            self.assertEqual(trial["baseline_observation_id"], ids[0])
            self.assertGreater(trial["comparison"]["first_token_jsd"], 0)
            vector = store.load_vector(trial["vector_id"])
            change = trial["residuals"] - baseline["residuals"]
            torch.testing.assert_close(change[0], torch.zeros(4))
            torch.testing.assert_close(change[-1], vector)

        # Recompute the objective at every checkpoint. This catches off-by-one
        # errors and accidental reuse of the final vector for earlier steps.
        vector_id = learned["vector_id"]
        history = store.load_objectives(vector_id)
        self.assertEqual(len(history), 301)
        self.assertEqual(len(checkpoint_steps(300)), 11)
        inputs = torch.tensor([baseline["input"]["input_ids"]])
        initial = get_target_residual(self.model, inputs, 1)
        for step in checkpoint_steps(300):
            vector = store.load_vector(vector_id, step)
            expected = calculate_objective(initial + vector, initial, power=4)
            torch.testing.assert_close(history[step], expected)
        self.assertTrue(torch.equal(store.load_vector(vector_id, 0),
                                    store.load_vector(random["vector_id"])))
        self.assertGreater(history[-1], history[0])
        store.check_dataset()

    def test_generation_and_probabilities(self):
        # The old interface still returns a string, even after we request more detail here.
        inputs = self.tokenizer("Test")
        reply, settings, first = generate_details(
            self.model, self.tokenizer, inputs, max_new_tokens=2, top_n=2, all_steps=True
        )
        self.assertEqual(generate(self.model, self.tokenizer, "Test"), reply["visible_text"])
        self.assertEqual(reply["stop_reason"], "eos")  # Stop ID at the length limit.
        self.assertTrue(settings["output_scores"])
        self.assertEqual(settings["pad_token_id"], 2)
        original, adjusted, stop = reply["predictions"]
        self.assertEqual(original["token_ids"], [0, 1])
        self.assertEqual(adjusted["token_ids"], [1, 0])
        self.assertEqual(stop["position"], 1)
        self.assertEqual(stop["token_ids"][0], 3)

        # Keep the probability of 'b' even though it was the runner-up before adjustment.
        expected = torch.tensor([2., 1.5, -3., -3.]).softmax(dim=0)
        torch.testing.assert_close(first, expected)
        self.assertAlmostEqual(original["chosen_probability"], expected[1].item())
        self.assertGreater(adjusted["chosen_probability"], original["chosen_probability"])
        self.assertLess(sum(original["probabilities"]), 1)  # The two omitted IDs have mass.

        short, _, _ = generate_details(self.model, self.tokenizer, inputs, max_new_tokens=1)
        self.assertEqual(short["generated_token_ids"], [1])
        self.assertEqual(short["stop_reason"], "length")

    def test_two_pairs_at_zero_and_negative_strength(self):
        run_id, ids = self.run_pilot(steps=3, num_vectors=2, strengths=[0, -0.5],
                                     target_tokens=slice(-1, None), top_n=2, all_steps=True)
        self.assertEqual(len(ids), 9)  # One baseline plus 2 pairs x 2 vectors x 2 strengths.
        store = Storage(self.root)
        self.addCleanup(store.close)
        self.assertEqual(store.load_training_run(run_id)["target_positions"], [1])
        baseline = store.load_observation(ids[0])
        vectors = set()
        for obs_id in ids[1:]:
            trial = store.load_observation(obs_id)
            vectors.add(trial["vector_id"])
            self.assertEqual(trial["baseline_observation_id"], ids[0])
            self.assertEqual([p["position"] for p in trial["predictions"]], [0, 0, 1])
            vector = store.load_vector(trial["vector_id"])
            change = trial["residuals"][-1] - baseline["residuals"][-1]
            torch.testing.assert_close(change, vector * trial["strength"])
            if trial["strength"] == 0:
                self.assertTrue(trial["comparison"]["identical_tokens"])
                self.assertIsNone(trial["comparison"]["first_difference"])
                self.assertEqual(trial["comparison"]["first_token_jsd"], 0)
        self.assertEqual(len(vectors), 4)

    def test_failure_removes_bias_and_keeps_baseline(self):
        self.model.fail_on_call = 2  # Fail on the first steered call.
        with self.assertRaisesRegex(RuntimeError, "Simulated"):
            self.run_pilot(steps=1)
        self.assertIsNone(self.projection.bias)
        store = Storage(self.root)
        self.addCleanup(store.close)
        rows = store.db.execute("SELECT condition FROM observations").fetchall()
        self.assertEqual([row["condition"] for row in rows], ["unsteered"])
        self.assertEqual(len(list((self.root / "residuals").glob("*.safetensors"))), 1)
        store.check_dataset()

    def test_optional_checkpoints_preserve_training(self):
        options = dict(source_layer=0, target_layer=1, num_vectors=2, steps=3)
        usual = train_vectors(self.model, self.tokenizer, "Test", **options)
        detailed = train_vectors(self.model, self.tokenizer, "Test", return_checkpoints=True, **options)
        self.assertEqual(len(usual), 3)
        torch.testing.assert_close(usual, detailed[:3], rtol=0, atol=0)
        second = detailed[3][1]
        self.assertEqual(list(second), [0, 1, 3])
        # The second starting vector is perpendicular to the first learned vector.
        self.assertAlmostEqual(second[0].dot(usual[0][0]).item(), 0, places=5)

    def test_immediate_stop_preserves_raw_token(self):
        # A reply with no visible text can still contain a real stop token.
        stop = torch.tensor([[0., 0., 8., 0.]])
        output = SimpleNamespace(sequences=torch.tensor([[3, 0, 2]]), logits=[stop], scores=[stop])
        with patch.object(self.model, "generate", return_value=output):
            _, ids = self.run_pilot(steps=1)
        store = Storage(self.root)
        self.addCleanup(store.close)
        trial = store.load_observation(ids[0])
        self.assertTrue(trial["empty"])
        self.assertFalse(trial["truncated"])
        self.assertEqual(trial["first_token_id"], 2)
        self.assertEqual(trial["stop_token_id"], 2)
        self.assertEqual(trial["raw_text"], "<end>")

    def test_reject_bad_inputs_before_running(self):
        with self.assertRaisesRegex(ValueError, "context limit"):
            self.run_pilot(max_new_tokens=511)
        with self.assertRaisesRegex(ValueError, "strength"):
            self.run_pilot(strengths=[float("nan")])
        self.model.config._commit_hash = "unexpected"
        with self.assertRaisesRegex(ValueError, "revision"):
            self.run_pilot()
        self.assertEqual(self.model.calls, 0)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_first_differing_token(self):
        # The control has the same first token but a different stop ID.
        stop = torch.tensor([[0., 0., 8., 0.]])
        first = torch.tensor([[0., 4., 0., 0.]])
        baseline = self.model.generate(torch.tensor([[3, 0]]), max_new_tokens=2,
                                       return_dict_in_generate=True)
        control = SimpleNamespace(sequences=torch.tensor([[3, 0, 1, 2]]),
                                  logits=[first, stop], scores=[first, stop])
        with patch.object(self.model, "generate", side_effect=[baseline, control, baseline]):
            _, ids = self.run_pilot(steps=1)
        store = Storage(self.root)
        self.addCleanup(store.close)
        comparison = store.load_observation(ids[1])["comparison"]
        self.assertEqual(comparison["common_prefix_length"], 1)
        self.assertEqual(comparison["first_difference"], 1)
        self.assertEqual(comparison["baseline_token_id"], 3)
        self.assertEqual(comparison["steered_token_id"], 2)
        self.assertTrue(comparison["identical_text"])
        self.assertFalse(comparison["identical_tokens"])

    def test_failed_vector_save_can_be_retried(self):
        # Start with a successful pilot. The next run fails while saving pair 2.
        self.run_pilot(steps=1)
        files = set(self.root.rglob("*.safetensors"))
        # Three files are created before the final vector in pair 2 fails.
        # Simulate that failure by rejecting the fourth Safetensors serialization.
        with patch("storage.save", side_effect=[b"one", b"two", b"three", OSError("Disk write failed")]):
            with self.assertRaisesRegex(OSError, "Disk write"):
                self.run_pilot(steps=1, num_vectors=2)
        self.assertEqual(set(self.root.rglob("*.safetensors")), files)
        self.run_pilot(steps=1, num_vectors=2)
        store = Storage(self.root)
        self.addCleanup(store.close)
        count = store.db.execute("SELECT count(*) FROM training_runs").fetchone()[0]
        self.assertEqual(count, 2)
        store.check_dataset()

    def test_detect_incorrect_records(self):
        # Change just one field at a time without touching the tensor files.
        self.run_pilot(steps=3)
        store = Storage(self.root)
        self.addCleanup(store.close)
        cases = [
            "UPDATE vector_checkpoints SET tensor_key='step_0' WHERE step=3",
            "UPDATE training_prompts SET target_positions='[200]'",
            "UPDATE prompt_inputs SET attention_mask='[1,0]'",
            "UPDATE responses SET stop_token_id=100",
            "UPDATE residual_positions SET origin='generated'",
            "UPDATE comparisons SET first_difference=300",
            "DELETE FROM comparisons",
            "UPDATE token_predictions SET chosen_probability=0.99",
            "DELETE FROM token_predictions",
        ]
        for statement in cases:
            with self.subTest(statement=statement):
                store.db.execute(statement)
                try:
                    with self.assertRaises(ValueError):
                        store.check_dataset()
                finally:
                    store.db.rollback()
        store.check_dataset()

    def test_reject_inconsistent_response_before_commit(self):
        _, ids = self.run_pilot(steps=1)
        store = Storage(self.root)
        self.addCleanup(store.close)
        baseline = store.load_observation(ids[0])
        prediction = baseline["predictions"][0]
        prediction["chosen_probability"] = 0.99
        arguments = dict(input_id=baseline["input_id"], generation_settings=baseline["generation_settings"],
                         residuals=baseline["residuals"], visible_text="b", raw_text="b<stop>",
                         generated_token_ids=[1, 3], predictions=[prediction])
        with self.assertRaisesRegex(ValueError, "Stop reason"):
            store.save_observation(**arguments, stop_reason="empty")
        with self.assertRaisesRegex(ValueError, "probability"):
            store.save_observation(**arguments, stop_reason="eos")
        self.assertEqual(len(list((self.root / "residuals").iterdir())), 3)
        store.check_dataset()

    def test_jsd_endpoints(self):
        left = torch.tensor([1., 0.])
        right = torch.tensor([0., 1.])
        self.assertEqual(first_token_jsd(left, left), 0)
        self.assertEqual(first_token_jsd(left, right), 1)
        self.assertIsNone(first_token_jsd(None, right))


if __name__ == "__main__":
    unittest.main()
