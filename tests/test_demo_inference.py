from contextlib import redirect_stderr
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from adaptive import estimate_macs
from demo_inference import (
    format_result,
    load_models,
    load_threshold,
    main,
    run_demo,
)
from model import ModulationCNN


class FixedLogitModel(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.input_lengths = []
        self.inputs = []

    def forward(self, inputs):
        self.input_lengths.append(inputs.shape[1])
        self.inputs.append(inputs.detach().clone())
        return self.logits.expand(inputs.shape[0], -1)


class DemoInferenceTests(unittest.TestCase):
    def setUp(self):
        self.short_model = FixedLogitModel([2.0, 0.0, -1.0])
        self.long_model = FixedLogitModel([0.0, 4.0, 0.0])
        self.short_confidence = float(
            torch.softmax(self.short_model.logits, dim=0).max().item()
        )

    @staticmethod
    def _checkpoint_payload(input_key, state_dict=None):
        if state_dict is None:
            state_dict = ModulationCNN().state_dict()
        return {
            "model_state_dict": state_dict,
            "config": {
                "seed": 2026,
                "windows_per_pair": 1000,
                "snr_values": [-10, -5, 0, 5, 10, 15, 20],
                "window_length": 128,
            },
            "input_key": input_key,
        }

    def _run_cli_error(self, short_path, long_path):
        stderr = StringIO()
        with patch("demo_inference.SHORT_CHECKPOINT", short_path), patch(
            "demo_inference.LONG_CHECKPOINT", long_path
        ), patch(
            "sys.argv",
            [
                "demo_inference.py",
                "--modulation",
                "BPSK",
                "--snr",
                "0",
            ],
        ), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                main()
        self.assertEqual(raised.exception.code, 2)
        return stderr.getvalue()

    def test_checkpoint_loading_uses_existing_validated_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            short_path = Path(directory) / "short.pt"
            long_path = Path(directory) / "long.pt"
            short_state = ModulationCNN().state_dict()
            long_state = ModulationCNN().state_dict()
            torch.save(
                self._checkpoint_payload("X_short", short_state),
                short_path,
            )
            torch.save(
                self._checkpoint_payload("X", long_state),
                long_path,
            )

            with patch("demo_inference.SHORT_CHECKPOINT", short_path), patch(
                "demo_inference.LONG_CHECKPOINT", long_path
            ):
                short_model, long_model = load_models()

        self.assertFalse(short_model.training)
        self.assertFalse(long_model.training)
        self.assertEqual(short_model.features[0].in_channels, 2)
        for name, saved_parameter in short_state.items():
            torch.testing.assert_close(
                short_model.state_dict()[name], saved_parameter
            )
        for name, saved_parameter in long_state.items():
            torch.testing.assert_close(
                long_model.state_dict()[name], saved_parameter
            )

    def test_missing_checkpoint_has_clear_error(self):
        output = self._run_cli_error(
            Path("missing-short-checkpoint.pt"),
            Path("missing-long-checkpoint.pt"),
        )
        self.assertIn("Required model checkpoint(s) not found", output)

    def test_invalid_checkpoint_structure_has_cli_error_and_cause(self):
        with tempfile.TemporaryDirectory() as directory:
            short_path = Path(directory) / "short.pt"
            long_path = Path(directory) / "long.pt"
            payload = self._checkpoint_payload("X_short")
            del payload["input_key"]
            torch.save(payload, short_path)
            torch.save(self._checkpoint_payload("X"), long_path)

            with patch("demo_inference.SHORT_CHECKPOINT", short_path), patch(
                "demo_inference.LONG_CHECKPOINT", long_path
            ):
                with self.assertRaisesRegex(
                    ValueError, "Invalid checkpoint structure"
                ) as raised:
                    load_models()
            self.assertIsInstance(raised.exception.__cause__, KeyError)

            output = self._run_cli_error(short_path, long_path)
            self.assertIn("Invalid checkpoint structure", output)

    def test_incompatible_checkpoint_weights_have_cli_error_and_cause(self):
        with tempfile.TemporaryDirectory() as directory:
            short_path = Path(directory) / "short.pt"
            long_path = Path(directory) / "long.pt"
            incompatible_state = ModulationCNN().state_dict()
            incompatible_state["classifier.weight"] = torch.zeros(2, 32)
            torch.save(
                self._checkpoint_payload("X_short", incompatible_state),
                short_path,
            )
            torch.save(self._checkpoint_payload("X"), long_path)

            with patch("demo_inference.SHORT_CHECKPOINT", short_path), patch(
                "demo_inference.LONG_CHECKPOINT", long_path
            ):
                with self.assertRaisesRegex(
                    ValueError, "Incompatible model weights"
                ) as raised:
                    load_models()
            self.assertIsInstance(raised.exception.__cause__, RuntimeError)

            output = self._run_cli_error(short_path, long_path)
            self.assertIn("Incompatible model weights", output)

    def test_loads_selected_threshold_from_decision_file(self):
        with tempfile.TemporaryDirectory() as directory:
            threshold_path = Path(directory) / "threshold.json"
            threshold_path.write_text(
                json.dumps({"selected": {"threshold": 0.4200258255004883}}),
                encoding="utf-8",
            )
            with patch("demo_inference.THRESHOLD_FILE", threshold_path):
                self.assertEqual(load_threshold(), 0.4200258255004883)

    def test_probabilities_confidence_and_threshold_boundary(self):
        threshold = self.short_confidence
        result = run_demo(
            "BPSK", 0.0, 2026, self.short_model, self.long_model, threshold
        )
        expected = torch.softmax(self.short_model.logits, dim=0).numpy()

        np.testing.assert_allclose(
            list(result.probabilities.values()), expected, rtol=1e-6
        )
        self.assertAlmostEqual(result.confidence, float(expected.max()), places=6)
        self.assertFalse(result.fallback)
        self.assertEqual(self.short_model.input_lengths, [32])
        self.assertEqual(self.long_model.input_lengths, [])
        self.assertEqual(result.final_prediction, result.short_prediction)
        self.assertEqual(result.estimated_macs, estimate_macs(32))

    def test_fallback_below_threshold_uses_128_samples(self):
        result = run_demo(
            "QPSK",
            0.0,
            2026,
            self.short_model,
            self.long_model,
            self.short_confidence + 0.001,
        )

        self.assertTrue(result.fallback)
        self.assertEqual(self.short_model.input_lengths, [32])
        self.assertEqual(self.long_model.input_lengths, [128])
        self.assertEqual(result.long_prediction, "QPSK")
        self.assertEqual(result.final_prediction, "QPSK")
        self.assertEqual(
            result.estimated_macs, estimate_macs(32) + estimate_macs(128)
        )

    def test_same_seed_reproduces_demo_result(self):
        for seed in (42, 42, 43):
            run_demo(
                "16-QAM", 15.0, seed, self.short_model, self.long_model, 1.0
            )

        generated_windows = [
            inputs[0].numpy() for inputs in self.long_model.inputs
        ]
        np.testing.assert_array_equal(generated_windows[0], generated_windows[1])
        self.assertFalse(
            np.array_equal(generated_windows[0], generated_windows[2])
        )

    def test_output_format_explains_truth_and_estimated_compute(self):
        result = run_demo(
            "BPSK", -10.0, 2026, self.short_model, self.long_model, 0.0
        )
        output = format_result(result)

        self.assertIn("True modulation (simulation only): BPSK", output)
        self.assertIn(
            "This is one synthetic inference example, not an aggregate accuracy measurement.",
            output,
        )
        self.assertIn("Short-model class probabilities:", output)
        self.assertIn("  BPSK", output)
        self.assertIn("  QPSK", output)
        self.assertIn("  16-QAM", output)
        self.assertIn("Fallback occurred: NO (confidence >= threshold)", output)
        self.assertIn("Long-model prediction: not run", output)
        self.assertIn("Estimated MACs for this inference path: 54,368", output)
        self.assertIn("not measured hardware latency or energy", output)
        self.assertIn("a real receiver does not know it", output)


if __name__ == "__main__":
    unittest.main()
