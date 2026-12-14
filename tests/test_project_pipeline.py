import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from dataset import WINDOW_LENGTHS, build_dataset
from evaluate import classification_metrics
from model import ModulationCNN
from run_experiment import run_pipeline
from signals import add_awgn, generate_bpsk


class SharedPrefixDatasetTests(unittest.TestCase):
    def test_windows_are_exact_prefixes_and_realizations_are_split_once(self):
        dataset = build_dataset(seed=91, windows_per_pair=20)
        identifiers = {}
        for split_name, split in dataset.items():
            for length in WINDOW_LENGTHS:
                np.testing.assert_array_equal(
                    split[f"X_{length}"], split["X"][:, :length, :]
                )
            for realization_id in split["realization_id"]:
                self.assertNotIn(realization_id, identifiers)
                identifiers[realization_id] = split_name
        self.assertEqual(len(identifiers), 3 * 7 * 20)
        self.assertEqual(
            set(identifiers.values()), {"train", "validation", "test"}
        )

    def test_same_seed_reproduces_all_realizations_and_splits(self):
        first = build_dataset(seed=2026, windows_per_pair=20)
        second = build_dataset(seed=2026, windows_per_pair=20)
        for split_name in first:
            for key in (
                "X",
                "X_16",
                "X_32",
                "X_64",
                "X_128",
                "X_short",
                "y",
                "snr_db",
                "realization_id",
            ):
                np.testing.assert_array_equal(
                    first[split_name][key], second[split_name][key]
                )

    def test_awgn_measured_snr_matches_requested_value(self):
        clean = generate_bpsk(np.random.default_rng(7).integers(0, 2, size=100_000))
        for requested_snr in (-5, 0, 15):
            noisy = add_awgn(clean, requested_snr, np.random.default_rng(8))
            measured_snr = 10 * np.log10(
                np.mean(np.sum(clean**2, axis=1))
                / np.mean(np.sum((noisy - clean) ** 2, axis=1))
            )
            self.assertAlmostEqual(measured_snr, requested_snr, delta=0.1)


class MetricsAndModelTests(unittest.TestCase):
    def test_each_window_model_returns_three_logits(self):
        model = ModulationCNN().eval()
        with torch.no_grad():
            for length in WINDOW_LENGTHS:
                self.assertEqual(
                    tuple(model(torch.zeros(2, length, 2)).shape), (2, 3)
                )

    def test_metrics_match_hand_computed_example(self):
        metrics = classification_metrics(
            np.array([0, 0, 1, 1, 2]),
            np.array([0, 1, 1, 2, 2]),
        )
        self.assertEqual(metrics["accuracy"], 0.6)
        np.testing.assert_array_equal(
            metrics["confusion_matrix"]["counts"],
            [[1, 1, 0], [0, 1, 1], [0, 0, 1]],
        )
        np.testing.assert_allclose(
            metrics["confusion_matrix"]["normalized"],
            [[0.5, 0.5, 0], [0, 0.5, 0.5], [0, 0, 1]],
        )
        self.assertAlmostEqual(metrics["per_class"]["BPSK"]["precision"], 1.0)
        self.assertAlmostEqual(metrics["per_class"]["BPSK"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["BPSK"]["f1"], 2 / 3)
        self.assertAlmostEqual(metrics["per_class"]["QPSK"]["precision"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["QPSK"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["QPSK"]["f1"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["16-QAM"]["precision"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["16-QAM"]["recall"], 1.0)
        self.assertAlmostEqual(metrics["per_class"]["16-QAM"]["f1"], 2 / 3)


class FullPipelineSmokeTests(unittest.TestCase):
    def test_tiny_end_to_end_run_trains_evaluates_and_rechecks(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            run_dir = run_pipeline(
                Path(temporary_dir) / "run",
                seed=35,
                epochs=1,
                windows_per_pair=20,
                batch_size=64,
                learning_rate=0.001,
                command="pytest tiny smoke run",
            )
            manifest = json.loads((run_dir / "run_manifest.json").read_text())
            metrics = json.loads(
                (run_dir / "evaluation" / "test_metrics.json").read_text()
            )
            reproducibility = json.loads(
                (run_dir / "evaluation_reproducibility.json").read_text()
            )

            self.assertEqual(len(manifest["commit_hash"]), 40)
            self.assertEqual(manifest["command"], "pytest tiny smoke run")
            self.assertEqual(len(manifest["checkpoints"]), 4)
            self.assertTrue((run_dir / "training.log").is_file())
            self.assertTrue((run_dir / "evaluation.log").is_file())
            self.assertTrue(reproducibility["checkpoint_evaluation_reproduced"])
            self.assertEqual(
                set(metrics["strategies"]),
                {"16", "32", "64", "128", "adaptive"},
            )
            self.assertTrue(
                (run_dir / "evaluation" / "confusion_matrices_counts.png").is_file()
            )
            self.assertTrue(
                (run_dir / "evaluation" / "per_class_metrics.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
