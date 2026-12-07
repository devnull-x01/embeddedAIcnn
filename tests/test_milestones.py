import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import dataset as dataset_module
from dataset import build_dataset
from model import ModulationCNN
from signals import (
    add_awgn,
    generate_16qam,
    generate_bpsk,
    generate_qpsk,
)
from train import _loader, _validation_accuracy, train_model


class SignalTests(unittest.TestCase):
    def test_constellations_and_validation(self):
        np.testing.assert_array_equal(
            generate_bpsk([0, 1, 1, 0]),
            [[1, 0], [-1, 0], [-1, 0], [1, 0]],
        )
        np.testing.assert_allclose(
            generate_qpsk([0, 1]),
            [[1 / np.sqrt(2), -1 / np.sqrt(2)]],
        )
        np.testing.assert_allclose(
            generate_16qam([0, 0, 1, 1]),
            [[-3 / np.sqrt(10), 1 / np.sqrt(10)]],
        )

        qpsk = generate_qpsk(np.array([[a, b] for a in (0, 1) for b in (0, 1)]).ravel())
        qam = generate_16qam(
            np.array(
                [[a, b, c, d] for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)]
            ).ravel()
        )
        self.assertEqual(len(np.unique(qpsk, axis=0)), 4)
        self.assertEqual(len(np.unique(qam, axis=0)), 16)
        self.assertAlmostEqual(np.mean(np.sum(qpsk**2, axis=1)), 1.0)
        self.assertAlmostEqual(np.mean(np.sum(qam**2, axis=1)), 1.0)

        for function, value in (
            (generate_bpsk, [2]),
            (generate_qpsk, [[0, 1]]),
            (generate_qpsk, [0]),
            (generate_16qam, [0, 0, 0]),
        ):
            with self.assertRaises(ValueError):
                function(value)

    def test_awgn_is_repeatable_and_preserves_input(self):
        clean = generate_bpsk(np.tile([0, 1], 5000))
        original = clean.copy()
        noisy_a = add_awgn(clean, 0, np.random.default_rng(7))
        noisy_b = add_awgn(clean, 0, np.random.default_rng(7))
        np.testing.assert_array_equal(noisy_a, noisy_b)
        np.testing.assert_array_equal(clean, original)
        self.assertEqual(noisy_a.shape, clean.shape)
        for target in (0, 20):
            noisy = add_awgn(clean, target, np.random.default_rng(8))
            measured = 10 * np.log10(
                np.mean(np.sum(clean**2, axis=1))
                / np.mean(np.sum((noisy - clean) ** 2, axis=1))
            )
            self.assertLess(abs(measured - target), 0.15)


class DatasetTests(unittest.TestCase):
    def test_small_split_integrity_and_reproducibility(self):
        first = build_dataset(seed=11, windows_per_pair=20)
        second = build_dataset(seed=11, windows_per_pair=20)
        all_windows = []
        for name, expected_count in (("train", 14), ("validation", 3), ("test", 3)):
            split = first[name]
            all_windows.append(split["X"].reshape(len(split["X"]), -1))
            for key in ("X", "X_short", "y", "snr_db"):
                np.testing.assert_array_equal(split[key], second[name][key])
            self.assertEqual(split["X"].shape, (expected_count * 21, 128, 2))
            self.assertEqual(split["X_short"].shape, (expected_count * 21, 32, 2))
            np.testing.assert_array_equal(split["X_short"], split["X"][:, :32, :])
            pairs = list(zip(split["y"], split["snr_db"]))
            self.assertEqual(len(set(pairs)), 21)
            self.assertTrue(all(pairs.count(pair) == expected_count for pair in set(pairs)))
            self.assertEqual(len(np.unique(split["X"].reshape(len(pairs), -1), axis=0)), len(pairs))
        combined = np.concatenate(all_windows)
        self.assertEqual(len(np.unique(combined, axis=0)), len(combined))

    def test_labels_and_snr_remain_aligned_after_shuffle(self):
        def traceable_window(modulation, snr_db, window_length, rng):
            label = dataset_module.MODULATION_LABELS[modulation]
            return np.full((window_length, 2), label * 100 + snr_db, dtype=float)

        with patch.object(dataset_module, "generate_window", side_effect=traceable_window):
            data = build_dataset(seed=4, windows_per_pair=20)
        for split in data.values():
            for window, label, snr in zip(split["X"], split["y"], split["snr_db"]):
                self.assertTrue(np.all(window == label * 100 + snr))


class ModelAndTrainingTests(unittest.TestCase):
    def test_logits_loss_step_and_eval(self):
        model = ModulationCNN()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        labels = torch.tensor([1], dtype=torch.int64)
        for sample_count in (32, 128):
            logits = model(torch.randn(1, sample_count, 2))
            self.assertEqual(tuple(logits.shape), (1, 3))
            self.assertTrue(torch.isfinite(logits).all())

        inputs = torch.randn(1, 32, 2)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        logits = model(inputs)
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))

        split = {
            "X_short": np.random.default_rng(1).normal(size=(2, 32, 2)).astype(np.float32),
            "y": np.array([0, 1], dtype=int),
        }
        eval_model = ModulationCNN()
        initial = [parameter.detach().clone() for parameter in eval_model.parameters()]
        accuracy = _validation_accuracy(
            eval_model,
            _loader(split, "X_short", batch_size=1, shuffle=False),
            torch.device("cpu"),
        )
        self.assertGreaterEqual(accuracy, 0)
        self.assertFalse(eval_model.training)
        for old, new in zip(initial, eval_model.parameters()):
            torch.testing.assert_close(old, new)

    def test_checkpoint_records_selected_epoch_and_reloads(self):
        dataset = build_dataset(seed=3, windows_per_pair=20, snr_values=(20,))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.pt"
            model, best_accuracy = train_model(
                dataset["train"],
                dataset["validation"],
                "X_short",
                epochs=2,
                batch_size=64,
                learning_rate=0.001,
                device=torch.device("cpu"),
                checkpoint_path=path,
                config={
                    "seed": 3,
                    "windows_per_pair": 20,
                    "snr_values": [20],
                    "window_length": 128,
                },
            )
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["input_key"], "X_short")
            self.assertIn("epoch", checkpoint)
            self.assertAlmostEqual(checkpoint["best_validation_accuracy"], best_accuracy)
            self.assertEqual(checkpoint["config"]["seed"], 3)
            self.assertEqual(checkpoint["config"]["snr_values"], [20])
            self.assertEqual(checkpoint["config"]["window_length"], 128)
            reloaded = ModulationCNN()
            reloaded.load_state_dict(checkpoint["model_state_dict"])
            actual = _validation_accuracy(
                reloaded,
                _loader(dataset["validation"], "X_short", 64, False),
                torch.device("cpu"),
            )
            self.assertAlmostEqual(actual, best_accuracy)
            self.assertEqual(model.training, False)


if __name__ == "__main__":
    unittest.main()
