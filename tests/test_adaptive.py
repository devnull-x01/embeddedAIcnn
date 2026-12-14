import unittest
import numpy as np
import torch
from torch import nn
from adaptive import adaptive_predict, estimate_macs
from evaluate import _metrics, _thresholds
class FixedModel(nn.Module):
    def __init__(self, logits_by_row):
        super().__init__()
        self.logits_by_row = {
            float(row): torch.tensor(logits, dtype=torch.float32)
            for row, logits in logits_by_row.items()
        }
        self.seen_rows = []

    def forward(self, inputs):
        rows = inputs[:, 0, 0].tolist()
        self.seen_rows.extend(rows)
        return torch.stack([self.logits_by_row[row] for row in rows])


class AdaptiveInferenceTests(unittest.TestCase):
    def setUp(self):
        self.windows = np.zeros((4, 128, 2), dtype=np.float32)
        self.windows[:, 0, 0] = [10, 20, 30, 40]
        self.short_model = FixedModel(
            {
                10: [5, 0, 0],
                20: [0, 4, 0],
                30: [0, 3, 0],
                40: [0, 2, 0],
            }
        )
        self.long_model = FixedModel(
            {
                10: [0, 0, 6],
                20: [0, 0, 6],
                30: [6, 0, 0],
                40: [0, 6, 0],
            }
        )

    def test_threshold_boundary_and_no_fallback(self):
        result = adaptive_predict(
            self.short_model,
            self.long_model,
            self.windows,
            threshold=0.0,
            device=torch.device("cpu"),
        )
        self.assertFalse(result["fallback"].any())
        self.assertEqual(self.long_model.seen_rows, [])
        np.testing.assert_array_equal(result["predictions"], [0, 1, 1, 1])

    def test_all_fallback_and_mac_accounting(self):
        result = adaptive_predict(
            self.short_model,
            self.long_model,
            self.windows,
            threshold=1.0,
            device=torch.device("cpu"),
        )
        self.assertTrue(result["fallback"].all())
        self.assertEqual(self.long_model.seen_rows, [10, 20, 30, 40])
        np.testing.assert_array_equal(result["predictions"], [2, 2, 0, 1])
        metrics = _metrics(
            result["short_predictions"],
            result["long_predictions"],
            np.array([2, 2, 0, 1]),
            result["fallback"],
            1.0,
        )
        self.assertEqual(metrics["fallback_rate"], 1.0)
        self.assertEqual(metrics["average_macs"], estimate_macs(32) + estimate_macs(128))

    def test_mixed_fallback_preserves_order(self):
        result = adaptive_predict(
            self.short_model,
            self.long_model,
            self.windows,
            threshold=0.95,
            device=torch.device("cpu"),
        )
        self.assertEqual(self.long_model.seen_rows, [30, 40])
        self.assertEqual(result["fallback"].tolist(), [False, False, True, True])
        np.testing.assert_array_equal(result["predictions"], [0, 1, 0, 1])
        metrics = _metrics(
            result["short_predictions"],
            result["long_predictions"],
            np.array([0, 1, 0, 1]),
            result["fallback"],
            0.95,
        )
        self.assertEqual(metrics["fallback_rate"], 0.5)
        self.assertEqual(
            metrics["average_macs"],
            estimate_macs(32) + 0.5 * estimate_macs(128),
        )

    def test_threshold_operating_points_include_extremes(self):
        thresholds = _thresholds(np.array([0.2, 0.5, 0.9]))
        self.assertEqual(thresholds[0], 0.0)
        self.assertEqual(len(thresholds), 5)
        self.assertTrue(thresholds[-1] > 0.9)


if __name__ == "__main__":
    unittest.main()
