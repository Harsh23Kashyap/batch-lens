import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from batch_lens import drift_summary, mask_layout, primary_decision


class PaddingTests(unittest.TestCase):
    def test_left_right_and_all_real_positions(self):
        for mask, positions, last in [
            ([[1, 1, 0, 0]], [[0, 1, 1, 1]], [1]),
            ([[0, 0, 1, 1]], [[0, 0, 0, 1]], [3]),
            ([[1, 1, 1]], [[0, 1, 2]], [2]),
            ([[1]], [[0]], [0]),
        ]:
            actual_positions, actual_last = mask_layout(mask)
            np.testing.assert_array_equal(actual_positions, positions)
            np.testing.assert_array_equal(actual_last, last)

    def test_rejects_ambiguous_masks(self):
        for mask in [[[0, 0]], [[1, 0, 1]], [[0, 1, 0]], [[2]], [1, 1], []]:
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                mask_layout(mask)

    def test_pooling_tracks_real_token_not_pad(self):
        hidden = np.array([[[10], [20], [-9]], [[-7], [30], [40]]])
        _, indices = mask_layout([[1, 1, 0], [0, 1, 1]])
        np.testing.assert_array_equal(hidden[np.arange(2), indices, 0], [20, 40])

    def test_threshold_boundary_and_primary_denominators(self):
        summary = drift_summary([0.5, 0.4, 0.6], [0.5, 0.7, 0.3])
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["flips"], 2)
        self.assertAlmostEqual(summary["mean"], 0.2)

    def test_small_baseline_does_not_become_an_improvement(self):
        self.assertEqual(primary_decision({"mean": 0.0001}, {"mean": 0})["status"], "uninformative")
        self.assertEqual(primary_decision({"mean": 0.2}, {"mean": 0.009})["status"], "passed")
        self.assertEqual(primary_decision({"mean": 0.2}, {"mean": 0.009}, 1)["status"], "missed")


if __name__ == "__main__":
    unittest.main()
