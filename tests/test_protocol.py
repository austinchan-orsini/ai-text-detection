"""Checks for held-out generator exclusion and the fixed-FPR comparison."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline import GENS
from experiment import balanced_training, source_validation, threshold_at_5fpr


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            {"split": split, "label": int(g != "human"), "generator": g, "row_id": f"{split}/{g}/{i}"}
            for split in ["train", "val", "test"] for g in ["human", *GENS] for i in range(24)
        ])

    def test_exact_training_control_and_generator_exclusion(self):
        seen = balanced_training(self.df, GENS, 42)
        for g in GENS:
            unseen = balanced_training(self.df, [x for x in GENS if x != g], 42)
            self.assertEqual(len(seen), len(unseen))
            self.assertEqual(unseen.label.value_counts().to_dict(), {0: 24, 1: 24})
            self.assertNotIn(g, set(unseen.generator))
            self.assertEqual(set(seen[seen.label == 0].row_id), set(unseen[unseen.label == 0].row_id))
            self.assertEqual(set(unseen.split), {"train"})

    def test_tuning_excludes_target_and_test(self):
        for g in GENS:
            val = source_validation(self.df, g)
            self.assertNotIn(g, set(val.generator))
            self.assertEqual(set(val.split), {"val"})

    def test_threshold_is_conservative_with_ties(self):
        for scores in [np.linspace(0, 1, 100), np.ones(100), np.array([0.2, 0.3])]:
            threshold = threshold_at_5fpr(scores)
            self.assertLessEqual(float((scores >= threshold).mean()), 0.05)


if __name__ == "__main__":
    unittest.main()
