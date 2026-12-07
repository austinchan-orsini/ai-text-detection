import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uncertainty import paired_group_bootstrap


class BootstrapTests(unittest.TestCase):
    def test_paired_gap_and_determinism(self):
        frame = pd.DataFrame({"group": ["a", "a", "b", "b"], "label": [0, 1, 0, 1],
            "score_seen": [0.1, 0.9, 0.2, 0.8], "score_unseen": [0.1, 0.9, 0.2, 0.8]})
        a = paired_group_bootstrap(frame, 50, 42)
        self.assertEqual(a, paired_group_bootstrap(frame, 50, 42))
        self.assertEqual(a["gap_auroc_ci_low"], 0)
        self.assertEqual(a["gap_auroc_ci_high"], 0)
        self.assertEqual(a["seen_auroc_ci_low"], 1)
        self.assertEqual(a["n_groups"], 2)


if __name__ == "__main__":
    unittest.main()
