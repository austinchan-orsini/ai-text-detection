"""Regression checks for the label-independent artifact ablation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from formatting import normalize_formatting


class FormattingTests(unittest.TestCase):
    def test_artifacts(self):
        self.assertEqual(normalize_formatting("A , , B ; , C ."), "A, B;, C.")
        self.assertEqual(normalize_formatting("( hello ) [ world ]"), "(hello) [world]")

    def test_content_and_math_survive(self):
        text = "Wait?!... x = 3.14; y != 2. We use $x_i$ and 50%."
        self.assertEqual(normalize_formatting(text), text)

    def test_idempotent(self):
        for text in ["A , , , B .", " ( a [ b ] ) ", "x != y", "Wow!! ..."]:
            once = normalize_formatting(text)
            self.assertEqual(normalize_formatting(once), once)


if __name__ == "__main__":
    unittest.main()
