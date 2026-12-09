"""Checks for the word / char / combined feature configurations."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from controlled import FeatureLR

TEXTS = ["the cat sat on the mat", "a dog ran in the park", "the cat ran on the mat",
         "a dog sat in the park", "cats and dogs and mats", "parks have dogs and cats"] * 3


class FeatureTests(unittest.TestCase):
    def test_feature_sets_use_only_their_vectorizers(self):
        widths = {}
        for feat in ["word", "char", "combined"]:
            m = FeatureLR(feat)
            widths[feat] = m._x(TEXTS, fit=True).shape[1]
            m.clf.fit(m._x(TEXTS), [0, 1] * 9)
            prefixes = {name[:2] for side in m.top_features(k=50).values() for name, _ in side}
            expected = {"word": {"w:"}, "char": {"c:"}, "combined": {"w:", "c:"}}[feat]
            self.assertTrue(prefixes <= expected and prefixes)
        self.assertEqual(widths["combined"], widths["word"] + widths["char"])

    def test_unknown_feature_set_rejected(self):
        with self.assertRaises(ValueError):
            FeatureLR("bigram")


if __name__ == "__main__":
    unittest.main()
