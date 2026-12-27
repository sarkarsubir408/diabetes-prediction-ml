import unittest
from copy import deepcopy

from threshold_explorer import load_results, metrics, validate_results


class ThresholdExplorerTests(unittest.TestCase):
    def test_verified_cutoffs(self):
        d = load_results()
        self.assertEqual((d["default_cutoff"], d["selected_cutoff"]), (7, 5))
        self.assertEqual(len(d["rows"]), 14)

    def test_metrics(self):
        d = load_results()
        r = metrics(d["rows"][5])
        self.assertAlmostEqual(r["recall"], 170 / 214)
        self.assertAlmostEqual(r["precision"], 170 / 288)
        self.assertAlmostEqual(r["f1"], 340 / 502)
        self.assertAlmostEqual(r["accuracy"], 452 / 614)
        self.assertEqual((r["fn"], r["fp"]), (44, 118))

    def test_invalid_counts_are_rejected(self):
        d = deepcopy(load_results())
        d["rows"][5]["fn"] += 1
        with self.assertRaises(ValueError):
            validate_results(d)

    def test_invalid_thresholds_are_rejected(self):
        d = deepcopy(load_results())
        d["rows"][5]["cutoff"] = 6
        with self.assertRaises(ValueError):
            validate_results(d)


if __name__ == "__main__":
    unittest.main()
