import unittest

from src.metrics import calculate_metrics


class MetricsTests(unittest.TestCase):
    def test_binary_metrics_and_confusion_matrix(self):
        report = calculate_metrics(
            ["cat", "cat", "dog", "dog"],
            ["cat", "dog", "dog", "dog"],
            ["cat", "dog"],
        )
        self.assertEqual(report["samples"], 4)
        self.assertAlmostEqual(report["accuracy"], 0.75)
        self.assertEqual(report["confusion_matrix"]["values"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(report["per_class"]["cat"]["recall"], 0.5)
        self.assertAlmostEqual(report["per_class"]["dog"]["precision"], 2 / 3)

    def test_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            calculate_metrics([], [], ["cat", "dog"])

    def test_rejects_unknown_class(self):
        with self.assertRaises(ValueError):
            calculate_metrics(["cat"], ["rabbit"], ["cat", "dog"])

    def test_rejects_different_lengths(self):
        with self.assertRaises(ValueError):
            calculate_metrics(["cat"], [], ["cat", "dog"])


if __name__ == "__main__":
    unittest.main()
