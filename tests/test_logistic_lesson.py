import unittest

from models.modeling import classification_metrics, load_chronological_split


class LogisticLessonTests(unittest.TestCase):
    def test_chronological_split_is_leakage_safe(self) -> None:
        split = load_chronological_split()

        self.assertEqual(len(split.X_train), 584)
        self.assertEqual(len(split.X_test), 147)
        self.assertLess(split.train_dates.max(), split.test_dates.min())
        self.assertTrue(
            {"cnt", "casual", "registered", "instant"}
            .isdisjoint(split.X_train.columns)
        )

    def test_classification_metrics_cover_binary_predictions(self) -> None:
        actual = [0, 0, 1, 1]
        predicted = [0, 1, 1, 1]

        metrics = classification_metrics(actual, predicted)

        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["f1"], 0.80)


if __name__ == "__main__":
    unittest.main()
