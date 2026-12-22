import unittest

import pandas as pd

from models.train_sentiment_classifier import (
    load_sentiment_data,
    train_sentiment_models,
)


class SentimentClassifierTests(unittest.TestCase):
    def test_sentiment_dataset_has_three_classes(self) -> None:
        frame, labels = load_sentiment_data()

        self.assertEqual(len(frame), 60)
        self.assertEqual(set(labels.cat.categories), {"negative", "neutral", "positive"})

    def test_logistic_and_forest_models_score_holdout(self) -> None:
        results, test_data, predictions = train_sentiment_models(test_size=0.30)

        self.assertEqual(set(results), {"logistic_regression", "random_forest"})
        self.assertGreater(results["logistic_regression"]["metrics"]["accuracy"], 0.20)
        self.assertFalse(predictions.empty)
        self.assertEqual(len(test_data["text_test"]), 18)


if __name__ == "__main__":
    unittest.main()
