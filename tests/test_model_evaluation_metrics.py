import unittest

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from models.modeling import (
    detailed_classification_metrics,
    load_chronological_split,
)


class ModelEvaluationMetricsTests(unittest.TestCase):
    def test_logistic_metrics_are_reported_on_holdout(self) -> None:
        split = load_chronological_split()
        model = LogisticRegression(max_iter=2_000, random_state=42)
        model.fit(split.X_train, split.y_train)
        probabilities = model.predict_proba(split.X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype("int8")

        metrics = detailed_classification_metrics(split.y_test, predictions)
        roc_auc = roc_auc_score(split.y_test, probabilities)
        average_precision = average_precision_score(split.y_test, probabilities)

        self.assertGreater(metrics["accuracy"], 0.80)
        self.assertGreater(metrics["precision"], 0.80)
        self.assertGreater(metrics["recall"], 0.80)
        self.assertGreater(metrics["f1"], 0.85)
        self.assertGreater(roc_auc, 0.85)
        self.assertGreater(average_precision, 0.90)

    def test_threshold_raises_precision_or_recall_as_expected(self) -> None:
        actual = [0, 0, 1, 1]
        probabilities = [0.20, 0.60, 0.40, 0.80]

        low_threshold = detailed_classification_metrics(
            actual,
            [int(probability >= 0.40) for probability in probabilities],
        )
        high_threshold = detailed_classification_metrics(
            actual,
            [int(probability >= 0.70) for probability in probabilities],
        )

        self.assertGreater(low_threshold["recall"], high_threshold["recall"])
        self.assertGreater(high_threshold["precision"], low_threshold["precision"])


if __name__ == "__main__":
    unittest.main()
