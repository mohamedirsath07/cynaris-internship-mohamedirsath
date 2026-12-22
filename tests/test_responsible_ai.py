import unittest

from models.modeling import load_chronological_split
from models.responsible_ai_report import (
    local_linear_explanation,
    selection_rate_fairness,
)
from sklearn.linear_model import LogisticRegression


class ResponsibleAiTests(unittest.TestCase):
    def test_operational_fairness_groups_are_reported(self) -> None:
        split = load_chronological_split()
        model = LogisticRegression(max_iter=2_000, random_state=42)
        model.fit(split.X_train, split.y_train)
        predictions = model.predict(split.X_test)

        weather = selection_rate_fairness(split, predictions, "weathersit")
        workingday = selection_rate_fairness(split, predictions, "workingday")

        self.assertTrue(weather)
        self.assertTrue(workingday)
        self.assertTrue(
            all("selection_rate" in row for row in weather + workingday)
        )

    def test_local_explanation_has_ranked_contributions(self) -> None:
        split = load_chronological_split()
        model = LogisticRegression(max_iter=2_000, random_state=42)
        model.fit(split.X_train, split.y_train)
        bundle = {
            "estimator": model,
            "feature_names": split.X_train.columns.tolist(),
        }

        explanation = local_linear_explanation(bundle, split, row_index=0)

        self.assertGreaterEqual(explanation["probability"], 0.0)
        self.assertLessEqual(explanation["probability"], 1.0)
        self.assertEqual(len(explanation["top_contributions"]), 10)

    def test_no_protected_demographic_field_is_assumed(self) -> None:
        split = load_chronological_split()
        available = set(split.X_test.columns)
        for protected_name in ("race", "gender", "age", "religion"):
            self.assertNotIn(protected_name, available)


if __name__ == "__main__":
    unittest.main()
