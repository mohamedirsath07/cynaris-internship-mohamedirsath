import unittest

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from models.modeling import classification_metrics, load_chronological_split


class TreeLessonTests(unittest.TestCase):
    def test_decision_tree_respects_depth(self) -> None:
        split = load_chronological_split()
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(split.X_train, split.y_train)

        self.assertLessEqual(model.get_depth(), 5)
        predictions = model.predict(split.X_test)
        metrics = classification_metrics(split.y_test, predictions)
        self.assertGreater(metrics["accuracy"], 0.70)
        self.assertGreater(metrics["f1"], 0.78)

    def test_random_forest_is_bagged_and_scores_holdout(self) -> None:
        split = load_chronological_split()
        model = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(split.X_train, split.y_train)

        predictions = model.predict(split.X_test)
        metrics = classification_metrics(split.y_test, predictions)
        self.assertEqual(len(model.estimators_), 300)
        self.assertGreater(metrics["accuracy"], 0.74)
        self.assertGreater(metrics["f1"], 0.82)


if __name__ == "__main__":
    unittest.main()
