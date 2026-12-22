import unittest

from scipy.stats import randint
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from models.modeling import classification_metrics, load_chronological_split


class HyperparameterTuningTests(unittest.TestCase):
    def test_time_series_search_improves_or_measures_svm(self) -> None:
        split = load_chronological_split()
        search = GridSearchCV(
            SVC(kernel="rbf"),
            {"C": [0.1, 1.0], "gamma": ["scale", 0.01]},
            scoring="f1",
            cv=TimeSeriesSplit(n_splits=3),
        )
        search.fit(split.X_train, split.y_train)

        metrics = classification_metrics(
            split.y_test,
            search.predict(split.X_test),
        )
        self.assertIn("C", search.best_params_)
        self.assertIn("gamma", search.best_params_)
        self.assertGreater(metrics["accuracy"], 0.70)
        self.assertGreater(metrics["f1"], 0.80)

    def test_randomized_knn_search_uses_distributions(self) -> None:
        split = load_chronological_split()
        search = RandomizedSearchCV(
            KNeighborsClassifier(),
            {
                "n_neighbors": randint(3, 15),
                "weights": ["uniform", "distance"],
            },
            n_iter=4,
            scoring="f1",
            cv=TimeSeriesSplit(n_splits=3),
            random_state=42,
        )
        search.fit(split.X_train, split.y_train)

        self.assertIn(search.best_params_["weights"], ["uniform", "distance"])
        self.assertTrue(3 <= search.best_params_["n_neighbors"] < 15)


if __name__ == "__main__":
    unittest.main()
