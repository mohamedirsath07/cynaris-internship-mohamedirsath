import unittest

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from models.modeling import classification_metrics, load_chronological_split


class SvmKnnLessonTests(unittest.TestCase):
    def test_rbf_svm_scores_chronological_holdout(self) -> None:
        split = load_chronological_split()
        model = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42,
        )
        model.fit(split.X_train, split.y_train)

        metrics = classification_metrics(
            split.y_test,
            model.predict(split.X_test),
        )
        self.assertGreater(metrics["accuracy"], 0.70)
        self.assertGreater(metrics["f1"], 0.80)

    def test_k5_knn_uses_five_neighbors(self) -> None:
        split = load_chronological_split()
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(split.X_train, split.y_train)

        predictions = model.predict(split.X_test)
        metrics = classification_metrics(split.y_test, predictions)
        self.assertEqual(model.n_neighbors, 5)
        self.assertGreater(metrics["accuracy"], 0.65)
        self.assertGreater(metrics["f1"], 0.74)


if __name__ == "__main__":
    unittest.main()
