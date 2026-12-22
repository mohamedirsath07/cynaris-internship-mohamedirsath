import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from models.modeling import classification_metrics, load_chronological_split


class BiasVarianceRegularizationTests(unittest.TestCase):
    def test_l1_and_l2_models_fit_and_score(self) -> None:
        split = load_chronological_split()
        cv = TimeSeriesSplit(n_splits=3)

        for penalty in ("l1", "l2"):
            model = LogisticRegression(
                C=1.0,
                solver="saga",
                l1_ratio=1.0 if penalty == "l1" else 0.0,
                max_iter=2_000,
                random_state=42,
            )
            scores = cross_val_score(
                model,
                split.X_train,
                split.y_train,
                cv=cv,
                scoring="f1",
            )
            model.fit(split.X_train, split.y_train)
            metrics = classification_metrics(
                split.y_test,
                model.predict(split.X_test),
            )

            self.assertGreater(scores.mean(), 0.60)
            self.assertGreater(metrics["accuracy"], 0.80)
            self.assertGreater(metrics["f1"], 0.85)

    def test_l1_can_zero_coefficients(self) -> None:
        split = load_chronological_split()
        model = LogisticRegression(
            C=0.01,
            solver="saga",
            l1_ratio=1.0,
            max_iter=2_000,
            random_state=42,
        )
        model.fit(split.X_train, split.y_train)

        zero_count = int((np.abs(model.coef_.ravel()) < 1e-12).sum())
        self.assertGreater(zero_count, 0)


if __name__ == "__main__":
    unittest.main()
