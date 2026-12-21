import unittest

import pandas as pd
from imblearn.over_sampling import SMOTE


class SMOTETests(unittest.TestCase):
    def test_smote_balances_training_classes(self) -> None:
        features = pd.DataFrame(
            {
                "x": [0.0, 0.1, 0.2, 0.3, 4.0, 4.1, 4.2, 4.3, 4.4],
                "y": [0.0, 0.1, 0.2, 0.3, 4.0, 4.1, 4.2, 4.3, 4.4],
            }
        )
        target = pd.Series([0, 0, 0, 0, 1, 1, 1, 1, 1])

        smote = SMOTE(random_state=42, k_neighbors=3)
        resampled_features, resampled_target = smote.fit_resample(
            features, target
        )

        counts = pd.Series(resampled_target).value_counts().sort_index()
        self.assertEqual(counts.to_dict(), {0: 5, 1: 5})
        self.assertEqual(len(resampled_features), 10)

    def test_smote_fit_uses_training_only(self) -> None:
        train_features = pd.DataFrame({"x": [0.0, 0.1, 0.2, 4.0, 4.1, 4.2]})
        train_target = pd.Series([0, 0, 0, 1, 1, 1])
        holdout_features = pd.DataFrame({"x": [0.15, 4.15]})

        smote = SMOTE(random_state=42, k_neighbors=2)
        resampled_features, resampled_target = smote.fit_resample(
            train_features, train_target
        )

        self.assertEqual(len(holdout_features), 2)
        self.assertEqual(
            pd.Series(resampled_target).value_counts().sort_index().to_dict(),
            {0: 3, 1: 3},
        )


if __name__ == "__main__":
    unittest.main()
