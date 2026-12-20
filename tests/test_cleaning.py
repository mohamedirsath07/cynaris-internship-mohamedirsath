import unittest

import pandas as pd

from preprocessing.cleaning import clean_missing_values


class CleaningTests(unittest.TestCase):
    def test_numeric_median_imputation(self) -> None:
        dataset = pd.DataFrame({"value": [1.0, None, 3.0, 5.0]})
        cleaned = clean_missing_values(dataset)

        self.assertEqual(cleaned["value"].tolist(), [1.0, 3.0, 3.0, 5.0])
        self.assertFalse(cleaned.isna().any().any())

    def test_categorical_mode_imputation(self) -> None:
        dataset = pd.DataFrame({"category": ["A", None, "A", "A"]})
        cleaned = clean_missing_values(dataset)

        self.assertEqual(cleaned["category"].tolist(), ["A", "A", "A", "A"])
        self.assertFalse(cleaned.isna().any().any())

    def test_high_missing_column_is_dropped(self) -> None:
        dataset = pd.DataFrame(
            {
                "mostly_missing": [None, None, None, 1.0],
                "complete": [1, 2, 3, 4],
            }
        )
        cleaned = clean_missing_values(
            dataset, missing_column_threshold=0.40
        )

        self.assertNotIn("mostly_missing", cleaned.columns)
        self.assertIn("complete", cleaned.columns)

    def test_empty_dataset_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            clean_missing_values(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
