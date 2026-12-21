import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocessing.titanic_pipeline import (
    export_titanic_features,
    prepare_titanic_features,
)


def make_titanic_rows(row_count: int = 40) -> pd.DataFrame:
    rows = pd.DataFrame(
        {
            "survived": [index % 2 for index in range(row_count)],
            "pclass": [1 + (index % 3) for index in range(row_count)],
            "sex": ["female" if index % 2 else "male" for index in range(row_count)],
            "age": [float(20 + index % 35) for index in range(row_count)],
            "sibsp": [index % 3 for index in range(row_count)],
            "parch": [index % 2 for index in range(row_count)],
            "fare": [float(8 + index * 2) for index in range(row_count)],
            "embarked": ["S", "C", "Q", None] * (row_count // 4),
            "deck": ["A", None, "C", "B"] * (row_count // 4),
            "name": [
                f"Passenger{index}, {'Mrs' if index % 2 else 'Mr'}. Example"
                for index in range(row_count)
            ],
            "alive": ["yes" if index % 2 else "no" for index in range(row_count)],
            "boat": [None if index % 2 else "1" for index in range(row_count)],
        }
    )
    rows.loc[[1, 7, 12], "age"] = np.nan
    rows.loc[[3, 10], "fare"] = np.nan
    return rows


class TitanicPipelineTests(unittest.TestCase):
    def test_split_imputes_encodes_scales_and_excludes_leakage(self) -> None:
        result = prepare_titanic_features(make_titanic_rows())

        self.assertEqual(len(result.X_train), 32)
        self.assertEqual(len(result.X_test), 8)
        self.assertEqual(result.X_train.shape[1], result.X_test.shape[1])
        self.assertTrue(np.isfinite(result.X_train.to_numpy()).all())
        self.assertTrue(np.isfinite(result.X_test.to_numpy()).all())
        self.assertTrue(set(result.y_train).issubset({0, 1}))
        self.assertTrue(set(result.y_test).issubset({0, 1}))
        self.assertFalse(any("alive" in column or "boat" in column for column in result.X_train.columns))
        self.assertTrue(any("missingindicator" in column for column in result.X_train.columns))

    def test_missing_required_input_is_rejected(self) -> None:
        dataset = make_titanic_rows().drop(columns="fare")
        with self.assertRaisesRegex(ValueError, "fare"):
            prepare_titanic_features(dataset)

    def test_seaborn_who_field_supports_sources_without_names(self) -> None:
        dataset = make_titanic_rows().drop(columns="name")
        dataset["who"] = ["woman" if index % 2 else "man" for index in range(len(dataset))]

        result = prepare_titanic_features(dataset)

        self.assertTrue(any("passenger_group_woman" in column for column in result.X_train.columns))

    def test_export_writes_train_test_data_and_fitted_preprocessor(self) -> None:
        result = prepare_titanic_features(make_titanic_rows())

        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = export_titanic_features(result, Path(temporary_directory))

            self.assertEqual(set(paths), {"X_train", "y_train", "X_test", "y_test", "preprocessor"})
            self.assertTrue(all(path.is_file() for path in paths.values()))
            exported_train = pd.read_csv(paths["X_train"])
            self.assertEqual(exported_train.shape, result.X_train.shape)
            saved_pipeline = joblib.load(paths["preprocessor"])
            raw_features = make_titanic_rows().drop(columns=["survived", "alive", "boat"])
            transformed = saved_pipeline.transform(raw_features)
            self.assertEqual(transformed.shape[1], result.X_train.shape[1])
            self.assertTrue(np.isfinite(transformed).all())


if __name__ == "__main__":
    unittest.main()
