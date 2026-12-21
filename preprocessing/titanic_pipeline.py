from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_COLUMN = "survived"
REQUIRED_COLUMNS = {
    TARGET_COLUMN,
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
}
REQUIRED_FEATURE_COLUMNS = REQUIRED_COLUMNS - {TARGET_COLUMN}
NUMERIC_FEATURES = ("age", "sibsp", "parch", "fare", "family_size")
CATEGORICAL_FEATURES = (
    "pclass",
    "sex",
    "embarked",
    "deck",
    "passenger_group",
    "is_alone",
)
POST_OUTCOME_COLUMNS = {"alive", "boat", "body"}


@dataclass(frozen=True)
class TitanicPreprocessingResult:
    """Train/test features transformed using a training-fitted pipeline."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: Pipeline


def _engineer_titanic_features(dataset: pd.DataFrame) -> pd.DataFrame:
    """Create model inputs from raw passenger columns without learned state."""
    missing_columns = REQUIRED_FEATURE_COLUMNS.difference(dataset.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Titanic dataset is missing required columns: {missing}")
    if "name" not in dataset.columns and "who" not in dataset.columns:
        raise ValueError("Titanic dataset must contain either 'name' or 'who'.")

    features = dataset[
        ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    ].copy()
    for column in ("pclass", "age", "sibsp", "parch", "fare"):
        converted = pd.to_numeric(features[column], errors="coerce")
        malformed = features[column].notna() & converted.isna()
        if malformed.any():
            raise ValueError(f"Titanic feature '{column}' contains non-numeric values.")
        features[column] = converted

    family_size = features["sibsp"] + features["parch"] + 1
    features["family_size"] = family_size
    features["is_alone"] = family_size.map(
        lambda value: pd.NA if pd.isna(value) else ("Yes" if value == 1 else "No")
    )
    if "name" in dataset.columns:
        features["passenger_group"] = (
            dataset["name"]
            .astype("string")
            .str.extract(r",\s*([^\.]+)\.", expand=False)
            .str.strip()
        )
    else:
        features["passenger_group"] = dataset["who"]

    if "deck" in dataset.columns:
        features["deck"] = dataset["deck"]
    elif "cabin" in dataset.columns:
        features["deck"] = (
            dataset["cabin"].astype("string").str.extract(r"^\s*([A-Za-z])", expand=False)
        )
    else:
        features["deck"] = pd.NA

    features["pclass"] = features["pclass"].astype("string")
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].astype("object")
    return features[list(NUMERIC_FEATURES + CATEGORICAL_FEATURES)]


class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create reusable family, passenger-group, and deck input features."""

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> TitanicFeatureEngineer:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TitanicFeatureEngineer expects a pandas DataFrame.")
        _engineer_titanic_features(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TitanicFeatureEngineer expects a pandas DataFrame.")
        return _engineer_titanic_features(X)

    def get_feature_names_out(
        self, input_features: np.ndarray | None = None
    ) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")
        return np.asarray(NUMERIC_FEATURES + CATEGORICAL_FEATURES, dtype=object)


def load_titanic_dataset(source_path: Path | None = None) -> pd.DataFrame:
    """Load a local Titanic CSV or Seaborn's public Titanic example dataset."""
    if source_path is not None:
        return pd.read_csv(source_path)
    return sns.load_dataset("titanic")


def prepare_titanic_features(
    dataset: pd.DataFrame,
    *,
    test_size: float = 0.20,
    random_state: int = 42,
) -> TitanicPreprocessingResult:
    """Split, impute, encode, and scale Titanic features without leakage."""
    if dataset.empty:
        raise ValueError("Cannot preprocess an empty Titanic dataset.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    missing_columns = REQUIRED_COLUMNS.difference(dataset.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Titanic dataset is missing required columns: {missing}")

    target = pd.to_numeric(dataset[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("The survived target must contain only non-missing 0/1 values.")
    class_counts = target.value_counts()
    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError("Both survived target classes need at least two rows.")
    test_rows = ceil(len(dataset) * test_size)
    if test_rows < 2 or len(dataset) - test_rows < 2:
        raise ValueError("The split must leave at least two rows in both train and test.")

    _engineer_titanic_features(dataset)
    raw_features = dataset.drop(
        columns=[TARGET_COLUMN, *POST_OUTCOME_COLUMNS],
        errors="ignore",
    )

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        raw_features,
        target.astype("int8"),
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    column_transformer = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    preprocessor = Pipeline(
        [
            ("feature_engineering", TitanicFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )

    X_train_values = preprocessor.fit_transform(X_train_raw)
    X_test_values = preprocessor.transform(X_test_raw)
    if not np.isfinite(X_train_values).all() or not np.isfinite(X_test_values).all():
        raise AssertionError("Preprocessing produced non-finite feature values.")
    feature_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()

    return TitanicPreprocessingResult(
        X_train=pd.DataFrame(X_train_values, columns=feature_names).reset_index(drop=True),
        X_test=pd.DataFrame(X_test_values, columns=feature_names).reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        preprocessor=preprocessor,
    )


def export_titanic_features(
    result: TitanicPreprocessingResult,
    output_dir: Path,
) -> dict[str, Path]:
    """Export transformed features, targets, and the reusable fitted pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "X_train": output_dir / "X_train.csv",
        "y_train": output_dir / "y_train.csv",
        "X_test": output_dir / "X_test.csv",
        "y_test": output_dir / "y_test.csv",
        "preprocessor": output_dir / "titanic_preprocessor.joblib",
    }
    result.X_train.to_csv(paths["X_train"], index=False)
    result.y_train.rename(TARGET_COLUMN).to_frame().to_csv(paths["y_train"], index=False)
    result.X_test.to_csv(paths["X_test"], index=False)
    result.y_test.rename(TARGET_COLUMN).to_frame().to_csv(paths["y_test"], index=False)
    joblib.dump(result.preprocessor, paths["preprocessor"])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and export a leakage-safe Titanic preprocessing pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional local Titanic CSV. If omitted, load Seaborn's public example dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "titanic",
        help="Directory for transformed train/test CSVs and the fitted preprocessor.",
    )
    args = parser.parse_args()

    dataset = load_titanic_dataset(args.input)
    result = prepare_titanic_features(dataset)
    outputs = export_titanic_features(result, args.output_dir)
    print(f"Dataset rows: {len(dataset)}; training rows: {len(result.X_train)}; test rows: {len(result.X_test)}")
    print(f"ML-ready feature columns: {result.X_train.shape[1]}")
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
