import argparse
from pathlib import Path
import sys
from typing import TypeAlias

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.cleaning import clean_missing_values
from preprocessing.features import engineer_features


TARGET_COLUMN = "cnt"
EXCLUDED_FEATURES = {"instant", "casual", "registered", "cnt", "dteday"}
CATEGORICAL_FEATURES = {
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "calendar_year",
    "calendar_month",
    "day_of_week",
    "is_weekend",
    "temp_bin",
}
Preprocessor: TypeAlias = ColumnTransformer
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def prepare_features(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean records, engineer predictors, and separate target from inputs."""
    cleaned = clean_missing_values(dataset)
    engineered = engineer_features(cleaned)
    if TARGET_COLUMN not in engineered.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET_COLUMN}'.")

    target = pd.to_numeric(engineered[TARGET_COLUMN], errors="coerce")
    if target.isna().any() or (target < 0).any():
        raise ValueError("Target values must be valid non-negative rental counts.")

    feature_columns = [
        column
        for column in engineered.columns
        if column not in EXCLUDED_FEATURES
    ]
    features = engineered[feature_columns].copy()
    if features.empty:
        raise ValueError("No predictor columns remain after excluding target leakage.")

    return features, target.astype("int64")


def build_preprocessor(features: pd.DataFrame) -> Preprocessor:
    """Build train-fitted scaling and categorical encoding steps."""
    categorical = [
        column
        for column in features.columns
        if column in CATEGORICAL_FEATURES
        or not pd.api.types.is_numeric_dtype(features[column])
    ]
    numeric = [
        column for column in features.columns if column not in categorical
    ]
    if not numeric and not categorical:
        raise ValueError("No supported feature columns were provided.")

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def preprocess(
    dataset: pd.DataFrame,
    *,
    preprocessor: Preprocessor | None = None,
    return_preprocessor: bool = False,
) -> tuple[pd.DataFrame, pd.Series] | tuple[
    pd.DataFrame, pd.Series, Preprocessor
]:
    """Clean, engineer, encode, and scale a dataframe into X and y.

    When no fitted preprocessor is provided, one is fitted on this dataframe.
    For evaluation or serving, fit on training data and pass that same
    preprocessor to later data to avoid leakage.
    """
    features, target = prepare_features(dataset)
    fitted_preprocessor = preprocessor or build_preprocessor(features)
    if preprocessor is None:
        transformed = fitted_preprocessor.fit_transform(features)
    else:
        transformed = fitted_preprocessor.transform(features)

    feature_names = fitted_preprocessor.get_feature_names_out()
    transformed_features = pd.DataFrame(
        transformed,
        columns=feature_names,
        index=features.index,
    )
    if transformed_features.isna().any().any():
        raise AssertionError("Preprocessing produced missing feature values.")

    if return_preprocessor:
        return transformed_features, target, fitted_preprocessor
    return transformed_features, target


def run_pipeline(
    dataset_path: Path | None = None,
    preprocessor_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load cleaned data, split chronologically, fit train-only, and transform."""
    source_path = dataset_path or PROJECT_ROOT / "data" / "cleaned_dataset.csv"
    artifact_path = preprocessor_path or PROJECT_ROOT / "models" / "scaler.pkl"
    dataset = pd.read_csv(source_path)
    if "dteday" not in dataset.columns:
        raise ValueError("Input CSV must contain 'dteday' for chronological splitting.")

    dates = pd.to_datetime(dataset["dteday"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Input CSV contains invalid dates.")
    ordered = dataset.assign(_sort_date=dates).sort_values("_sort_date")
    split_at = int(len(ordered) * 0.80)
    if split_at == 0 or split_at == len(ordered):
        raise ValueError("At least two records are required for a train/test split.")
    train = ordered.iloc[:split_at].drop(columns="_sort_date")
    test = ordered.iloc[split_at:].drop(columns="_sort_date")

    X_train, y_train, fitted = preprocess(train, return_preprocessor=True)
    X_test, y_test = preprocess(test, preprocessor=fitted)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, artifact_path)
    return X_train, y_train, X_test, y_test


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Week 2 bike-share preprocessing pipeline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "cleaned_dataset.csv",
        help="Path to the cleaned input CSV.",
    )
    parser.add_argument(
        "--scaler",
        type=Path,
        default=PROJECT_ROOT / "models" / "scaler.pkl",
        help="Path to save the fitted preprocessing transformer.",
    )
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = run_pipeline(args.data, args.scaler)
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")
    print(f"Saved fitted training preprocessor to {args.scaler}")


if __name__ == "__main__":
    main()
