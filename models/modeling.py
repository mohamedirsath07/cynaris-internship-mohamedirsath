from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from preprocessing.pipeline import preprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_COLUMNS = ["model_name", "metric_name", "score", "date"]


@dataclass(frozen=True)
class PreparedSplit:
    """Chronologically split, leakage-safe features and rental-count targets."""

    X_train: pd.DataFrame
    counts_train: pd.Series
    X_test: pd.DataFrame
    counts_test: pd.Series
    train_dates: pd.Series
    test_dates: pd.Series
    threshold: float
    preprocessor: object

    @property
    def y_train(self) -> pd.Series:
        return (self.counts_train >= self.threshold).astype("int8")

    @property
    def y_test(self) -> pd.Series:
        return (self.counts_test >= self.threshold).astype("int8")


def load_chronological_split(
    dataset_path: Path | None = None,
    train_fraction: float = 0.80,
) -> PreparedSplit:
    """Prepare a chronological holdout with a train-only demand threshold."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    source_path = dataset_path or PROJECT_ROOT / "data" / "cleaned_dataset.csv"
    dataset = pd.read_csv(source_path)
    if "dteday" not in dataset.columns:
        raise ValueError("Dataset must contain 'dteday' for chronological splitting.")

    dates = pd.to_datetime(dataset["dteday"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Dataset contains invalid dates.")
    ordered = dataset.assign(_parsed_date=dates).sort_values("_parsed_date")
    split_at = int(len(ordered) * train_fraction)
    if split_at == 0 or split_at == len(ordered):
        raise ValueError("At least two records are required for a train/test split.")

    train = ordered.iloc[:split_at].drop(columns="_parsed_date")
    test = ordered.iloc[split_at:].drop(columns="_parsed_date")
    X_train, counts_train, preprocessor = preprocess(
        train, return_preprocessor=True
    )
    X_test, counts_test = preprocess(test, preprocessor=preprocessor)
    train_dates = pd.to_datetime(train["dteday"]).reset_index(drop=True)
    test_dates = pd.to_datetime(test["dteday"]).reset_index(drop=True)
    counts_train = counts_train.reset_index(drop=True)
    counts_test = counts_test.reset_index(drop=True)
    threshold = float(counts_train.median())

    if train_dates.max() >= test_dates.min():
        raise AssertionError("Training dates must precede all holdout dates.")
    if {"cnt", "casual", "registered", "instant"}.intersection(X_train.columns):
        raise AssertionError("Target or target-component leakage in model features.")

    return PreparedSplit(
        X_train=X_train.reset_index(drop=True),
        counts_train=counts_train,
        X_test=X_test.reset_index(drop=True),
        counts_test=counts_test,
        train_dates=train_dates,
        test_dates=test_dates,
        threshold=threshold,
        preprocessor=preprocessor,
    )


def classification_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float]:
    """Return comparable binary-demand classification metrics."""
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
    }


def detailed_classification_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float]:
    """Return precision, recall, F1, and accuracy for binary predictions."""
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
    }


def append_metrics(
    model_name: str,
    metrics: dict[str, float],
    results_path: Path | None = None,
) -> None:
    """Append or refresh model metrics for this model and run date."""
    output_path = results_path or PROJECT_ROOT / "models" / "results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_date = date.today().isoformat()
    rows = pd.DataFrame(
        [
            {
                "model_name": model_name,
                "metric_name": metric_name,
                "score": score,
                "date": run_date,
            }
            for metric_name, score in metrics.items()
        ],
        columns=RESULT_COLUMNS,
    )
    existing = (
        pd.read_csv(output_path)
        if output_path.exists()
        else pd.DataFrame(columns=RESULT_COLUMNS)
    )
    existing = existing.loc[
        ~(
            (existing["model_name"] == model_name)
            & (existing["date"] == run_date)
        )
    ]
    pd.concat([existing, rows], ignore_index=True).to_csv(
        output_path, index=False
    )


def append_prediction_records(
    records: pd.DataFrame,
    model_name: str,
    records_path: Path,
) -> None:
    """Append scored rows while refreshing duplicates for the same model/date."""
    records_path.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        pd.read_csv(records_path)
        if records_path.exists()
        else pd.DataFrame(columns=records.columns)
    )
    existing = existing.loc[
        ~(
            (existing["model_name"] == model_name)
            & (existing["date"].isin(records["date"]))
        )
    ]
    pd.concat([existing, records], ignore_index=True).to_csv(
        records_path, index=False
    )


def make_prediction_records(
    model_name: str,
    split: PreparedSplit,
    predictions: pd.Series,
    probabilities: pd.Series,
) -> pd.DataFrame:
    """Build auditable prediction records with dates and actual rental counts."""
    return pd.DataFrame(
        {
            "model_name": model_name,
            "date": split.test_dates.dt.date.astype(str),
            "actual_rentals": split.counts_test,
            "target_threshold": split.threshold,
            "actual_high_demand": split.y_test,
            "predicted_high_demand": predictions.astype("int8"),
            "high_demand_probability": probabilities.astype(float),
        }
    )
