from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import (
    PROJECT_ROOT,
    append_metrics,
    append_prediction_records,
    classification_metrics,
    load_chronological_split,
    make_prediction_records,
)


def main() -> None:
    """Train a tree classifier and score the same holdout as the baseline."""
    split = load_chronological_split()
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(split.X_train, split.y_train)

    predictions = pd.Series(model.predict(split.X_test))
    probabilities = pd.Series(model.predict_proba(split.X_test)[:, 1])
    metrics = classification_metrics(split.y_test, predictions)
    records = make_prediction_records(
        "random_forest_classifier", split, predictions, probabilities
    )
    records_path = PROJECT_ROOT / "data" / "scored_records.csv"
    append_prediction_records(
        records, "random_forest_classifier", records_path
    )
    append_metrics("random_forest_classifier", metrics)
    results_path = PROJECT_ROOT / "models" / "results.csv"
    results = pd.read_csv(results_path)
    comparison = results.pivot_table(
        index="model_name",
        columns="metric_name",
        values="score",
        aggfunc="last",
    )
    model_path = PROJECT_ROOT / "models" / "random_forest_classifier.pkl"
    joblib.dump(model, model_path)

    importances = pd.Series(
        model.feature_importances_,
        index=split.X_train.columns,
        name="importance",
    ).sort_values(ascending=False)
    print(f"Accuracy: {metrics['accuracy']:.3f}; F1: {metrics['f1']:.3f}")
    print("Baseline comparison (same chronological holdout):")
    print(comparison.to_string(float_format=lambda value: f"{value:.3f}"))
    print("Top 5 features:")
    print(importances.head(5).to_string())
    print(f"Scored records appended to {records_path}")
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
