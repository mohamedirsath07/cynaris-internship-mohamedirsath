from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression

from models.modeling import (
    PROJECT_ROOT,
    append_metrics,
    classification_metrics,
    load_chronological_split,
)


def train_compare_split_smote() -> tuple[dict[str, float], dict[str, float], object]:
    """Compare untreated and SMOTE-trained logistic models on bike data."""
    split = load_chronological_split()
    baseline = LogisticRegression(max_iter=2_000, random_state=42)
    baseline.fit(split.X_train, split.y_train)
    baseline_predictions = pd.Series(baseline.predict(split.X_test))
    baseline_metrics = classification_metrics(
        split.y_test, baseline_predictions
    )

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_smote, y_smote = smote.fit_resample(split.X_train, split.y_train)
    smote_model = LogisticRegression(max_iter=2_000, random_state=42)
    smote_model.fit(X_smote, y_smote)
    smote_predictions = pd.Series(smote_model.predict(split.X_test))
    smote_metrics = classification_metrics(split.y_test, smote_predictions)

    append_metrics("logistic_regression_baseline", baseline_metrics)
    append_metrics("logistic_regression_smote", smote_metrics)
    return baseline_metrics, smote_metrics, smote_model


def main() -> None:
    split = load_chronological_split()
    baseline_metrics, smote_metrics, smote_model = train_compare_split_smote()

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_smote, y_smote = smote.fit_resample(split.X_train, split.y_train)
    before_counts = split.y_train.value_counts().sort_index()
    after_counts = pd.Series(y_smote).value_counts().sort_index()

    records = pd.DataFrame(
        {
            "date": split.test_dates.dt.date.astype(str),
            "actual_high_demand": split.y_test,
            "smote_predicted_high_demand": smote_model.predict(split.X_test),
        }
    )
    output_path = PROJECT_ROOT / "models" / "smote_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_path, index=False)

    metric_table = pd.DataFrame(
        [
            {"model": "baseline", **baseline_metrics},
            {"model": "smote", **smote_metrics},
        ]
    )
    print("Training class counts before SMOTE:", before_counts.to_dict())
    print("Training class counts after SMOTE:", after_counts.to_dict())
    print("Test class counts:", split.y_test.value_counts().sort_index().to_dict())
    print("\nChronological holdout comparison:")
    print(metric_table.round(6).to_string(index=False))
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()
