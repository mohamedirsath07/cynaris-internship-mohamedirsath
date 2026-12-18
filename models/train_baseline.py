from pathlib import Path
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import (
    PROJECT_ROOT,
    append_metrics,
    classification_metrics,
    load_chronological_split,
    make_prediction_records,
)


def main() -> None:
    """Train and evaluate the logistic-regression high-demand baseline."""
    split = load_chronological_split()
    model = LogisticRegression(max_iter=2_000, random_state=42)
    model.fit(split.X_train, split.y_train)

    predictions = pd.Series(model.predict(split.X_test))
    probabilities = pd.Series(model.predict_proba(split.X_test)[:, 1])
    metrics = classification_metrics(split.y_test, predictions)
    records = make_prediction_records(
        "logistic_regression_baseline", split, predictions, probabilities
    )
    output_path = PROJECT_ROOT / "models" / "linear_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_path, index=False)
    append_metrics("logistic_regression_baseline", metrics)

    print(f"High-demand threshold (training median): {split.threshold:.0f} rentals/day")
    print(f"Train rows: {len(split.y_train)}; holdout rows: {len(split.y_test)}")
    print(f"Accuracy: {metrics['accuracy']:.3f}; F1: {metrics['f1']:.3f}")
    print("Sample predictions vs actuals:")
    print(
        records[
            ["date", "actual_rentals", "actual_high_demand", "predicted_high_demand"]
        ]
        .head()
        .to_string(index=False)
    )
    print(f"Predictions saved to {output_path}")
    print(f"Metrics appended to {PROJECT_ROOT / 'models' / 'results.csv'}")


if __name__ == "__main__":
    main()
