from pathlib import Path
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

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
    roc_auc = float(roc_auc_score(split.y_test, probabilities))
    records = make_prediction_records(
        "logistic_regression_baseline", split, predictions, probabilities
    )
    output_path = PROJECT_ROOT / "models" / "linear_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(output_path, index=False)
    append_metrics("logistic_regression_baseline", metrics)

    matrix = confusion_matrix(split.y_test, predictions)
    confusion_path = PROJECT_ROOT / "docs" / "week3_day2_logistic_confusion_matrix.png"
    roc_path = PROJECT_ROOT / "docs" / "week3_day2_logistic_roc_curve.png"
    confusion_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        matrix,
        display_labels=["Below median", "At/above median"],
    ).plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title("Logistic Regression Confusion Matrix")
    figure.tight_layout()
    figure.savefig(confusion_path, dpi=160)
    plt.close(figure)

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        split.y_test,
        probabilities,
    )
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"Logistic Regression (AUC = {roc_auc:.3f})",
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", label="Chance")
    axis.set(
        title="ROC Curve — High-Demand Classification",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(roc_path, dpi=160)
    plt.close(figure)

    coefficients = pd.Series(
        model.coef_[0],
        index=split.X_train.columns,
        name="coefficient",
    ).sort_values(key=abs, ascending=False)

    print(f"High-demand threshold (training median): {split.threshold:.0f} rentals/day")
    print(f"Train rows: {len(split.y_train)}; holdout rows: {len(split.y_test)}")
    print(f"Accuracy: {metrics['accuracy']:.3f}; F1: {metrics['f1']:.3f}; ROC-AUC: {roc_auc:.3f}")
    print("\nConfusion matrix:")
    print(pd.DataFrame(matrix, index=["Actual low", "Actual high"], columns=["Predicted low", "Predicted high"]).to_string())
    print("\nClassification report:")
    print(classification_report(split.y_test, predictions, target_names=["low demand", "high demand"]))
    print("Largest absolute coefficients:")
    print(coefficients.head(10).to_string())
    print("Sample predictions vs actuals:")
    print(
        records[
            ["date", "actual_rentals", "actual_high_demand", "predicted_high_demand"]
        ]
        .head()
        .to_string(index=False)
    )
    print(f"Predictions saved to {output_path}")
    print(f"Confusion matrix saved to {confusion_path}")
    print(f"ROC curve saved to {roc_path}")
    print(f"Metrics appended to {PROJECT_ROOT / 'models' / 'results.csv'}")


if __name__ == "__main__":
    main()
