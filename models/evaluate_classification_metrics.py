from pathlib import Path
import sys
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import (
    PROJECT_ROOT,
    detailed_classification_metrics,
    load_chronological_split,
)


def main() -> None:
    split = load_chronological_split()
    model = LogisticRegression(max_iter=2_000, random_state=42)
    model.fit(split.X_train, split.y_train)

    probabilities = pd.Series(model.predict_proba(split.X_test)[:, 1])
    predictions = (probabilities >= 0.5).astype("int8")
    metrics = detailed_classification_metrics(split.y_test, predictions)
    roc_auc = float(roc_auc_score(split.y_test, probabilities))
    pr_auc = float(average_precision_score(split.y_test, probabilities))
    matrix = confusion_matrix(split.y_test, predictions)

    docs = PROJECT_ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    confusion_path = docs / "week4_model_evaluation_confusion_matrix.png"
    roc_path = docs / "week4_model_evaluation_roc_curve.png"
    pr_path = docs / "week4_model_evaluation_precision_recall_curve.png"

    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        matrix,
        display_labels=["Below median", "At/above median"],
    ).plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title("Model Evaluation — Confusion Matrix")
    figure.tight_layout()
    figure.savefig(confusion_path, dpi=160)
    plt.close(figure)

    false_positive_rate, true_positive_rate, _ = roc_curve(split.y_test, probabilities)
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(false_positive_rate, true_positive_rate, label=f"Logistic regression (AUC={roc_auc:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="#777777", label="Chance")
    axis.set(
        title="ROC Curve",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(roc_path, dpi=160)
    plt.close(figure)

    precision, recall, _ = precision_recall_curve(split.y_test, probabilities)
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(recall, precision, label=f"Logistic regression (AP={pr_auc:.3f})")
    axis.set(
        title="Precision-Recall Curve",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(pr_path, dpi=160)
    plt.close(figure)

    threshold_rows = []
    for threshold in (0.40, 0.50, 0.60, 0.70):
        threshold_predictions = (probabilities >= threshold).astype("int8")
        threshold_metrics = detailed_classification_metrics(
            split.y_test,
            threshold_predictions,
        )
        threshold_rows.append({"threshold": threshold, **threshold_metrics})

    summary = {
        **metrics,
        "roc_auc": roc_auc,
        "average_precision": pr_auc,
        "thresholds": threshold_rows,
        "confusion_matrix": matrix.tolist(),
        "training_rows": len(split.X_train),
        "holdout_rows": len(split.X_test),
    }
    summary_path = PROJECT_ROOT / "models" / "model_evaluation_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.DataFrame(
        {
            "date": split.test_dates.dt.date.astype(str),
            "actual_high_demand": split.y_test,
            "predicted_high_demand": predictions,
            "high_demand_probability": probabilities,
        }
    ).to_csv(PROJECT_ROOT / "data" / "model_evaluation_predictions.csv", index=False)

    print(f"Training rows: {len(split.X_train)}; holdout rows: {len(split.X_test)}")
    print("Default-threshold metrics:")
    print(pd.Series(metrics).to_string())
    print(f"ROC-AUC: {roc_auc:.3f}; Average Precision: {pr_auc:.3f}")
    print("\nThreshold comparison:")
    print(pd.DataFrame(threshold_rows).round(3).to_string(index=False))
    print(f"\nSaved summary to {summary_path}")
    print(f"Saved confusion matrix to {confusion_path}")
    print(f"Saved ROC curve to {roc_path}")
    print(f"Saved precision-recall curve to {pr_path}")


if __name__ == "__main__":
    main()
