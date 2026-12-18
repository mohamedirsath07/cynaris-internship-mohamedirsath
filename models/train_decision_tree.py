from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import (
    PROJECT_ROOT,
    append_metrics,
    classification_metrics,
    load_chronological_split,
)


def main() -> None:
    """Train a shallow tree, export rules, importances, and holdout metrics."""
    split = load_chronological_split()
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(split.X_train, split.y_train)

    predictions = model.predict(split.X_test)
    metrics = classification_metrics(split.y_test, pd.Series(predictions))
    append_metrics("decision_tree_depth_5", metrics)
    joblib.dump(
        model, PROJECT_ROOT / "models" / "decision_tree_depth_5.pkl"
    )

    feature_names = split.X_train.columns.astype(str).tolist()
    rules = export_text(
        model,
        feature_names=feature_names,
        max_depth=5,
        decimals=3,
    )
    rules_path = PROJECT_ROOT / "models" / "decision_tree_rules.txt"
    rules_path.write_text(
        "Decision tree rules for high-demand classification\n"
        f"Target: cnt >= {split.threshold:.0f} rentals/day\n"
        f"Chronological training rows: {len(split.y_train)}\n\n"
        f"{rules}",
        encoding="utf-8",
    )

    importances = pd.Series(
        model.feature_importances_,
        index=feature_names,
        name="importance",
    ).sort_values(ascending=False)
    plot_path = PROJECT_ROOT / "models" / "feature_importances.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    top_importances = importances.head(15).sort_values()
    figure, axis = plt.subplots(figsize=(9, 6))
    top_importances.plot.barh(ax=axis, color="#2878a5")
    axis.set(
        title="Decision Tree Feature Importances (max_depth=5)",
        xlabel="Gini importance",
        ylabel="Feature",
    )
    figure.tight_layout()
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)

    print(f"Accuracy: {metrics['accuracy']:.3f}; F1: {metrics['f1']:.3f}")
    print("Top 5 features:")
    print(importances.head(5).to_string())
    print(f"Rules saved to {rules_path}")
    print(f"Importance chart saved to {plot_path}")


if __name__ == "__main__":
    main()
