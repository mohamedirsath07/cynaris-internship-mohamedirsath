from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import (
    PROJECT_ROOT,
    classification_metrics,
    load_chronological_split,
)


def fit_regularized_models(split: object) -> tuple[pd.DataFrame, dict[str, object]]:
    cv = TimeSeriesSplit(n_splits=3)
    rows = []
    fitted = {}

    for penalty in ("l1", "l2"):
        for regularization in (0.01, 0.1, 1.0, 10.0, 100.0):
            model = LogisticRegression(
                C=regularization,
                solver="saga",
                l1_ratio=1.0 if penalty == "l1" else 0.0,
                max_iter=5_000,
                random_state=42,
            )
            cv_scores = cross_val_score(
                model,
                split.X_train,
                split.y_train,
                cv=cv,
                scoring="f1",
            )
            model.fit(split.X_train, split.y_train)
            predictions = model.predict(split.X_test)
            holdout = classification_metrics(split.y_test, predictions)
            zero_count = int((np.abs(model.coef_.ravel()) < 1e-12).sum())
            rows.append(
                {
                    "penalty": penalty,
                    "C": regularization,
                    "cv_f1_mean": float(cv_scores.mean()),
                    "cv_f1_std": float(cv_scores.std()),
                    "holdout_accuracy": holdout["accuracy"],
                    "holdout_f1": holdout["f1"],
                    "zero_coefficients": zero_count,
                }
            )
            fitted[(penalty, regularization)] = model

    return pd.DataFrame(rows), fitted


def main() -> None:
    split = load_chronological_split()
    cv = TimeSeriesSplit(n_splits=3)
    table, fitted = fit_regularized_models(split)

    docs = PROJECT_ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    learning_path = docs / "week4_day2_learning_curves.png"
    regularization_path = docs / "week4_day2_regularization_comparison.png"

    figure, axis = plt.subplots(figsize=(8, 5))
    for label, model in (
        ("L2 C=0.01", LogisticRegression(C=0.01, solver="saga", l1_ratio=0.0, max_iter=5_000, random_state=42)),
        ("L2 C=1.0", LogisticRegression(C=1.0, solver="saga", l1_ratio=0.0, max_iter=5_000, random_state=42)),
    ):
        train_sizes = [292, 365, 438, 511, 584]
        holdout_scores = []
        training_scores = []
        for train_size in train_sizes:
            model.fit(split.X_train.iloc[:train_size], split.y_train.iloc[:train_size])
            training_scores.append(
                classification_metrics(
                    split.y_train.iloc[:train_size],
                    model.predict(split.X_train.iloc[:train_size]),
                )["f1"]
            )
            holdout_scores.append(
                classification_metrics(
                    split.y_test,
                    model.predict(split.X_test),
                )["f1"]
            )
        axis.plot(train_sizes, training_scores, marker="o", label=f"{label} train")
        axis.plot(train_sizes, holdout_scores, marker="o", linestyle="--", label=f"{label} holdout")
    axis.set(
        title="Logistic Regression Learning Curves",
        xlabel="Training rows",
        ylabel="Cross-validation F1",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(learning_path, dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    for penalty in ("l1", "l2"):
        subset = table.loc[table["penalty"] == penalty]
        axis.plot(subset["C"], subset["holdout_f1"], marker="o", label=f"{penalty.upper()} holdout")
        axis.plot(subset["C"], subset["cv_f1_mean"], marker="x", linestyle="--", label=f"{penalty.upper()} CV")
    axis.set(
        title="Regularization Strength vs F1",
        xlabel="C (smaller = stronger regularization)",
        ylabel="F1",
        xscale="log",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(regularization_path, dpi=160)
    plt.close(figure)

    summary = table.to_dict(orient="records")
    summary_path = PROJECT_ROOT / "models" / "bias_variance_results.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table.to_csv(PROJECT_ROOT / "data" / "bias_variance_results.csv", index=False)

    print(table.round(4).to_string(index=False))
    print(f"\nSaved comparison to {summary_path}")
    print(f"Saved learning curves to {learning_path}")
    print(f"Saved regularization plot to {regularization_path}")


if __name__ == "__main__":
    main()
