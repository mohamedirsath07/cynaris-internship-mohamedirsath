from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import PROJECT_ROOT, load_chronological_split


def selection_rate_fairness(
    split: object,
    predictions: np.ndarray,
    group_column: str,
) -> dict[str, object]:
    source = pd.read_csv(PROJECT_ROOT / "data" / "cleaned_dataset.csv")
    dates = pd.to_datetime(source["dteday"], errors="coerce")
    ordered = source.assign(_date=dates).sort_values("_date")
    holdout_source = ordered.iloc[len(ordered) - len(predictions):].copy()
    holdout_source["predicted_high_demand"] = predictions

    rows = []
    for group, group_frame in holdout_source.groupby(group_column, dropna=False):
        rows.append(
            {
                "group": str(group),
                "group_size": int(len(group_frame)),
                "selection_rate": float(
                    group_frame["predicted_high_demand"].mean()
                ),
                "actual_high_demand_rate": float(
                    (group_frame["cnt"] >= split.threshold).mean()
                ),
            }
        )
    table = pd.DataFrame(rows)
    reference = float(table["selection_rate"].max())
    table["disparate_impact_vs_max"] = (
        table["selection_rate"] / reference if reference else np.nan
    )
    return table.to_dict(orient="records")


def local_linear_explanation(
    bundle: dict[str, object],
    split: object,
    row_index: int = 0,
) -> dict[str, object]:
    estimator = bundle["estimator"]
    feature_names = bundle["feature_names"]
    row = split.X_test.iloc[[row_index]]
    scores = estimator.coef_[0] * row.to_numpy()[0]
    ranked = sorted(
        zip(feature_names, scores, strict=True),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:10]
    probability = float(estimator.predict_proba(row)[0, 1])
    return {
        "row_index": row_index,
        "probability": probability,
        "top_contributions": [
            {"feature": feature, "coefficient_contribution": float(score)}
            for feature, score in ranked
        ],
    }


def main() -> None:
    split = load_chronological_split()
    model = LogisticRegression(max_iter=2_000, random_state=42)
    model.fit(split.X_train, split.y_train)
    predictions = model.predict(split.X_test)

    bundle = {
        "estimator": model,
        "feature_names": split.X_train.columns.tolist(),
        "target_threshold": split.threshold,
    }
    report = {
        "task": "Bike-share high-demand binary classification",
        "training_rows": len(split.X_train),
        "holdout_rows": len(split.X_test),
        "holdout_accuracy": float(accuracy_score(split.y_test, predictions)),
        "holdout_f1": float(f1_score(split.y_test, predictions, zero_division=0)),
        "threshold": float(split.threshold),
        "weather_groups": selection_rate_fairness(
            split,
            predictions,
            "weathersit",
        ),
        "workingday_groups": selection_rate_fairness(
            split,
            predictions,
            "workingday",
        ),
        "local_explanation": local_linear_explanation(
            bundle,
            split,
            row_index=0,
        ),
        "protected_attributes_available": False,
        "fairness_disclaimer": (
            "Weather and working-day are operational subgroups, not protected "
            "demographic attributes. Disparate-impact ratios are screening "
            "signals, not proof of discrimination."
        ),
    }

    output_path = PROJECT_ROOT / "models" / "responsible_ai_report.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Holdout accuracy: {report['holdout_accuracy']:.3f}")
    print(f"Holdout F1: {report['holdout_f1']:.3f}")
    print("\nWeather fairness screening:")
    print(pd.DataFrame(report["weather_groups"]).round(4).to_string(index=False))
    print("\nWorking-day fairness screening:")
    print(pd.DataFrame(report["workingday_groups"]).round(4).to_string(index=False))
    print("\nTop coefficient contributions for first holdout row:")
    print(pd.DataFrame(report["local_explanation"]["top_contributions"]).to_string(index=False))
    print(f"\nSaved responsible-AI report to {output_path}")


if __name__ == "__main__":
    main()
