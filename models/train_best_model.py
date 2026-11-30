from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import PROJECT_ROOT
from preprocessing.pipeline import preprocess


MODEL_REGISTRY = {
    "logistic_regression_baseline": LogisticRegression,
}


def select_best_model(results_path: Path) -> tuple[str, float]:
    """Choose the model with the highest recorded holdout F1 score."""
    results = pd.read_csv(results_path)
    if not {"model_name", "metric_name", "score"}.issubset(results.columns):
        raise ValueError("Results file is missing required metric columns.")

    f1_scores = results.loc[results["metric_name"] == "f1"]
    if f1_scores.empty:
        raise ValueError("No F1 scores are available for model selection.")

    latest = (
        f1_scores.sort_values("date")
        .drop_duplicates("model_name", keep="last")
        .sort_values("score", ascending=False)
    )
    for row in latest.itertuples(index=False):
        if row.model_name in MODEL_REGISTRY:
            return str(row.model_name), float(row.score)

    raise ValueError("No model with a full-data retraining implementation was scored.")


def train_best_model(
    dataset_path: Path | None = None,
    results_path: Path | None = None,
    model_path: Path | None = None,
) -> dict[str, object]:
    """Select the best F1 model, refit on all rows, and save a serving bundle."""
    source_path = dataset_path or PROJECT_ROOT / "data" / "cleaned_dataset.csv"
    score_path = results_path or PROJECT_ROOT / "models" / "results.csv"
    output_path = model_path or PROJECT_ROOT / "models" / "best_model.pkl"
    model_name, selection_f1 = select_best_model(score_path)

    dataset = pd.read_csv(source_path)
    X, rental_counts, preprocessor = preprocess(
        dataset, return_preprocessor=True
    )
    demand_threshold = float(rental_counts.median())
    target = (rental_counts >= demand_threshold).astype("int8")

    estimator = MODEL_REGISTRY[model_name](max_iter=2_000, random_state=42)
    estimator.fit(X, target)
    bundle: dict[str, object] = {
        "model_name": model_name,
        "estimator": estimator,
        "preprocessor": preprocessor,
        "target_threshold": demand_threshold,
        "feature_names": X.columns.tolist(),
        "training_rows": len(dataset),
        "training_date_start": pd.to_datetime(dataset["dteday"]).min().date().isoformat(),
        "training_date_end": pd.to_datetime(dataset["dteday"]).max().date().isoformat(),
        "selection_metric": "f1",
        "selection_holdout_f1": selection_f1,
        "refit_on_full_dataset": True,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return bundle


def main() -> None:
    bundle = train_best_model()
    print(
        f"Selected {bundle['model_name']} by holdout F1="
        f"{bundle['selection_holdout_f1']:.3f}"
    )
    print(
        f"Refit on {bundle['training_rows']} rows "
        f"({bundle['training_date_start']} through {bundle['training_date_end']})"
    )
    print(f"High-demand threshold: {bundle['target_threshold']:.0f} rentals/day")
    print(f"Saved full-data model bundle to {PROJECT_ROOT / 'models' / 'best_model.pkl'}")


if __name__ == "__main__":
    main()
