from pathlib import Path
import json
import sys

import joblib
import pandas as pd
from scipy.stats import randint
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import (
    PROJECT_ROOT,
    append_metrics,
    classification_metrics,
    load_chronological_split,
)


def run_tuning() -> tuple[dict[str, object], dict[str, object]]:
    split = load_chronological_split()
    cv = TimeSeriesSplit(n_splits=3)

    svm_search = GridSearchCV(
        SVC(kernel="rbf", random_state=42),
        param_grid={
            "C": [0.1, 1.0, 10.0],
            "gamma": ["scale", 0.01, 0.001],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    svm_search.fit(split.X_train, split.y_train)

    knn_search = RandomizedSearchCV(
        KNeighborsClassifier(),
        param_distributions={
            "n_neighbors": randint(3, 31),
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
        n_iter=12,
        scoring="f1",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    knn_search.fit(split.X_train, split.y_train)

    search_results = {
        "svm_rbf_tuned": svm_search,
        "knn_tuned": knn_search,
    }
    holdout_results: dict[str, object] = {}

    for model_name, search in search_results.items():
        predictions = pd.Series(search.predict(split.X_test))
        metrics = classification_metrics(split.y_test, predictions)
        append_metrics(model_name, metrics)
        holdout_results[model_name] = {
            "metrics": metrics,
            "best_params": search.best_params_,
            "best_cv_f1": float(search.best_score_),
        }

        records = pd.DataFrame(
            {
                "date": split.test_dates.dt.date.astype(str),
                "actual_rentals": split.counts_test,
                "actual_high_demand": split.y_test,
                "predicted_high_demand": predictions.astype("int8"),
            }
        )
        output_path = PROJECT_ROOT / "data" / f"{model_name}_predictions.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        records.to_csv(output_path, index=False)
        joblib.dump(search.best_estimator_, PROJECT_ROOT / "models" / f"{model_name}.pkl")

    return holdout_results, {
        "svm_rbf_tuned": svm_search,
        "knn_tuned": knn_search,
    }


def main() -> None:
    holdout_results, searches = run_tuning()
    summary_path = PROJECT_ROOT / "models" / "hyperparameter_tuning_results.json"
    summary_path.write_text(
        json.dumps(holdout_results, indent=2),
        encoding="utf-8",
    )

    for model_name, result in holdout_results.items():
        metrics = result["metrics"]
        print(f"\n{model_name}")
        print(f"Best parameters: {result['best_params']}")
        print(f"Best training-CV F1: {result['best_cv_f1']:.3f}")
        print(
            f"Holdout accuracy: {metrics['accuracy']:.3f}; "
            f"Holdout F1: {metrics['f1']:.3f}"
        )

    print(f"\nSaved tuning summary to {summary_path}")
    print("Saved tuned estimators and holdout predictions in models/ and data/")


if __name__ == "__main__":
    main()
