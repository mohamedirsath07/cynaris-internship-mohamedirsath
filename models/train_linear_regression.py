from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import PROJECT_ROOT, append_metrics, load_chronological_split


MODELS = {
    "linear_regression": LinearRegression(),
    "ridge_regression": Ridge(alpha=1.0),
    "lasso_regression": Lasso(alpha=0.01, max_iter=20_000),
}


def regression_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Return comparable holdout regression metrics."""
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": float(mean_squared_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def main() -> None:
    split = load_chronological_split()
    predictions_path = PROJECT_ROOT / "models" / "linear_regression_predictions.csv"
    metric_rows = []
    predictions_by_model = {}

    for model_name, model in MODELS.items():
        model.fit(split.X_train, split.counts_train)
        predictions = pd.Series(
            model.predict(split.X_test),
            name="predicted_rentals",
        )
        predictions_by_model[model_name] = predictions
        metrics = regression_metrics(split.counts_test, predictions)
        append_metrics(model_name, metrics)
        metric_rows.append({"model_name": model_name, **metrics})

    metric_table = pd.DataFrame(metric_rows)
    records = pd.DataFrame(
        {
            "date": split.test_dates.dt.date.astype(str),
            "actual_rentals": split.counts_test,
            "linear_regression_prediction": predictions_by_model[
                "linear_regression"
            ].clip(lower=0),
            "ridge_prediction": predictions_by_model["ridge_regression"].clip(
                lower=0
            ),
            "lasso_prediction": predictions_by_model["lasso_regression"].clip(
                lower=0
            ),
        }
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(predictions_path, index=False)

    linear_model = MODELS["linear_regression"]
    joblib.dump(
        {
            "model": linear_model,
            "preprocessor": split.preprocessor,
            "feature_names": split.X_train.columns.tolist(),
        },
        PROJECT_ROOT / "models" / "linear_regression_model.pkl",
    )

    print(
        f"Training rows: {len(split.X_train)}; "
        f"holdout rows: {len(split.X_test)}"
    )
    print(
        f"Dates: {split.train_dates.min().date()}–"
        f"{split.train_dates.max().date()} "
        f"to {split.test_dates.min().date()}–"
        f"{split.test_dates.max().date()}"
    )
    print("\nHoldout regression metrics:")
    print(metric_table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    coefficients = pd.DataFrame(
        {
            "feature": split.X_train.columns,
            "linear": MODELS["linear_regression"].coef_,
            "ridge": MODELS["ridge_regression"].coef_,
            "lasso": MODELS["lasso_regression"].coef_,
        }
    ).sort_values("linear", key=abs, ascending=False)
    print("\nLargest absolute Linear Regression coefficients:")
    print(coefficients.head(10).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    lasso_zero_count = int((coefficients["lasso"].abs() < 1e-12).sum())
    print(f"Lasso coefficients exactly/near zero: {lasso_zero_count}")
    print(f"\nPredictions saved to {predictions_path}")
    print(
        "Linear regression artifact saved to "
        f"{PROJECT_ROOT / 'models' / 'linear_regression_model.pkl'}"
    )


if __name__ == "__main__":
    main()
