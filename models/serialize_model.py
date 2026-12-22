from pathlib import Path
import pickle
import sys

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import PROJECT_ROOT, load_chronological_split
def build_model_bundle() -> dict[str, object]:
    split = load_chronological_split()
    estimator = LogisticRegression(max_iter=2_000, random_state=42)
    estimator.fit(split.X_train, split.y_train)

    return {
        "model_name": "logistic_regression_baseline",
        "estimator": estimator,
        "preprocessor": split.preprocessor,
        "target_threshold": split.threshold,
        "feature_names": split.X_train.columns.tolist(),
        "training_rows": len(split.X_train),
        "holdout_rows": len(split.X_test),
        "training_date_start": split.train_dates.min().date().isoformat(),
        "training_date_end": split.train_dates.max().date().isoformat(),
        "holdout_date_start": split.test_dates.min().date().isoformat(),
        "holdout_date_end": split.test_dates.max().date().isoformat(),
        "serializer": "joblib-and-pickle",
    }


def serialize_bundle(bundle: dict[str, object]) -> tuple[Path, Path]:
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib_path = models_dir / "serialized_model.joblib"
    pickle_path = models_dir / "serialized_model.pkl"

    joblib.dump(bundle, joblib_path)
    with pickle_path.open("wb") as output:
        pickle.dump(bundle, output, protocol=pickle.HIGHEST_PROTOCOL)

    return joblib_path, pickle_path

def main() -> None:
    bundle = build_model_bundle()
    joblib_path, pickle_path = serialize_bundle(bundle)

    joblib_restored = joblib.load(joblib_path)
    with pickle_path.open("rb") as source:
        pickle_restored = pickle.load(source)

    split = load_chronological_split()
    joblib_predictions = joblib_restored["estimator"].predict(split.X_test)
    pickle_predictions = pickle_restored["estimator"].predict(split.X_test)
    original_predictions = bundle["estimator"].predict(split.X_test)

    joblib_matches = bool((joblib_predictions == original_predictions).all())
    pickle_matches = bool((pickle_predictions == original_predictions).all())

    smoke_path = PROJECT_ROOT / "data" / "serialization_smoke_test.csv"
    pd.DataFrame(
        {
            "date": split.test_dates.dt.date.astype(str),
            "actual_high_demand": split.y_test,
            "predicted_high_demand": pickle_predictions.astype("int8"),
        }
    ).to_csv(smoke_path, index=False)

    print(f"Joblib artifact: {joblib_path}")
    print(f"Pickle artifact: {pickle_path}")
    print(f"Joblib predictions match in-memory: {joblib_matches}")
    print(f"Pickle predictions match in-memory: {pickle_matches}")
    print(f"Serialized holdout rows: {len(split.X_test)}")
    print(f"Smoke-test predictions saved to {smoke_path}")


if __name__ == "__main__":
    main()
