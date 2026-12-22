from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.svm import SVC

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import (
    PROJECT_ROOT,
    append_metrics,
    append_prediction_records,
    classification_metrics,
    load_chronological_split,
    make_prediction_records,
)


MODELS = {
    "svm_rbf": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
}


def main() -> None:
    split = load_chronological_split()
    records_path = PROJECT_ROOT / "data" / "svm_knn_scored_records.csv"

    for model_name, model in MODELS.items():
        model.fit(split.X_train, split.y_train)
        predictions = pd.Series(model.predict(split.X_test))
        probabilities = pd.Series(model.predict_proba(split.X_test)[:, 1])
        metrics = classification_metrics(split.y_test, predictions)
        append_metrics(model_name, metrics)
        records = make_prediction_records(
            model_name,
            split,
            predictions,
            probabilities,
        )
        append_prediction_records(records, model_name, records_path)

        print(f"\n{model_name}")
        print(f"Accuracy: {metrics['accuracy']:.3f}; F1: {metrics['f1']:.3f}")
        print(classification_report(split.y_test, predictions, target_names=["low demand", "high demand"]))

        artifact_name = "svm_rbf_classifier.pkl" if model_name == "svm_rbf" else "knn_k5_classifier.pkl"
        joblib.dump(model, PROJECT_ROOT / "models" / artifact_name)
        print(f"Model saved to {PROJECT_ROOT / 'models' / artifact_name}")

    print(f"\nScored records appended to {records_path}")


if __name__ == "__main__":
    main()
