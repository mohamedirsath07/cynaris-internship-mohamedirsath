from pathlib import Path
import json
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.modeling import PROJECT_ROOT


DATA_PATH = PROJECT_ROOT / "data" / "sentiment_reviews.csv"


def load_sentiment_data() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(DATA_PATH)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("Sentiment dataset requires text and label columns.")
    if frame.isna().any().any():
        raise ValueError("Sentiment dataset contains missing values.")
    labels = frame["label"].astype("category")
    if set(labels.cat.categories) != {"negative", "neutral", "positive"}:
        raise ValueError("Sentiment dataset must contain three label classes.")
    return frame, labels


def train_sentiment_models(
    test_size: float = 0.30,
) -> tuple[dict[str, object], dict[str, object], pd.DataFrame]:
    frame, labels = load_sentiment_data()
    text_train, text_test, label_train, label_test = train_test_split(
        frame["text"],
        labels,
        test_size=test_size,
        random_state=42,
        stratify=labels,
    )

    models = {
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5_000)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2_000,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5_000)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    results = {}
    prediction_rows = []
    for model_name, pipeline in models.items():
        pipeline.fit(text_train, label_train)
        predictions = pipeline.predict(text_test)
        metrics = {
            "accuracy": float(accuracy_score(label_test, predictions)),
            "f1_macro": float(
                f1_score(label_test, predictions, average="macro", zero_division=0)
            ),
            "confusion_matrix": confusion_matrix(
                label_test,
                predictions,
                labels=["negative", "neutral", "positive"],
            ).tolist(),
            "classification_report": classification_report(
                label_test,
                predictions,
                labels=["negative", "neutral", "positive"],
                zero_division=0,
                output_dict=True,
            ),
        }
        results[model_name] = {
            "pipeline": pipeline,
            "metrics": metrics,
        }
        prediction_rows.extend(
            {
                "model_name": model_name,
                "text": text,
                "actual": actual,
                "predicted": predicted,
            }
            for text, actual, predicted in zip(
                text_test,
                label_test,
                predictions,
                strict=True,
            )
        )

    return results, {
        "text_test": text_test,
        "label_test": label_test,
    }, pd.DataFrame(prediction_rows)


def main() -> None:
    results, test_data, predictions = train_sentiment_models()
    models_dir = PROJECT_ROOT / "models"
    data_dir = PROJECT_ROOT / "data"
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for model_name, result in results.items():
        joblib.dump(
            result["pipeline"],
            models_dir / f"{model_name}_sentiment.joblib",
        )
        summary[model_name] = result["metrics"]

    predictions.to_csv(
        data_dir / "sentiment_predictions.csv",
        index=False,
    )
    (models_dir / "sentiment_results.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    for model_name, result in results.items():
        metrics = result["metrics"]
        print(f"\n{model_name}")
        print(f"Accuracy: {metrics['accuracy']:.3f}")
        print(f"Macro F1: {metrics['f1_macro']:.3f}")
        print("Confusion matrix:")
        print(pd.DataFrame(
            metrics["confusion_matrix"],
            index=["negative", "neutral", "positive"],
            columns=["negative", "neutral", "positive"],
        ).to_string())

    print(f"\nSaved predictions to {data_dir / 'sentiment_predictions.csv'}")
    print(f"Saved metric summary to {models_dir / 'sentiment_results.json'}")


if __name__ == "__main__":
    main()
