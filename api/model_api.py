from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from preprocessing.cleaning import clean_missing_values
from preprocessing.features import engineer_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
SENTIMENT_MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_sentiment.joblib"
EXCLUDED_FEATURES = {"instant", "casual", "registered", "cnt", "dteday"}


class BikeDayRequest(BaseModel):
    dteday: str
    season: int = Field(ge=1, le=4)
    yr: int = Field(ge=0, le=1)
    mnth: int = Field(ge=1, le=12)
    holiday: int = Field(ge=0, le=1)
    weekday: int = Field(ge=0, le=6)
    workingday: int = Field(ge=0, le=1)
    weathersit: int = Field(ge=1, le=4)
    temp: float = Field(ge=0.0, le=1.0)
    atemp: float = Field(ge=0.0, le=1.0)
    hum: float = Field(ge=0.0, le=1.0)
    windspeed: float = Field(ge=0.0, le=1.0)

    @field_validator("dteday")
    @classmethod
    def validate_date(cls, value: str) -> str:
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError("dteday must be a valid ISO date")
        return parsed.date().isoformat()


class PredictionResponse(BaseModel):
    date: str
    predicted_high_demand: Literal[0, 1]
    high_demand_probability: float
    threshold: float


class SentimentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2_000)


class SentimentResponse(BaseModel):
    text: str
    sentiment: str


@lru_cache(maxsize=1)
def load_model_bundle() -> dict[str, object]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_sentiment_model():
    if not SENTIMENT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Sentiment artifact not found: {SENTIMENT_MODEL_PATH}"
        )
    return joblib.load(SENTIMENT_MODEL_PATH)


app = FastAPI(
    title="Bike Demand Prediction API",
    description="Serves a serialized logistic high-demand classifier.",
)


@app.get("/health")
def health() -> dict[str, object]:
    try:
        bundle = load_model_bundle()
        return {
            "status": "ok",
            "model_name": bundle["model_name"],
            "artifact": str(MODEL_PATH),
        }
    except Exception as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/predict", response_model=PredictionResponse)
def predict(request: BikeDayRequest) -> PredictionResponse:
    try:
        bundle = load_model_bundle()
        raw = pd.DataFrame([request.model_dump()])
        engineered = engineer_features(clean_missing_values(raw))
        features = engineered[
            [
                column
                for column in engineered.columns
                if column not in EXCLUDED_FEATURES
            ]
        ]
        transformed_array = bundle["preprocessor"].transform(features)
        transformed = pd.DataFrame(
            transformed_array,
            columns=bundle["feature_names"],
        )
        estimator = bundle["estimator"]
        probability = float(estimator.predict_proba(transformed)[0, 1])
        threshold = float(bundle["target_threshold"])
        prediction = int(probability >= 0.5)
        return PredictionResponse(
            date=request.dteday,
            predicted_high_demand=prediction,
            high_demand_probability=probability,
            threshold=threshold,
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/sentiment", response_model=SentimentResponse)
def sentiment(request: SentimentRequest) -> SentimentResponse:
    try:
        pipeline = load_sentiment_model()
        sentiment_label = str(pipeline.predict([request.text])[0])
        return SentimentResponse(text=request.text, sentiment=sentiment_label)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
