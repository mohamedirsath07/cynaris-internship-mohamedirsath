from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api.model_api import app


REQUEST = {
    "dteday": "2012-12-31",
    "season": 1,
    "yr": 1,
    "mnth": 12,
    "holiday": 0,
    "weekday": 1,
    "workingday": 1,
    "weathersit": 2,
    "temp": 0.245833,
    "atemp": 0.2576,
    "hum": 0.498333,
    "windspeed": 0.2151,
}


def main() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        prediction = client.post("/predict", json=REQUEST)
        print("Health:", health.status_code, health.json())
        print("Prediction:", prediction.status_code, prediction.json())


if __name__ == "__main__":
    main()
