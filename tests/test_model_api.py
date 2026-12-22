import unittest

from fastapi.testclient import TestClient

from api.model_api import app


VALID_REQUEST = {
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


class ModelApiTests(unittest.TestCase):
    def test_health_and_prediction_routes(self) -> None:
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            response = client.post("/predict", json=VALID_REQUEST)
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertIn(body["predicted_high_demand"], (0, 1))
            self.assertGreaterEqual(body["high_demand_probability"], 0.0)
            self.assertLessEqual(body["high_demand_probability"], 1.0)
            self.assertGreater(body["threshold"], 0)

    def test_invalid_request_is_rejected(self) -> None:
        with TestClient(app) as client:
            invalid = dict(VALID_REQUEST)
            invalid["temp"] = 2.0
            response = client.post("/predict", json=invalid)
            self.assertEqual(response.status_code, 422)

    def test_sentiment_route_uses_trained_artifact(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/sentiment",
                json={"text": "The product is excellent and easy to use"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn(response.json()["sentiment"], {"negative", "neutral", "positive"})


if __name__ == "__main__":
    unittest.main()
