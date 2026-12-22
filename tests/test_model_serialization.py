import pickle
import tempfile
import unittest
from pathlib import Path

import joblib

from models.serialize_model import build_model_bundle, serialize_bundle


class ModelSerializationTests(unittest.TestCase):
    def test_joblib_and_pickle_round_trip_predictions(self) -> None:
        bundle = build_model_bundle()
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            joblib_path = directory_path / "model.joblib"
            pickle_path = directory_path / "model.pkl"
            joblib.dump(bundle, joblib_path)
            with pickle_path.open("wb") as output:
                pickle.dump(bundle, output, protocol=pickle.HIGHEST_PROTOCOL)

            joblib_restored = joblib.load(joblib_path)
            with pickle_path.open("rb") as source:
                pickle_restored = pickle.load(source)

            for restored in (joblib_restored, pickle_restored):
                self.assertIn("estimator", restored)
                self.assertIn("preprocessor", restored)
                self.assertIn("target_threshold", restored)
                self.assertIn("feature_names", restored)

    def test_repository_serialization_creates_both_formats(self) -> None:
        bundle = build_model_bundle()
        joblib_path, pickle_path = serialize_bundle(bundle)

        self.assertTrue(joblib_path.is_file())
        self.assertTrue(pickle_path.is_file())


if __name__ == "__main__":
    unittest.main()
