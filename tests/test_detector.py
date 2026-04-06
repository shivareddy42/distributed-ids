"""Tests for anomaly detection components."""
import numpy as np
import pytest
from src.detector import AnomalyDetector
from src.feature_engine import FeatureExtractor


class TestAnomalyDetector:
    def test_isolation_forest_fit_predict(self):
        det = AnomalyDetector(model_type="isolation_forest", threshold=0.5)
        data = np.random.randn(200, 41).astype(np.float32)
        det.fit(data)
        score, is_anomaly = det.predict(data[0])
        assert 0 <= score <= 1
        assert isinstance(is_anomaly, bool)

    def test_unfitted_returns_default(self):
        det = AnomalyDetector(model_type="isolation_forest")
        score, is_anomaly = det.predict(np.zeros(41))
        assert score == 0.5
        assert is_anomaly is False

    def test_get_weights(self):
        det = AnomalyDetector(model_type="isolation_forest")
        data = np.random.randn(100, 41).astype(np.float32)
        det.fit(data)
        weights = det.get_weights()
        assert "n_estimators" in weights


class TestFeatureExtractor:
    def test_transform_dict(self):
        fe = FeatureExtractor()
        raw = {f"feature_{i}": float(i) for i in range(41)}
        features = fe.transform(raw)
        assert features.shape == (41,)

    def test_normalization(self):
        fe = FeatureExtractor()
        data = np.random.randn(100, 41).astype(np.float32)
        fe.fit(data)
        normalized = fe.transform(data[0])
        assert abs(np.mean(normalized)) < 5
