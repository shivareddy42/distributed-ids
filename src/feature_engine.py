"""Feature extraction from raw network traffic data."""

import numpy as np
from typing import Optional


class FeatureExtractor:
    """
    Extracts and normalizes features from raw network traffic.
    Supports NSL-KDD and CICIDS2017 feature formats.
    """

    # NSL-KDD numeric feature indices
    NUMERIC_FEATURES = [0, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]

    def __init__(self):
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None

    def fit(self, data: np.ndarray):
        """Compute normalization stats from training data."""
        self._mean = np.mean(data, axis=0)
        self._std = np.std(data, axis=0) + 1e-8

    def transform(self, raw_data: dict | np.ndarray) -> np.ndarray:
        """Transform raw traffic record into normalized feature vector."""
        if isinstance(raw_data, dict):
            features = np.array([
                raw_data.get(f"feature_{i}", 0.0)
                for i in range(41)
            ], dtype=np.float32)
        elif isinstance(raw_data, np.ndarray):
            features = raw_data.astype(np.float32)
        else:
            features = np.array(raw_data, dtype=np.float32)

        if self._mean is not None:
            features = (features - self._mean) / self._std

        return features
