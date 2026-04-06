"""
Anomaly Detection Models
Supports Isolation Forest and Autoencoder-based detection.
"""

import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """
    Pluggable anomaly detection with support for:
    - Isolation Forest (sklearn)
    - Autoencoder (PyTorch)
    """

    def __init__(self, model_type: str = "isolation_forest", threshold: float = 0.85):
        self.model_type = model_type
        self.threshold = threshold
        self.model = None
        self._fitted = False

        if model_type == "isolation_forest":
            self._init_isolation_forest()
        elif model_type == "autoencoder":
            self._init_autoencoder()
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _init_isolation_forest(self):
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.1,
            random_state=42,
            n_jobs=-1,
        )

    def _init_autoencoder(self):
        import torch
        import torch.nn as nn

        class Autoencoder(nn.Module):
            def __init__(self, input_dim=41, encoding_dim=16):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, encoding_dim),
                    nn.ReLU(),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(encoding_dim, 32),
                    nn.ReLU(),
                    nn.Linear(32, input_dim),
                )

            def forward(self, x):
                encoded = self.encoder(x)
                decoded = self.decoder(encoded)
                return decoded

        self.model = Autoencoder()
        self._reconstruction_errors = []

    def fit(self, data: np.ndarray):
        """Train the detector on normal traffic data."""
        if self.model_type == "isolation_forest":
            self.model.fit(data)
            self._fitted = True
            logger.info(f"IsolationForest fitted on {len(data)} samples")

        elif self.model_type == "autoencoder":
            import torch
            from torch.utils.data import DataLoader, TensorDataset

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(device)
            self.model.train()

            tensor_data = torch.FloatTensor(data).to(device)
            dataset = TensorDataset(tensor_data, tensor_data)
            loader = DataLoader(dataset, batch_size=64, shuffle=True)

            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
            criterion = torch.nn.MSELoss()

            for epoch in range(10):
                total_loss = 0
                for batch_x, batch_y in loader:
                    optimizer.zero_grad()
                    output = self.model(batch_x)
                    loss = criterion(output, batch_y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

            self._fitted = True
            # Compute threshold from training reconstruction errors
            self.model.eval()
            with torch.no_grad():
                reconstructed = self.model(tensor_data)
                errors = torch.mean((tensor_data - reconstructed) ** 2, dim=1)
                self._reconstruction_errors = errors.cpu().numpy()

            logger.info(f"Autoencoder fitted on {len(data)} samples")

    def predict(self, features: np.ndarray) -> tuple[float, bool]:
        """
        Predict anomaly score for a single sample.

        Returns:
            (anomaly_score, is_anomaly) tuple.
        """
        if not self._fitted:
            return 0.5, False

        features = features.reshape(1, -1)

        if self.model_type == "isolation_forest":
            score = -self.model.score_samples(features)[0]
            # Normalize to [0, 1]
            score = min(max(score, 0), 1)
            is_anomaly = score > self.threshold
            return score, is_anomaly

        elif self.model_type == "autoencoder":
            import torch
            self.model.eval()
            with torch.no_grad():
                tensor = torch.FloatTensor(features)
                reconstructed = self.model(tensor)
                error = torch.mean((tensor - reconstructed) ** 2).item()

            # Normalize using training error distribution
            if len(self._reconstruction_errors) > 0:
                mean_err = np.mean(self._reconstruction_errors)
                std_err = np.std(self._reconstruction_errors) + 1e-8
                score = (error - mean_err) / std_err
                score = 1 / (1 + np.exp(-score))  # sigmoid normalize
            else:
                score = min(error, 1.0)

            is_anomaly = score > self.threshold
            return float(score), is_anomaly

    def get_weights(self) -> list | dict:
        """Export model weights for federated aggregation."""
        if self.model_type == "isolation_forest":
            # Serialize tree parameters
            return {
                "n_estimators": self.model.n_estimators,
                "offset_": float(self.model.offset_),
            }
        elif self.model_type == "autoencoder":
            import torch
            return {
                name: param.cpu().numpy().tolist()
                for name, param in self.model.state_dict().items()
            }

    def set_weights(self, weights):
        """Import model weights from federated aggregation."""
        if self.model_type == "autoencoder":
            import torch
            state_dict = {
                name: torch.FloatTensor(param)
                for name, param in weights.items()
            }
            self.model.load_state_dict(state_dict)
            self._fitted = True
