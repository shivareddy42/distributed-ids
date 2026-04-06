"""
Edge Node
Runs local anomaly detection on IoT network traffic, publishes
predictions via MQTT, and participates in federated model updates.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import yaml

from .detector import AnomalyDetector
from .feature_engine import FeatureExtractor
from .mqtt_client import MQTTClient

logger = logging.getLogger(__name__)


class EdgeNode:
    """
    IoT edge node that performs local intrusion detection
    and participates in federated learning.
    """

    def __init__(self, node_id: str, config: dict):
        self.node_id = node_id
        self.config = config

        self.detector = AnomalyDetector(
            model_type=config["node"]["model"],
            threshold=config["node"]["detection_threshold"],
        )
        self.feature_extractor = FeatureExtractor()
        self.mqtt = MQTTClient(
            broker=config["node"]["mqtt"]["broker"],
            port=config["node"]["mqtt"]["port"],
            client_id=f"edge-{node_id}",
        )

        self.predictions_topic = config["node"]["mqtt"]["topic_predictions"]
        self.models_topic = config["node"]["mqtt"]["topic_models"]
        self.training_interval = config["node"]["training_interval"]
        self.last_train_time = 0
        self.local_buffer = []

        # Stats
        self.total_processed = 0
        self.total_anomalies = 0

    def start(self):
        """Start the edge node: connect MQTT, subscribe to model updates."""
        self.mqtt.connect()
        self.mqtt.subscribe(
            f"{self.models_topic}/global",
            callback=self._on_global_model_update,
        )
        logger.info(f"Edge node '{self.node_id}' started")

    def process_traffic(self, raw_data: dict) -> dict:
        """
        Process a single network traffic record.

        Args:
            raw_data: Raw network traffic features.

        Returns:
            Detection result with anomaly score and label.
        """
        features = self.feature_extractor.transform(raw_data)
        score, is_anomaly = self.detector.predict(features)

        self.total_processed += 1
        if is_anomaly:
            self.total_anomalies += 1

        result = {
            "node_id": self.node_id,
            "timestamp": time.time(),
            "score": float(score),
            "is_anomaly": bool(is_anomaly),
            "features": features.tolist(),
        }

        # Publish prediction
        self.mqtt.publish(
            self.predictions_topic,
            json.dumps(result),
        )

        # Buffer for local retraining
        self.local_buffer.append(features)
        self._maybe_retrain()

        return result

    def _maybe_retrain(self):
        """Retrain local model if enough time has passed."""
        now = time.time()
        if (
            now - self.last_train_time >= self.training_interval
            and len(self.local_buffer) >= 100
        ):
            logger.info(
                f"[{self.node_id}] Retraining on {len(self.local_buffer)} samples"
            )
            data = np.array(self.local_buffer)
            self.detector.fit(data)
            self.last_train_time = now
            self.local_buffer = []

            # Share updated weights
            weights = self.detector.get_weights()
            self.mqtt.publish(
                f"{self.models_topic}/local/{self.node_id}",
                json.dumps({
                    "node_id": self.node_id,
                    "weights": weights,
                    "n_samples": len(data),
                    "timestamp": now,
                }),
            )

    def _on_global_model_update(self, payload: str):
        """Receive aggregated global model from the central server."""
        data = json.loads(payload)
        logger.info(f"[{self.node_id}] Received global model update")
        self.detector.set_weights(data["weights"])

    @property
    def stats(self) -> dict:
        return {
            "node_id": self.node_id,
            "total_processed": self.total_processed,
            "total_anomalies": self.total_anomalies,
            "anomaly_rate": (
                self.total_anomalies / max(self.total_processed, 1)
            ),
            "buffer_size": len(self.local_buffer),
        }


def main():
    parser = argparse.ArgumentParser(description="IDS Edge Node")
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--config", default="configs/node.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    node = EdgeNode(args.node_id, config)
    node.start()

    logger.info(f"Node {args.node_id} running. Waiting for traffic...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info(f"Node {args.node_id} shutting down. Stats: {node.stats}")


if __name__ == "__main__":
    main()
