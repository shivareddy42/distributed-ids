"""
Central Aggregator
Collects local model updates from edge nodes and performs
Federated Averaging (FedAvg) to produce a global model.
"""

import json
import logging
import time
import threading
from collections import defaultdict

import numpy as np
import yaml

from .mqtt_client import MQTTClient

logger = logging.getLogger(__name__)


class FederatedAggregator:
    """
    Aggregates model weights from edge nodes using FedAvg.

    FedAvg weighted average:
        w_global = sum(n_k * w_k) / sum(n_k)

    where n_k is the number of training samples at node k
    and w_k is the model weights from node k.
    """

    def __init__(self, config: dict):
        self.config = config
        agg_cfg = config["aggregator"]

        self.mqtt = MQTTClient(
            broker=agg_cfg["mqtt"]["broker"],
            port=agg_cfg["mqtt"]["port"],
            client_id="aggregator",
        )

        self.models_topic = agg_cfg["mqtt"]["topic_models"]
        self.min_nodes = agg_cfg.get("min_nodes_for_aggregation", 2)
        self.aggregation_interval = agg_cfg.get("aggregation_interval", 60)

        # Pending local updates: node_id -> {weights, n_samples, timestamp}
        self.pending_updates: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.global_weights = None
        self.round_number = 0

    def start(self):
        """Start the aggregator: connect MQTT, subscribe to local updates."""
        self.mqtt.connect()
        self.mqtt.subscribe(
            f"{self.models_topic}/local/+",
            callback=self._on_local_update,
        )

        # Start aggregation loop
        self._running = True
        self._thread = threading.Thread(target=self._aggregation_loop, daemon=True)
        self._thread.start()

        logger.info(
            f"Aggregator started. Waiting for updates from {self.min_nodes}+ nodes."
        )

    def _on_local_update(self, payload: str):
        """Receive a local model update from an edge node."""
        data = json.loads(payload)
        node_id = data["node_id"]

        with self._lock:
            self.pending_updates[node_id] = {
                "weights": data["weights"],
                "n_samples": data["n_samples"],
                "timestamp": data["timestamp"],
            }

        logger.info(
            f"Received update from {node_id} "
            f"({data['n_samples']} samples). "
            f"Pending: {len(self.pending_updates)} nodes."
        )

    def _aggregation_loop(self):
        """Periodically check for enough updates and aggregate."""
        while self._running:
            time.sleep(self.aggregation_interval)

            with self._lock:
                if len(self.pending_updates) < self.min_nodes:
                    continue

                updates = dict(self.pending_updates)
                self.pending_updates.clear()

            self._aggregate(updates)

    def _aggregate(self, updates: dict[str, dict]):
        """
        Perform Federated Averaging across node updates.

        Weighted average: w_global = sum(n_k * w_k) / sum(n_k)
        """
        self.round_number += 1
        node_ids = list(updates.keys())
        total_samples = sum(u["n_samples"] for u in updates.values())

        logger.info(
            f"Round {self.round_number}: Aggregating {len(updates)} nodes, "
            f"{total_samples} total samples"
        )

        # Weighted average of all model parameters
        first_weights = updates[node_ids[0]]["weights"]

        if isinstance(first_weights, list):
            # Flat weight vector
            aggregated = np.zeros(len(first_weights))
            for node_id, update in updates.items():
                w = np.array(update["weights"])
                n = update["n_samples"]
                aggregated += (n / total_samples) * w
            self.global_weights = aggregated.tolist()

        elif isinstance(first_weights, dict):
            # Named parameter dict
            aggregated = {}
            for key in first_weights:
                aggregated[key] = np.zeros_like(np.array(first_weights[key]))
                for node_id, update in updates.items():
                    w = np.array(update["weights"][key])
                    n = update["n_samples"]
                    aggregated[key] += (n / total_samples) * w
                aggregated[key] = aggregated[key].tolist()
            self.global_weights = aggregated

        # Broadcast global model
        self.mqtt.publish(
            f"{self.models_topic}/global",
            json.dumps({
                "round": self.round_number,
                "weights": self.global_weights,
                "n_nodes": len(updates),
                "total_samples": total_samples,
                "timestamp": time.time(),
            }),
        )

        logger.info(f"Round {self.round_number}: Global model published")

    def stop(self):
        self._running = False
        self.mqtt.disconnect()
