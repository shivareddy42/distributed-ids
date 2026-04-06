"""MQTT Client wrapper for pub/sub communication between nodes."""

import logging
import json
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class MQTTClient:
    """Lightweight MQTT pub/sub wrapper around paho-mqtt."""

    def __init__(self, broker: str = "localhost", port: int = 1883, client_id: str = "client"):
        self.broker = broker
        self.port = port
        self.client_id = client_id
        self._client = None
        self._callbacks: dict[str, Callable] = {}

    def connect(self):
        import paho.mqtt.client as mqtt
        self._client = mqtt.Client(client_id=self.client_id)
        self._client.on_message = self._on_message
        self._client.connect(self.broker, self.port)
        self._client.loop_start()
        logger.info(f"Connected to MQTT broker at {self.broker}:{self.port}")

    def subscribe(self, topic: str, callback: Callable):
        self._callbacks[topic] = callback
        self._client.subscribe(topic)
        logger.info(f"Subscribed to {topic}")

    def publish(self, topic: str, payload: str):
        self._client.publish(topic, payload)

    def _on_message(self, client, userdata, msg):
        topic = msg.topic
        payload = msg.payload.decode("utf-8")
        for pattern, callback in self._callbacks.items():
            if self._topic_matches(pattern, topic):
                callback(payload)

    @staticmethod
    def _topic_matches(pattern: str, topic: str) -> bool:
        pattern_parts = pattern.split("/")
        topic_parts = topic.split("/")
        for p, t in zip(pattern_parts, topic_parts):
            if p == "+":
                continue
            if p == "#":
                return True
            if p != t:
                return False
        return len(pattern_parts) == len(topic_parts)

    def disconnect(self):
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
