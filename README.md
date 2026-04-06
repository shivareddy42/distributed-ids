# Distributed IoT Intrusion Detection System

A distributed ML pipeline for detecting network intrusions across IoT edge nodes using federated anomaly detection, MQTT messaging, and real-time monitoring.

## Architecture

```
IoT Edge Nodes                    Aggregation Layer              Dashboard
┌─────────────┐
│  Node 1     │──┐
│  Local ML   │  │    ┌──────────────────┐     ┌──────────────┐
└─────────────┘  ├───►│  MQTT Broker     │────►│  Streamlit   │
┌─────────────┐  │    │  (Mosquitto)     │     │  Dashboard   │
│  Node 2     │──┤    └────────┬─────────┘     └──────────────┘
│  Local ML   │  │             │
└─────────────┘  │    ┌────────▼─────────┐
┌─────────────┐  │    │  Central         │
│  Node N     │──┘    │  Aggregator      │
│  Local ML   │       │  (Fed. Avg)      │
└─────────────┘       └──────────────────┘
```

Each edge node runs a lightweight anomaly detection model locally. Predictions and model updates are shared via MQTT. The central aggregator performs federated averaging to improve the global model without sharing raw data.

## Features

- **Edge-based Detection** — Each node runs an Isolation Forest / Autoencoder locally, classifying traffic in real time without sending raw data to a central server.
- **Federated Learning** — Model weights are aggregated using Federated Averaging (FedAvg), preserving data privacy across nodes.
- **MQTT Communication** — Lightweight pub/sub messaging between nodes and the aggregator using Mosquitto.
- **Real-time Dashboard** — Streamlit-based monitoring showing per-node detection rates, model drift, and system health.
- **Containerized Deployment** — Full Docker Compose stack with configurable node count.
- **Multiple Datasets** — Supports NSL-KDD, CICIDS2017, and custom pcap-derived features.

## Quick Start

```bash
# Clone and start the full stack
git clone https://github.com/shivareddy42/distributed-ids.git
cd distributed-ids

# Start with 3 edge nodes + broker + dashboard
docker compose up --scale edge-node=3

# Dashboard at http://localhost:8501
# MQTT broker at localhost:1883
```

## Manual Setup

```bash
pip install -r requirements.txt

# Start MQTT broker (or use Docker)
mosquitto -c configs/mosquitto.conf

# Start the aggregator
python -m src.aggregator --config configs/aggregator.yaml

# Start an edge node
python -m src.edge_node --node-id node-1 --config configs/node.yaml

# Launch dashboard
streamlit run src/dashboard.py
```

## Project Structure

```
distributed-ids/
├── src/
│   ├── edge_node.py       # Edge node: local inference + model training
│   ├── aggregator.py      # Central aggregator: federated averaging
│   ├── detector.py        # Anomaly detection models (IsolationForest, Autoencoder)
│   ├── mqtt_client.py     # MQTT pub/sub wrapper
│   ├── feature_engine.py  # Network traffic feature extraction
│   └── dashboard.py       # Streamlit real-time monitoring
├── tests/                 # pytest suite
├── configs/               # MQTT, node, and aggregator configs
├── data/                  # Sample datasets
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Configuration

```yaml
# configs/node.yaml
node:
  id: node-1
  model: isolation_forest    # or autoencoder
  detection_threshold: 0.85
  training_interval: 300     # retrain every 5 min
  mqtt:
    broker: localhost
    port: 1883
    topic_predictions: ids/predictions
    topic_models: ids/models
```

## Datasets

| Dataset | Records | Features | Source |
|:--|:--|:--|:--|
| NSL-KDD | 125,973 | 41 | [UNB](https://www.unb.ca/cic/datasets/nsl.html) |
| CICIDS2017 | 2,830,743 | 78 | [UNB](https://www.unb.ca/cic/datasets/ids-2017.html) |

## Tests

```bash
pytest tests/ -v
```

## License

MIT
