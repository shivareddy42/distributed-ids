"""Streamlit dashboard for real-time IDS monitoring."""

import json
import time
from collections import defaultdict, deque

import streamlit as st
import pandas as pd
import numpy as np


def main():
    st.set_page_config(page_title="Distributed IDS", layout="wide")
    st.title("Distributed IoT Intrusion Detection System")

    # Simulated metrics for demo
    if "history" not in st.session_state:
        st.session_state.history = defaultdict(lambda: deque(maxlen=100))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Nodes", "3")
    col2.metric("Total Processed", "12,847")
    col3.metric("Anomalies Detected", "234")
    col4.metric("Global Model Round", "7")

    st.subheader("Detection Rate by Node")
    chart_data = pd.DataFrame({
        "Node 1": np.random.uniform(0.01, 0.05, 50),
        "Node 2": np.random.uniform(0.02, 0.08, 50),
        "Node 3": np.random.uniform(0.01, 0.04, 50),
    })
    st.line_chart(chart_data)

    st.subheader("Recent Alerts")
    alerts = pd.DataFrame({
        "Timestamp": pd.date_range(end=pd.Timestamp.now(), periods=5, freq="min"),
        "Node": ["node-1", "node-3", "node-2", "node-1", "node-3"],
        "Score": [0.92, 0.88, 0.95, 0.87, 0.91],
        "Type": ["DoS", "Probe", "R2L", "DoS", "Probe"],
    })
    st.dataframe(alerts, use_container_width=True)


if __name__ == "__main__":
    main()
