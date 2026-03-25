import time
import math
import streamlit as st
import plotly.graph_objs as go
import numpy as np

from core.qdrant_engine import QdrantEdgeEngine
from intelligence.anomaly_engine import AnomalyDetector

st.title("Real-Time Sensor Anomaly Detection (Qdrant Edge)")

# Sensor object
class SensorReading:
    def __init__(self, temp, hum, vib):
        self.temperature = temp
        self.humidity = hum
        self.vibration = vib

        # required by anomaly_engine
        self.ground_truth_anomaly = False
        self.anomaly_label = None


engine = QdrantEdgeEngine(fresh=True)
detector = AnomalyDetector(engine)

chart = st.empty()
scores = []
anomaly_x = []
anomaly_y = []

t = 0

for i in range(120):

    t += 0.1

    # Normal signals
    temperature = 25 + 3 * math.sin(t)
    humidity = 60 + 8 * math.sin(t / 2)
    vibration = 0.02 + 0.02 * math.sin(t)

    # --- Inject anomalies ---
    if 30 < i < 35:  # spike
        temperature += 50
        vibration += 4

    if 60 < i < 80:  # drift
        temperature += (i - 60) * 0.8
        humidity -= (i - 60) * 0.5

    if 90 < i < 95:  # drop
        humidity -= 50
        vibration += 3

    # Create reading object
    reading_obj = SensorReading(temperature, humidity, vibration)

    # Ground truth (optional)
    if 30 < i < 35:
        reading_obj.ground_truth_anomaly = True
        reading_obj.anomaly_label = "SPIKE"
    elif 60 < i < 80:
        reading_obj.ground_truth_anomaly = True
        reading_obj.anomaly_label = "DRIFT"
    elif 90 < i < 95:
        reading_obj.ground_truth_anomaly = True
        reading_obj.anomaly_label = "DROP"

    vector = np.array([temperature, humidity, vibration])

    #  Correct call
    result = detector.process(vector, reading_obj)

    scores.append(result.similarity)

    if result.is_anomaly:
        anomaly_x.append(i)
        anomaly_y.append(result.similarity)

        st.error(
            f" {reading_obj.anomaly_label or 'UNKNOWN'} | "
            f"Similarity={result.similarity:.3f} | {result.reason}"
        )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=scores,
        mode='lines',
        name='Similarity Score'
    ))

    fig.add_trace(go.Scatter(
        x=anomaly_x,
        y=anomaly_y,
        mode='markers',
        marker=dict(color='red', size=10),
        name='Anomaly'
    ))

    chart.plotly_chart(fig, width="stretch")

    time.sleep(0.3)
