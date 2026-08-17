"""
FastAPI service that takes a customer's RFM values and returns their segment.
Run with: uvicorn api.app:app --reload
"""

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Customer Segmentation API")

scaler = joblib.load("src/scaler.pkl")
model = joblib.load("src/model.pkl")

# Cluster labels based on your train.py output (K=2):
# segment 0 -> recency ~19 days, frequency ~21, monetary ~$5,151 (active, high spend)
# segment 1 -> recency ~143 days, frequency ~5.5, monetary ~$415 (inactive, low spend)
SEGMENT_LABELS = {
    0: "High-Value Active",
    1: "Low Engagement / At Risk",
}


class CustomerFeatures(BaseModel):
    recency_days: float
    frequency: float
    monetary: float


@app.post("/predict-segment")
def predict_segment(customer: CustomerFeatures):
    features = np.array([[customer.recency_days, customer.frequency, customer.monetary]])
    scaled = scaler.transform(features)
    segment = int(model.predict(scaled)[0])

    return {
        "segment": segment,
        "label": SEGMENT_LABELS.get(segment, "Unknown"),
    }


@app.get("/")
def health_check():
    return {"status": "ok"}