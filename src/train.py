"""
Trains the K-Means model using data pulled from the database,
then saves the trained model AND writes each customer's segment
back into the customer_segments table.
"""

import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from preprocess import build_rfm_from_db, save_segments_to_db

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

SEGMENT_LABELS = {
    0: "High-Value Active",
    1: "Low Engagement / At Risk",
}


def train_segmentation(k_range=range(2, 10)):
    rfm_df = build_rfm_from_db()
    features = rfm_df[["recency_days", "frequency", "monetary"]]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    best_k, best_score = None, -1
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        if score > best_score:
            best_k, best_score = k, score

    print(f"Best K = {best_k} (silhouette score = {best_score:.3f})")

    final_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    rfm_df["segment"] = final_model.fit_predict(scaled)

    joblib.dump(scaler, os.path.join(SCRIPT_DIR, "scaler.pkl"))
    joblib.dump(final_model, os.path.join(SCRIPT_DIR, "model.pkl"))

    save_segments_to_db(rfm_df, SEGMENT_LABELS)

    print(rfm_df.groupby("segment")[["recency_days", "frequency", "monetary"]].mean())
    return rfm_df, final_model, scaler


if __name__ == "__main__":
    train_segmentation()