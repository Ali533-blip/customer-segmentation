<div align="center">

# Customer Segmentation with RFM & K-Means

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

**An end-to-end machine learning project that segments e-commerce customers into actionable behavioral groups using RFM features and K-Means clustering — with a FastAPI inference service and an interactive Streamlit analytics dashboard.**

</div>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Methodology](#methodology)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [1. Setup](#1-setup)
  - [2. Load Data](#2-load-data)
  - [3. Build RFM Features](#3-build-rfm-features)
  - [4. Train the Model](#4-train-the-model)
  - [5. Launch the Dashboard](#5-launch-the-dashboard)
  - [6. Run the API](#6-run-the-api)
- [API Reference](#api-reference)
- [Results](#results)
- [Roadmap](#roadmap)
- [Author](#author)
- [License](#license)

---

## Overview

This project answers a classic business question: **"Who are our customers, and how should we treat them differently?"**

Every customer is reduced to three powerful RFM metrics:

| Metric | Meaning | Example Question |
|--------|---------|------------------|
| **Recency** | Days since the customer's last purchase | *"How recently did they shop?"* |
| **Frequency** | Number of orders placed | *"How often do they buy?"* |
| **Monetary** | Total money spent | *"How much do they spend?"* |

These features are standardized and fed into a **K-Means** clustering model (optimal *K* chosen via the **silhouette score**), which discovers natural customer groups. Segment assignments are stored in a SQLite database, exposed through a **FastAPI** endpoint, and visualized in a polished **Streamlit** dashboard.

---

## Features

- **RFM Feature Engineering** — raw transactions → one row per customer
- **Optimal K Selection** — automatic cluster-count search using silhouette analysis
- **Unsupervised Segmentation** — K-Means with standardized features
- **Model Persistence** — trained model & scaler saved with `joblib`
- **REST API** — predict a customer's segment in real time
- **Interactive Dashboard** — KPI cards, segment analytics, RFM distributions and scatter clusters built with Plotly
- **Relational Storage** — SQLAlchemy + SQLite (swap in PostgreSQL by changing one URL)

---

## Methodology

```
Raw Transactions ──► RFM Aggregation ──► StandardScaler ──► K-Means (optimal K)
       │                    │                                   │
       ▼                    ▼                                   ▼
  SQLite DB           customers_rfm.csv               Segment Labels
                                                          │
                                    ┌─────────────────────┼─────────────────────┐
                                    ▼                     ▼                     ▼
                              FastAPI /predict-segment   Streamlit Dashboard   Database Table
```

1. **Preprocessing** — transactions are grouped per customer to compute `recency_days`, `frequency`, and `monetary` relative to the latest transaction date.
2. **Clustering** — features are standardized and clustered with K-Means for every *K* in a range; the best *K* maximizes the silhouette score.
3. **Labeling** — clusters are interpreted from the segment summary (e.g. recency/frequency/monetary means) and named accordingly.
4. **Serving** — the trained artifacts serve both the real-time API and the analytics dashboard.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.11 |
| Data | Pandas, NumPy |
| ML | scikit-learn (KMeans, StandardScaler, silhouette_score) |
| Persistence | SQLAlchemy + SQLite |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit + Plotly |
| Serialization | joblib |

---

## Project Structure

```
customer-segmentation/
├── api/
│   └── app.py                  # FastAPI inference service
├── dashboard/
│   └── dashboard.py            # Streamlit analytics dashboard
├── data/
│   ├── transactions.csv        # Raw e-commerce transactions
│   ├── customers_rfm.csv       # RFM features per customer
│   ├── customers_segmented.csv # Customers with segment labels
│   └── segmentation.db         # SQLite database (generated)
├── notebooks/
│   └── 01_eda_rfm_kmeans.ipynb # EDA: RFM analysis, elbow/silhouette, clusters
├── src/
│   ├── preprocess.py           # RFM feature building
│   ├── train.py                # K-Means training + optimal K search
│   ├── model.pkl               # Trained K-Means model
│   └── scaler.pkl              # Fitted StandardScaler
├── db.py                       # Database schema & session setup
├── load_data.py                # CSV → database importer
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Setup

```bash
git clone https://github.com/Ali533-blip/customer-segmentation.git
cd customer-segmentation

python -m venv .venv
# Windows: .venv\Scripts\activate      |  macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Load Data

Import the raw transactions into the database:

```bash
python load_data.py
```

### 3. Build RFM Features

Aggregate transactions into one row per customer:

```bash
python src/preprocess.py
```

### 4. Train the Model

Find the optimal number of clusters, train K-Means, save the artifacts, and write segment assignments back to the database:

```bash
python src/train.py
```

> **Tip:** Re-run `train.py` periodically (e.g. monthly) since customer behavior shifts over time.

### 5. Launch the Dashboard

```bash
streamlit run dashboard/dashboard.py
```

Open http://localhost:8501 for the interactive analytics dashboard.

### 6. Run the API

```bash
uvicorn api.app:app --reload
```

Interactive docs are available at http://localhost:8000/docs.

---

## API Reference

### `GET /`

Health check:

```bash
curl http://localhost:8000/
# {"status": "ok"}
```

### `POST /predict-segment`

Predict a customer's segment from their RFM values:

```bash
curl -X POST http://localhost:8000/predict-segment \
  -H "Content-Type: application/json" \
  -d '{"recency_days": 12, "frequency": 18, "monetary": 4200.50}'
```

**Response:**

```json
{
  "segment": 0,
  "label": "High-Value Active"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `recency_days` | number | Days since the customer's last order |
| `frequency` | number | Total number of orders |
| `monetary` | number | Total amount spent |
| `segment` | integer | Cluster ID |
| `label` | string | Human-readable segment name |

---

## Results

With the bundled sample data, K-Means discovers **2 segments**:

| Segment | Recency (days) | Frequency | Monetary | Interpretation |
|---------|----------------|-----------|----------|----------------|
| 0 | ~19 | ~21 | ~$5,151 | **High-Value Active** — frequent, recent, big spenders |
| 1 | ~143 | ~5.5 | ~$415 | **Low Engagement / At Risk** — churning, low spend |

**Business actions:**
- 🎯 **High-Value Active** — reward with loyalty programs & early access to new products
- ⚠️ **Low Engagement / At Risk** — re-engage with win-back offers and personalized discounts

---

## Roadmap

- [ ] PostgreSQL support (switch via `DATABASE_URL`)
- [ ] Automated re-training pipeline (e.g. GitHub Actions cron)
- [ ] More sophisticated approaches (K-Means++/Gaussian Mixtures, RFM + CLV)
- [ ] Containerize the API and dashboard with Docker
- [ ] Deploy API & dashboard to the cloud

---

## Author

**Ali Zain**

- GitHub: [@Ali533-blip](https://github.com/Ali533-blip)

---

## License

This project is licensed under the [MIT License](LICENSE).