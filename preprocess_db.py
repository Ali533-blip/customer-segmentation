"""
Turns raw transaction data (from the database) into one row per customer
(RFM features): recency_days, frequency, monetary.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from datetime import timedelta
from db import get_session, Transaction, CustomerSegment


def build_rfm_from_db() -> pd.DataFrame:
    session = get_session()
    rows = session.query(Transaction).all()
    session.close()

    df = pd.DataFrame([
        {"customer_id": r.customer_id, "order_date": r.order_date, "order_amount": r.order_amount}
        for r in rows
    ])
    df["order_date"] = pd.to_datetime(df["order_date"])

    reference_date = df["order_date"].max() + timedelta(days=1)

    rfm = df.groupby("customer_id").agg(
        recency_days=("order_date", lambda x: (reference_date - x.max()).days),
        frequency=("order_date", "count"),
        monetary=("order_amount", "sum"),
    ).reset_index()

    return rfm


def save_segments_to_db(labeled_df: pd.DataFrame, segment_labels: dict):
    """Save the final segment assignments back to the database."""
    session = get_session()
    session.query(CustomerSegment).delete()

    records = [
        CustomerSegment(
            customer_id=int(row.customer_id),
            recency_days=float(row.recency_days),
            frequency=float(row.frequency),
            monetary=float(row.monetary),
            segment=int(row.segment),
            segment_label=segment_labels.get(int(row.segment), "Unknown"),
        )
        for row in labeled_df.itertuples()
    ]
    session.bulk_save_objects(records)
    session.commit()
    session.close()
    print(f"Saved {len(records)} customer segments to the database.")


if __name__ == "__main__":
    rfm = build_rfm_from_db()
    print(f"Built RFM table for {len(rfm)} customers from the database")
    print(rfm.head())