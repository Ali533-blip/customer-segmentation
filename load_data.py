"""
Loads transactions.csv into the database (one-time or repeatable import).
Run with: python load_data.py
"""

import pandas as pd
from datetime import datetime
from db import init_db, get_session, Transaction

def load_transactions(csv_path="data/transactions.csv"):
    init_db()
    session = get_session()

    # Clear existing data for a clean reload (fine for a portfolio project;
    # in real production you'd upsert/append instead)
    session.query(Transaction).delete()

    df = pd.read_csv(csv_path)
    df["order_date"] = pd.to_datetime(df["order_date"]).dt.date

    records = [
        Transaction(
            customer_id=int(row.customer_id),
            order_date=row.order_date,
            order_amount=float(row.order_amount),
        )
        for row in df.itertuples()
    ]

    session.bulk_save_objects(records)
    session.commit()
    session.close()

    print(f"Loaded {len(records)} transactions into the database.")


if __name__ == "__main__":
    load_transactions()