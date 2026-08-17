"""
Database setup for the Customer Segmentation project.

Uses SQLite by default (a single local file, zero setup) — good enough
for a portfolio project. To upgrade to real PostgreSQL later, you only
need to change DATABASE_URL below (e.g. to Railway/Render's connection
string) — none of the query code changes.
"""

import os
from sqlalchemy import create_engine, Column, Integer, String, Float, Date
from sqlalchemy.orm import declarative_base, sessionmaker

# SQLite file lives in <project_root>/data/segmentation.db, ALWAYS resolved
# relative to this file's own location (not the current working directory).
# This guarantees train.py, dashboard.py, load_data.py etc. all point at the
# exact same database file no matter which folder you run them from.
# For Postgres later: postgresql://user:password@host:port/dbname
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "segmentation.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DB_PATH}")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(Integer, index=True, nullable=False)
    order_date = Column(Date, nullable=False)
    order_amount = Column(Float, nullable=False)


class CustomerSegment(Base):
    __tablename__ = "customer_segments"

    customer_id = Column(Integer, primary_key=True)
    recency_days = Column(Float, nullable=False)
    frequency = Column(Float, nullable=False)
    monetary = Column(Float, nullable=False)
    segment = Column(Integer, nullable=False)
    segment_label = Column(String, nullable=False)


def init_db():
    """Create tables if they don't exist yet."""
    Base.metadata.create_all(engine)


def get_session():
    return SessionLocal()