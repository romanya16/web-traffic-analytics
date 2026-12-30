"""DATABASE LAYER - SQLite
Table create pannum, data load pannum."""
import os
import sqlite3
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic.db")


def get_conn():
    return sqlite3.connect(DB_PATH)


def init_db():
    """sessions table-a create pannum (already irundha reset aagum)."""
    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS sessions")
    conn.execute(
        """
        CREATE TABLE sessions (
            session_id       INTEGER PRIMARY KEY,
            date             TEXT NOT NULL,
            source           TEXT,      -- Google, Instagram, Direct, Email, Referral
            device           TEXT,      -- Mobile, Desktop, Tablet
            country          TEXT,
            pages_viewed     INTEGER,
            duration_sec     REAL,
            added_to_cart    INTEGER,   -- 0 / 1
            reached_checkout INTEGER,   -- 0 / 1
            converted        INTEGER,   -- 0 / 1 (purchase)
            is_bot           INTEGER,   -- 0 / 1
            revenue          REAL
        )
        """
    )
    conn.execute("CREATE INDEX idx_sessions_date ON sessions(date)")
    conn.execute("CREATE INDEX idx_sessions_source ON sessions(source)")
    conn.commit()
    conn.close()


def insert_sessions(df: pd.DataFrame):
    conn = get_conn()
    df.to_sql("sessions", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()


def load_sessions(include_bots: bool = False) -> pd.DataFrame:
    conn = get_conn()
    query = "SELECT * FROM sessions"
    if not include_bots:
        query += " WHERE is_bot = 0"
    df = pd.read_sql_query(query, conn, parse_dates=["date"])
    conn.close()
    return df
