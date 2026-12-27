"""SQLite storage. Set HEALTHGUARD_DB_PATH to relocate the database."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def get_connection():
    path = Path(os.environ.get("HEALTHGUARD_DB_PATH", Path(__file__).parent / "data" / "healthguard.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def connection():
    conn = get_connection()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with connection() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                username TEXT NOT NULL,
                password_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS health_assessments (
                assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(user_id),
                health_status TEXT NOT NULL,
                risk_score REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS health_features (
                assessment_id INTEGER PRIMARY KEY REFERENCES health_assessments(assessment_id) ON DELETE CASCADE,
                features_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                assessment_id INTEGER NOT NULL UNIQUE REFERENCES health_assessments(assessment_id) ON DELETE CASCADE,
                prediction_json TEXT NOT NULL,
                processing_time REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS assessment_user_date
                ON health_assessments(user_id, assessment_id DESC);
        """)


def fetch_data(query):
    with connection() as conn:
        return conn.execute(query).fetchall()
