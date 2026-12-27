"""Explicitly create the local interview account; never runs on API startup."""
import sqlite3
from auth import hash_password
from db import connection, init_db


def main():
    init_db()
    try:
        with connection() as conn:
            conn.execute("INSERT INTO users (email, username, password_hash) VALUES (?, ?, ?)",
                         ("demo@healthguard.local", "Demo User", hash_password("DemoPass123!")))
        print("Demo account created: demo@healthguard.local / DemoPass123!")
    except sqlite3.IntegrityError:
        print("Demo account already exists; its password was not changed.")


if __name__ == "__main__":
    main()
