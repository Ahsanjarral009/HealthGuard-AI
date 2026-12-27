"""Create a server account interactively without putting passwords in shell history."""
import argparse
from getpass import getpass
import sqlite3
from auth import hash_password
from db import connection, init_db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email")
    parser.add_argument("--username", required=True)
    args = parser.parse_args()
    email, username = args.email.strip().lower(), args.username.strip()
    if "@" not in email or not 3 <= len(email) <= 254 or not 1 <= len(username) <= 80:
        parser.error("Provide a valid email and a username of 1-80 characters")
    password = getpass("Password (8-128 characters): ")
    if not 8 <= len(password) <= 128:
        parser.error("Password must contain 8-128 characters")
    if password != getpass("Confirm password: "):
        parser.error("Passwords do not match")
    init_db()
    try:
        with connection() as conn:
            conn.execute("INSERT INTO users (email, username, password_hash) VALUES (?, ?, ?)",
                         (email, username, hash_password(password)))
    except sqlite3.IntegrityError:
        parser.error("Email is already registered; no existing account was changed")
    print(f"Account created: {email}")


if __name__ == "__main__":
    main()
