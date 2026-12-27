"""Password hashing and expiring, revocable sessions."""
import hashlib
import hmac
import secrets
import time

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from db import connection

bearer = HTTPBearer(auto_error=False)


def hash_password(password):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000)
    return f"pbkdf2_sha256$600000${salt}${digest.hex()}"


def verify_password(password, encoded):
    _, iterations, salt, expected = encoded.split("$")
    actual = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iterations)).hex()
    return hmac.compare_digest(actual, expected)


def create_session(user_id):
    token = secrets.token_urlsafe(32)
    with connection() as conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (int(time.time()),))
        conn.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                     (hashlib.sha256(token.encode()).hexdigest(), user_id, int(time.time()) + 7 * 86400))
    return token


def get_optional_user_id(credentials: HTTPAuthorizationCredentials = Depends(bearer)):
    if credentials is None:
        return None
    with connection() as conn:
        row = conn.execute("SELECT user_id FROM sessions WHERE token_hash = ? AND expires_at > ?",
                           (hashlib.sha256(credentials.credentials.encode()).hexdigest(), int(time.time()))).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
    return row["user_id"]


def get_current_user_id(user_id=Depends(get_optional_user_id)):
    if user_id is None:
        raise HTTPException(status_code=401, detail="Please log in first.")
    return user_id
