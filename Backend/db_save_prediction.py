"""Persist an assessment, its inputs and prediction in one transaction."""
import json
from db import connection


def save_full_assessment(user_id, features, result, prediction_id, processing_time, timestamp):
    created_at = timestamp.isoformat()
    with connection() as conn:
        cursor = conn.execute(
            "INSERT INTO health_assessments (user_id, health_status, risk_score, created_at) VALUES (?, ?, ?, ?)",
            (user_id, result["risk_level"], result["risk_score"], created_at))
        assessment_id = cursor.lastrowid
        conn.execute("INSERT INTO health_features VALUES (?, ?)",
                     (assessment_id, json.dumps(features, allow_nan=False)))
        conn.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
                     (prediction_id, assessment_id, json.dumps(result, allow_nan=False), processing_time, created_at))
    return assessment_id
