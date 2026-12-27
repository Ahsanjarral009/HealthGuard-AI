"""Integration tests using the bundled models and an isolated SQLite database."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from db import connection, init_db
from fastapi_app import app


class SQLiteApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.previous_path = os.environ.get("HEALTHGUARD_DB_PATH")
        os.environ["HEALTHGUARD_DB_PATH"] = str(Path(cls.temp.name) / "test.sqlite3")
        cls.client = TestClient(app)
        cls.client.__enter__()
        cls.users = []
        for n in range(2):
            account = {"email": f"user{n}@example.test", "username": f"User {n}", "password": "TestPass123!"}
            response = cls.client.post("/register-user", json=account)
            assert response.status_code == 200, response.text
            login = cls.client.post("/login-user", json=account).json()
            cls.users.append((login["userid"], {"Authorization": "Bearer " + login["token"]}))
        cls.features = cls.client.get("/example-patient").json()["as_dict"]

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        if cls.previous_path is None:
            os.environ.pop("HEALTHGUARD_DB_PATH", None)
        else:
            os.environ["HEALTHGUARD_DB_PATH"] = cls.previous_path
        cls.temp.cleanup()

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["model_loaded"])

    def test_passwords_and_invalid_login(self):
        with connection() as conn:
            stored = conn.execute("SELECT password_hash FROM users LIMIT 1").fetchone()[0]
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertNotIn("TestPass123!", stored)
        self.assertEqual(self.client.post("/login-user", json={"email": "user0@example.test", "password": "wrong"}).status_code, 401)

    def test_duplicate_account(self):
        response = self.client.post("/register-user", json={"email": "USER0@example.test", "username": "Other", "password": "TestPass123!"})
        self.assertEqual(response.status_code, 409)

    def test_prediction_persistence_and_isolation(self):
        user_id, headers = self.users[0]
        response = self.client.post("/predict", headers=headers, json={"features": self.features, "userid": user_id})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(len(data["predictions"]["probabilities"]), 5)
        self.assertIn("triage", data["predictions"])
        self.assertTrue(any(p > 0 for p in data["predictions"]["probabilities"].values()))
        init_db()  # Initialization must preserve existing records.
        history = self.client.get("/assessments", headers=headers).json()
        self.assertEqual(history[0]["assessment_id"], data["assessment_id"])
        self.assertEqual(history[0]["predictions"], data["predictions"])
        self.assertEqual(self.client.get("/assessments", headers=self.users[1][1]).json(), [])
        with connection() as conn:
            saved = conn.execute("SELECT features_json FROM health_features WHERE assessment_id = ?", (data["assessment_id"],)).fetchone()[0]
        self.assertEqual(json.loads(saved), self.features)

    def test_emergency_and_list_inputs(self):
        names = self.client.get("/features").json()["features"]
        features = dict(self.features, SpO2=82.0)
        response = self.client.post("/predict?save=false", json={"features": [features[name] for name in names]})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["predictions"]["emergency_detected"])
        self.assertEqual(response.json()["predictions"]["risk_level"], "Critical")
        self.assertIsNone(response.json()["assessment_id"])

    def test_authorization(self):
        self.assertEqual(self.client.get("/assessments").status_code, 401)
        self.assertEqual(self.client.post("/predict", json={"features": self.features}).status_code, 401)
        self.assertEqual(self.client.get("/assessments", headers={"Authorization": "Bearer invalid"}).status_code, 401)
        response = self.client.post("/predict", headers=self.users[0][1], json={"features": self.features, "userid": self.users[1][0]})
        self.assertEqual(response.status_code, 403)

    def test_invalid_features(self):
        bad = dict(self.features)
        bad["Unknown"] = bad.pop("Age")
        self.assertEqual(self.client.post("/predict?save=false", json={"features": bad}).status_code, 422)
        self.assertEqual(self.client.post("/predict?save=false", json={"features": [1, 2]}).status_code, 422)

    def test_failed_save_rolls_back(self):
        from db_save_prediction import save_full_assessment
        from datetime import datetime
        with connection() as conn:
            before = conn.execute("SELECT COUNT(*) FROM health_assessments").fetchone()[0]
        with self.assertRaises(ValueError):
            save_full_assessment(self.users[0][0], {"bad": float("nan")},
                                 {"risk_level": "Low", "risk_score": 0.1}, "rollback", 0.1, datetime.now())
        with connection() as conn:
            after = conn.execute("SELECT COUNT(*) FROM health_assessments").fetchone()[0]
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
