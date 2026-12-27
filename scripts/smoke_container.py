"""Exercise the built image using an isolated Compose project and disposable volume.

Uses only Python's standard library and Docker Compose. Never targets the demo/VPS
project or its SQLite volume. Set HEALTHGUARD_IMAGE to test a different built tag.
"""
import json
from contextlib import closing
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]


def main():
    project = "healthguard-smoke-" + uuid.uuid4().hex[:10]
    assert project.startswith("healthguard-smoke-")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, BACKEND_BIND_ADDRESS="127.0.0.1", BACKEND_PORT=str(port),
               HEALTHGUARD_IMAGE=os.environ.get("HEALTHGUARD_IMAGE", "healthguard-backend:local"))
    command = ["docker", "compose", "--project-name", project,
               "--file", "compose.yaml", "--file", "compose.local.yaml"]
    base_url = f"http://127.0.0.1:{port}"

    def compose(*args, capture=False):
        return subprocess.run(command + list(args), cwd=ROOT, env=env, check=True,
                              text=True, stdout=subprocess.PIPE if capture else None)

    def request(method, path, body=None, token=None, status=200):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as response:
                actual, content = response.status, response.read()
        except urllib.error.HTTPError as error:
            actual, content = error.code, error.read()
        assert actual == status, f"{method} {path}: expected {status}, got {actual}"
        return json.loads(content)

    def wait_healthy():
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            try:
                if request("GET", "/health")["model_loaded"]:
                    return
            except (OSError, ValueError, AssertionError):
                pass
            time.sleep(2)
        raise RuntimeError("Container did not load its model within 180 seconds")

    try:
        compose("up", "--detach", "--no-build", "backend")
        wait_healthy()
        user = compose("exec", "-T", "backend", "id", "-u", capture=True).stdout.strip()
        assert user == "10001", f"Unexpected runtime UID: {user}"
        print("PASS: non-root image starts, loads the real models, and serves /health", flush=True)

        password = secrets.token_urlsafe(24)
        email = project + "@example.test"
        request("POST", "/register-user", {"email": email, "username": "Container Test", "password": password})
        login = request("POST", "/login-user", {"email": email, "password": password})
        token = login["token"]
        request("GET", "/assessments", status=401)
        features = request("GET", "/example-patient")["as_dict"]
        response = request("POST", "/predict", {"features": features, "userid": login["userid"]}, token)
        assert len(response["predictions"]["probabilities"]) == 5
        assessment_id = response["assessment_id"]

        def assert_saved():
            history = request("GET", "/assessments", token=token)
            assert history[0]["assessment_id"] == assessment_id
            assert history[0]["predictions"] == response["predictions"]

        assert_saved()
        print("PASS: authenticated model prediction is saved and returned from history", flush=True)
        compose("up", "--detach", "--no-build", "--force-recreate", "backend")
        wait_healthy()
        assert_saved()
        print("PASS: saved assessment and existing session survive container replacement", flush=True)
        compose("down")  # Deliberately keep the named volume.
        compose("up", "--detach", "--no-build", "backend")
        wait_healthy()
        assert_saved()
        relogin = request("POST", "/login-user", {"email": email, "password": password})
        assert relogin["userid"] == login["userid"]
        print("PASS: users, sessions and history survive Compose down/up", flush=True)

        compose("exec", "-T", "backend", "python", "backup_sqlite.py", "/var/lib/healthguard/backups/smoke-backup.sqlite3")
        with tempfile.TemporaryDirectory() as temporary:
            backup = Path(temporary) / "backup.sqlite3"
            compose("cp", "backend:/var/lib/healthguard/backups/smoke-backup.sqlite3", str(backup))
            with closing(sqlite3.connect(backup)) as db:
                assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
                assert db.execute("SELECT COUNT(*) FROM health_assessments").fetchone()[0] == 1
                assert db.execute("SELECT COUNT(*) FROM health_features").fetchone()[0] == 1
        print("PASS: online SQLite backup is consistent and contains the saved assessment", flush=True)
        print("All container smoke checks passed.", flush=True)
    except Exception:
        subprocess.run(command + ["logs", "--tail", "50", "backend"], cwd=ROOT, env=env)
        raise
    finally:
        # Only this unique test project owns the volume removed here.
        compose("down", "--volumes", "--remove-orphans")


if __name__ == "__main__":
    main()
