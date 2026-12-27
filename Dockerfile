# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS dependencies

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY Backend/requirements-core.txt Backend/requirements-docker.txt ./
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --only-binary=:all: -r requirements-docker.txt \
    && /opt/venv/bin/pip check

FROM python:3.12-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HEALTHGUARD_DB_PATH=/var/lib/healthguard/healthguard.sqlite3 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

# OpenMP is needed by the CPU XGBoost wheel; no database driver/compiler is needed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 healthguard \
    && useradd --uid 10001 --gid 10001 --create-home healthguard \
    && mkdir -p /var/lib/healthguard \
    && chown 10001:10001 /var/lib/healthguard

COPY --from=dependencies /opt/venv /opt/venv
WORKDIR /app
COPY Backend/fastapi_app.py Backend/deployment.py Backend/auth.py Backend/db.py Backend/db_save_prediction.py Backend/backup_sqlite.py Backend/create_user.py ./
COPY Backend/pulseox_final_model.pkl Backend/pulseox_scaler.pkl Backend/pulseox_rf_model.pkl Backend/pulseox_xgb_models.pkl Backend/pulseox_mlp_model.pkl ./

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)); assert r['model_loaded'] and r['status']=='healthy'"]

CMD ["uvicorn", "fastapi_app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
