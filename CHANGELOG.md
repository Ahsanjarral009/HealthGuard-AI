# Changelog

## Live isolated VPS deployment and Android 1.1

- Deployed the verified backend image on Ubuntu with its own SQLite volume, 0.5-CPU/1-GiB backend limits, and no published host ports.
- Added `compose.tunnel.yaml` for a dedicated Cloudflare Tunnel connector with a file-mounted, Git-ignored credential; Martlee's connector and routing remain separate.
- Published `healthguard.martlee.pk` through its own proxied CNAME and tunnel ingress.
- Verified public HTTPS, private-account login, real-model prediction, and saved history. The account, existing session, and report survived backend-container recreation; an initial online backup passed integrity checks.
- Checked all eight Martlee container identities, start times, restart counts, health states, and tunnel configuration against the pre-deployment baseline; no differences were found. Its public storefront and API health endpoints returned 200.
- Updated Android to version 1.1 / code 2 and made the HealthGuard HTTPS endpoint the default, retaining the Gradle override for local use.
- Credentials remain outside the repository. No known-password account is seeded into the container image.

## Persistent Docker backend and VPS preparation

- Replaced the SQL-driver-based image with a Python 3.12 multi-stage CPU-inference image, running as UID/GID 10001 with a model-aware health check.
- Added a runtime-only build-context allowlist and CPU-only XGBoost 3.1.3 dependencies sharing common runtime pins.
- Added Compose configuration with a persistent SQLite directory, read-only root filesystem, restart/logging/resource settings, optional loopback port, and optional Caddy HTTPS with persistent certificate volumes.
- Added interactive server-account creation and a consistent online SQLite backup helper; no laptop database or default account enters the image.
- Added an isolated container smoke check for prediction, account/session/history persistence through replacement and down/up, and backup integrity.
- Replaced the automatic EC2 deployment workflow with container build/smoke checks. The Android/S3 workflow is unchanged.
- Added `.env.example` and a VPS deployment guide covering DNS, HTTPS, existing proxies, Android API URLs, backup handling, and updates.
- Local Linux/amd64 image build, non-root model inference, persistence through replacement and down/up, online-backup integrity/export, both Compose configurations, and Caddy configuration validation passed.
- The shared-Martlee-VPS plan uses its own project, volume, resource limits, prebuilt image, and a separately checked loopback port. VPS rollout and a VPS-specific APK require live server/DNS configuration; no public server was changed by this preparation.

## SQLite and Android Wi-Fi demo update

### Backend

- Replaced the hardcoded SQL Server connection and pyodbc dependency with SQLite.
- Added automatic schema creation, foreign-key enforcement, WAL mode, and the `HEALTHGUARD_DB_PATH` setting.
- Added users, hashed bearer sessions, assessments, input JSON, and complete prediction JSON storage.
- Made all writes belonging to a saved assessment atomic, including rollback on failure.
- Added salted PBKDF2-HMAC-SHA256 passwords, seven-day random bearer sessions, JSON-based registration, and authenticated account-scoped history.
- Normalized standard/emergency single-prediction responses for the Android results screen.
- Added exact dictionary feature-name checks, finite-number checks, and explicit inference errors instead of fabricated zero-risk results.
- Added explicit local account seeding, separate test dependencies, and eight integration tests using real model artifacts and isolated temporary SQLite storage.

### Android

- Added a shared Retrofit/OkHttp client with configurable `BuildConfig.API_BASE_URL` and bearer-token headers.
- Scoped local cleartext HTTP permission to debug builds; release networking requires HTTPS.
- Aligned feature engineering with the available dataset preparation formulas.
- Replaced mock history with server records and added stored-report opening.
- Removed the fake-results fallback and invalid prediction-based connectivity probe.
- Fixed consent-button initialization, overall Critical risk handling, login-session checks, and stray manifest text.
- Added native text sharing and a home/history action for saved reports.
- Wired the onboarding start button and corrected unsupported demo privacy claims and Critical-label colors.

### Documentation and setup

- Added Windows backend/start and APK-build scripts.
- Documented architecture, stack, request flow, schema, API, setup, wireless debugging, model artifacts, training evidence, and metrics.
- Distinguished the deployed artifact settings from the older training experiment; no model retraining was performed.
- Documented legacy deployment triggers and the outstanding VPS/container work.
- Excluded virtual environments, local databases and sidecars, secrets files, and generated build artifacts from Git.

### Verification already completed

- Eight backend integration tests passed.
- Debug APK build succeeded; latest small UI fixes also compiled successfully.
- Phone installation, Wi-Fi login, synthetic assessment inference, and SQLite persistence were observed.
- Phone-UI history reopening/restart persistence were not independently confirmed, and the final small UI fixes compiled but were not reinstalled during that verification session.
- Docker/VPS deployment remains a later milestone. The publishing commit skips the existing push-triggered deployment workflow.
