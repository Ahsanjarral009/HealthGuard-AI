# Changelog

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
- Further phone testing was stopped at the user's request. Phone-UI history reopening/restart persistence were not independently confirmed, and the last small UI fixes were built but not reinstalled during that session.
- Docker/VPS deployment remains a later milestone. The publishing commit skips the existing push-triggered deployment workflow.
