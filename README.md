# HealthGuard AI

**A native Android health-risk assessment prototype powered by a Python machine-learning API and SQLite.**

HealthGuard AI guides a user through a profile, manually entered vital signs, and symptoms; sends 27 model features to a FastAPI backend; and displays five risk estimates, rule-based triage information, and saved assessment history. It is designed for project demonstrations and interviews.

> This is an educational prototype built with synthetic data and rule-generated labels. Its scores and recommendations are not clinically validated and must not be used for diagnosis or treatment. Use synthetic inputs for demonstrations.

## Contents

- [Architecture](#architecture)
- [How the app works](#how-the-app-works)
- [Technology stack](#technology-stack)
- [Machine-learning models](#machine-learning-models)
- [Dataset and training](#dataset-and-training)
- [Recorded evaluation](#recorded-evaluation)
- [Database and authentication](#database-and-authentication)
- [Run the backend](#run-the-backend)
- [Build and install Android](#build-and-install-android)
- [API reference](#api-reference)
- [Repository layout](#repository-layout)
- [Changes in this update](#changes-in-this-update)
- [Validation and current limitations](#validation-and-current-limitations)
- [Docker and VPS deployment](#docker-and-vps-deployment)

## Architecture

```mermaid
flowchart LR
    User[User entering synthetic demo data] --> Android[Native Android application]
    Android --> VM[Assessment ViewModel and feature engineering]
    VM --> Client[Retrofit / OkHttp / Gson]
    Client -->|JSON over HTTP in local debug mode; HTTPS for release| API[FastAPI / Uvicorn]
    API --> Auth[Bearer-session authentication]
    Auth --> DB[(SQLite)]
    API --> Predictor[PulseOxRiskPredictor]
    Predictor --> Scale[Saved StandardScaler]
    Scale --> RF[Multi-output Random Forest]
    Scale --> XGB[Five XGBoost classifiers]
    Scale --> MLP[Multi-label MLP]
    RF --> Ensemble[Weighted probability ensemble]
    XGB --> Ensemble
    MLP --> Ensemble
    Ensemble --> Rules[Risk levels and triage rules]
    API -->|Save inputs and full prediction atomically| DB
    Rules --> API
    API -->|Prediction or saved history| Client
    Client --> Results[Results and history screens]
```

The Android application runs on the phone. The models and database run on the backend machine; they are not embedded in the APK. For the current local demo, the phone reaches the laptop's Wi-Fi IPv4 address on port `8000`.

The backend loads the saved models once during startup. SQLite tables are created automatically. A shared Android `ApiClient` supplies the same server address and bearer token to login, prediction, and history requests.

## How the app works

1. **Onboarding and login:** a user signs in through `/login-user`. Android stores the returned user details and session token in app preferences.
2. **Basic profile:** the assessment collects age and a UI gender selection. Gender is not one of the deployed model's 27 features.
3. **Vital signs:** the user manually enters SpO2, heart rate, temperature, perfusion index, and pulse variability. Sensor integration is not implemented.
4. **Symptoms:** nine binary symptoms are collected: cough, shortness of breath, chest pain, fatigue, dizziness, nausea, confusion, sore throat, and runny nose.
5. **Feature engineering:** `AssesmentViewModel` builds 15 base features plus 12 derived features using the formulas in the dataset preparation code.
6. **Review and consent:** the user reviews the values and confirms submission.
7. **Inference:** the API validates the feature count, dictionary names, and finite values; orders inputs using saved model metadata; scales the inputs; and combines three model families' probabilities.
8. **Triage:** the application adds risk levels and a heuristic overall score. Server-side emergency rules can override the normal triage and adjust probabilities. The displayed assessment therefore includes both ML outputs and explicit rules.
9. **Persistence:** for authenticated saved requests, the assessment, input-feature JSON, and complete prediction JSON are committed in one SQLite transaction.
10. **History:** Android requests `/assessments` for the signed-in account. A saved assessment card can reopen its stored report. Sharing opens Android's share sheet.

Optional notes and the UI gender field are not sent as model inputs by the current assessment payload.

## Technology stack

| Layer | Technology | Role |
|---|---|---|
| Android application | Java, XML layouts, AndroidX Activities and Fragments | Native screens and navigation |
| UI state | ViewModel and LiveData | Shared assessment state across steps |
| UI components | Material Components, ConstraintLayout, RecyclerView, ViewPager2 | Forms, sliders, cards, onboarding, and history |
| Networking | Retrofit 2.9.0, OkHttp, Gson 2.10.1 | JSON API requests and bearer headers |
| Other declared Android libraries | Navigation 2.7.7, Glide 4.16.0, MPAndroidChart 3.1.0 | Navigation, image, and chart dependencies; declaration does not mean every library is used by the demo flow |
| Android build | Gradle 8.13, Android Gradle Plugin 8.13.1, Kotlin DSL | APK build configuration |
| Android compatibility | Minimum SDK 28; compile/target SDK 34 | Android 9 or newer; Java source compatibility is 11 |
| Build JDK | Java 17 | Tested command-line Android build environment |
| Backend | Python 3.12 for the verified local setup | API and inference runtime |
| API server | FastAPI 0.128.0, Uvicorn 0.40.0, Pydantic | Routing, validation, OpenAPI docs, and ASGI serving |
| ML and data | scikit-learn 1.8.0, XGBoost 3.1.3, NumPy 2.4.1, pandas 3.0.0, SciPy 1.17.0 | Models, scaling, feature/data processing |
| Model serialization | joblib 1.5.3 | Load the bundled `.pkl` artifacts |
| Persistence | Python `sqlite3`, foreign keys, WAL mode | Users, sessions, assessments, features, and predictions |
| Authentication | Python standard library: PBKDF2-HMAC-SHA256, `secrets`, SHA-256 | Salted password hashes and hashed session-token storage |
| Verification | Python `unittest`, FastAPI TestClient, HTTPX | Backend integration tests |
| Deployment | Docker Compose, Caddy, GitHub Actions | Persistent SQLite container setup, optional HTTPS proxy, container checks, and existing Android/S3 pipeline |

Shared runtime pins are in [`Backend/requirements-core.txt`](Backend/requirements-core.txt). Normal Python installs use [`Backend/requirements.txt`](Backend/requirements.txt); the CPU-only container uses [`Backend/requirements-docker.txt`](Backend/requirements-docker.txt). Test dependencies are in [`Backend/requirements-dev.txt`](Backend/requirements-dev.txt). Dataset preparation also imports `imbalanced-learn`; it is not needed to serve the saved models.

## Machine-learning models

This is **multi-label classification**: one assessment can have more than one risk. It does not select a single mutually exclusive disease.

The deployed target order is:

1. `Asthma_Exacerbation_Risk`
2. `COPD_Risk`
3. `Pneumonia_Risk`
4. `COVID_Like_Risk`
5. `Anemia_Risk`

### Model families and saved configuration

The following settings were read from the actual bundled artifacts, rather than inferred from filenames or copied from older experiments.

| Component | Saved configuration |
|---|---|
| Random Forest | `MultiOutputClassifier(RandomForestClassifier(...))`; 200 trees per target, maximum depth 15, minimum split size 5, minimum leaf size 2, `max_features="sqrt"`, balanced class weights, seed 42 |
| XGBoost | One `XGBClassifier` per target; 300 estimators, depth 6, learning rate 0.05, subsample 0.8, column subsample 0.8, L1 regularization 0.1, L2 regularization 1.0, binary logistic objective, class-imbalance weighting, seed 42 |
| MLP neural network | Hidden layers `(128, 64, 32)`, ReLU activation, Adam optimizer, alpha 0.001, batch size 256, initial learning rate 0.001, adaptive learning-rate setting, maximum 300 iterations, early stopping with a 10% internal validation fraction, seed 42 |
| Preprocessing | A persisted `StandardScaler` applied before prediction |

For each risk `r`, the normal ensemble combines class probabilities:

```text
P(r) = 0.3340050953 * P_RandomForest(r)
     + 0.3304118027 * P_XGBoost(r)
     + 0.3355831020 * P_MLP(r)
```

These weights are stored in `pulseox_final_model.pkl`. That file contains ensemble metadata and recorded evaluation results; the fitted estimators are loaded from separate files:

| Artifact | Contents |
|---|---|
| `pulseox_final_model.pkl` | Feature order, target order, ensemble weights, saved test metrics |
| `pulseox_scaler.pkl` | Fitted scaler |
| `pulseox_rf_model.pkl` | Multi-output Random Forest |
| `pulseox_xgb_models.pkl` | Dictionary of the five XGBoost classifiers |
| `pulseox_mlp_model.pkl` | Multi-label MLP classifier |

`Backend/deployment.py` implements inference. No retraining occurs when the API starts or when a user submits an assessment.

### Features and post-processing

The 15 base features are age, five vital-sign measurements, and nine symptom indicators. The 12 derived features are:

```text
Age_Group, HR_Zone, SpO2_Zone,
Oxygenation_Score, Perfusion_Score, Temperature_Score,
Respiratory_Symptom_Cluster, Systemic_Symptom_Cluster, Cardiac_Symptom_Cluster,
Age_SpO2_Interaction, HR_Temp_Interaction, PI_Age_Interaction
```

Examples of the implemented formulas include:

```text
Oxygenation_Score = clip((100 - SpO2) + (HeartRate - 72) / 20, 0, 10)
Temperature_Score = abs(Temperature - 37) * 3
Age_SpO2_Interaction = Age * (100 - SpO2) / 100
HR_Temp_Interaction = HeartRate * (Temperature - 36.5)
PI_Age_Interaction = PerfusionIndex * Age / 100
```

Normal per-risk display levels use probability boundaries of `0.2`, `0.4`, and `0.6` for Low, Medium, High, and Critical. A separate heuristic weighted score produces GREEN, YELLOW, ORANGE, or RED triage. `fastapi_app.py` adds emergency overrides; these are explicit application rules, not learned model parameters. Neither the heuristic score nor the displayed confidence-like values establish calibrated clinical certainty.

## Dataset and training

### Data preparation in the repository

The available preparation code follows this process:

1. [`dataset_creation.py`](Backend/dataset_creation.py) generates 8,000 synthetic records with demographic values, sampled vital signs, binary symptoms, and ten rule-generated risk labels. These labels are derived from input patterns, not diagnoses collected from patients.
2. [`data_set_creation2.py`](Backend/data_set_creation2.py) engineers risk scores, age/vital zones, symptom clusters, and interaction features. It also creates enriched positive examples, uses per-risk SMOTE where classes are underrepresented, adds variability, creates severity columns, and writes an enhanced dataset.
3. [`data_filter.py`](Backend/data_filter.py) removes five earlier risk-target columns to produce a filtered dataset for subsequent experiments. It currently uses a machine-specific input path.
4. A training pipeline cleans data, selects its input and target columns, splits records into training/validation/test sets, scales features, fits the model families, selects ensemble weights, evaluates predictions, and serializes its artifacts.

The checked-in CSV snapshots contain:

| File | Rows | Columns |
|---|---:|---:|
| `Synthetic_PulseOximeter_RiskData.csv` | 8,000 | 26 |
| `Enhanced_PulseOximeter_RiskData.csv` | 25,305 | 48 |
| `Filtered_PulseOximeter_RiskData.csv` | 25,305 | 43 |

These are file snapshots. The saved deployment report records **24,900 evaluated-pipeline records**, with **17,430 training**, **3,735 validation**, and **3,735 test** samples: a **70% / 15% / 15%** split. The repository does not record the complete row-level provenance connecting those snapshots to that exact training run.

### Training procedure and reproducibility boundary

[`model.py`](Backend/model.py) shows an ensemble-training experiment with the following method:

- Drop records missing critical measurements, fill other numeric missing values with medians, remove duplicates, and filter out-of-range measurements.
- Use two `train_test_split` calls with seed 42 to make a 70/15/15 split, stratifying on the first target.
- Fit `StandardScaler` on the training split, then transform validation and test inputs.
- Fit a multi-output Random Forest, individual XGBoost models, and a multi-output MLP. Handle imbalance with balanced Random Forest class weights and per-target XGBoost positive-class weights.
- Compare validation probabilities with binary labels and calculate mean per-target accuracy for each model family.
- Compute ensemble weights using `softmax(10 * validation_accuracy)` and blend the three families' probabilities.
- Evaluate per-target accuracy, ROC-AUC, precision, recall, and F1 on the held-out test split, then serialize models and metadata with joblib.

**The exact training entrypoint that generated the deployed `pulseox_*` artifacts is not fully checked in.** `model.py` targets an earlier set of risks and writes different filenames (`risk_scaler.pkl`, `rf_model.pkl`, `final_risk_model.pkl`, etc.); its Random Forest and MLP settings also differ from the deployed objects. `predict.py` and `enhanced_model.py` load the deployed files for inference/analysis; they are not the missing training script. The Random Forest training snippet printed by `data_set_creation2.py` is an example, not the deployed three-model training pipeline.

Therefore, the model settings and metrics above are confirmed from the saved artifacts/report, while the training method describes the available source experiment. Running `model.py` unchanged does **not** reproduce or replace the deployed ensemble. No models were retrained during the SQLite and Android demo update.

To make retraining reproducible, first restore or create a dedicated trainer with the deployed five targets, 27-feature order, artifact settings, dataset-selection rules, and output filenames. Replace the hardcoded dataset paths and pin training dependencies. Fit preprocessing and resampling within training data only. The current enhancement script applies SMOTE before a later split, and the experiment imputes before splitting; these are evaluation concerns to address before claiming generalization. Regenerating synthetic data or changing preprocessing can change reported results.

## Recorded evaluation

Source: [`pulseox_performance_report.json`](Backend/pulseox_performance_report.json) and the `test_performance` metadata in `pulseox_final_model.pkl`.

| Risk | Accuracy | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Asthma exacerbation | 93.44% | 0.9085 | 0.8110 | 0.6411 | 0.7161 |
| COPD | 94.11% | 0.9237 | 0.8031 | 0.6828 | 0.7381 |
| Pneumonia | 97.51% | 0.9696 | 0.9222 | 0.8363 | 0.8771 |
| COVID-like | 88.43% | 0.9221 | 0.6374 | 0.6689 | 0.6527 |
| Anemia | 99.20% | 0.9879 | 0.9673 | 0.9517 | 0.9595 |

**Recorded mean per-target accuracy: 94.54%. Recorded mean per-target F1: 0.7887.** Mean per-target accuracy is not the percentage of assessments where all five labels are simultaneously correct. These are historical synthetic-data results, not a new evaluation performed for this documentation update or evidence of clinical performance. Interpret accuracy alongside class imbalance, F1, and the data-preparation limitations above.

## Database and authentication

SQLite replaces the earlier machine-specific SQL Server / pyodbc connection. No separate database server is needed.

```mermaid
erDiagram
    USERS ||--o{ SESSIONS : owns
    USERS ||--o{ HEALTH_ASSESSMENTS : has
    HEALTH_ASSESSMENTS ||--|| HEALTH_FEATURES : stores
    HEALTH_ASSESSMENTS ||--|| PREDICTIONS : produces
```

| Table | Stored information |
|---|---|
| `users` | Unique case-insensitive email, username, salted password hash |
| `sessions` | SHA-256 hash of a random session token, user ID, expiry |
| `health_assessments` | User ID, health status, risk score, creation time |
| `health_features` | Assessment ID and all model inputs as JSON |
| `predictions` | Prediction ID, assessment ID, complete result JSON, processing time, creation time |

Passwords use PBKDF2-HMAC-SHA256 with a random salt and 600,000 iterations. Login returns a random bearer token valid for seven days; only its SHA-256 hash is stored in SQLite. History is scoped to the authenticated user, and saved predictions reject a mismatched submitted user ID.

The default database path is `Backend/data/healthguard.sqlite3`. Set `HEALTHGUARD_DB_PATH` to choose another path. Initialization is automatic and preserves existing records. This update creates a new SQLite database; it does not import the previous SQL Server data. Local database files, virtual environments, and build outputs are excluded from Git.

## Run the backend

### Windows quick start

Prerequisites: Python 3.12 and Git. From the repository root:

```powershell
git clone https://github.com/Ahsanjarral009/HealthGuard-AI.git
cd HealthGuard-AI
python -m venv Backend/.venv
./Backend/.venv/Scripts/python.exe -m pip install -r Backend/requirements.txt
./Backend/.venv/Scripts/python.exe Backend/seed_demo.py
./start-backend.ps1
```

The explicit seed command creates this **local demonstration account**:

```text
Email:    demo@healthguard.local
Password: DemoPass123!
```

Seeding is idempotent and does not change an existing account's password. API startup never creates a default account. Do not seed this known account on a publicly exposed server; use a separate account instead.

Open:

- Health: `http://localhost:8000/health`
- Interactive API docs: `http://localhost:8000/docs`
- Alternative API docs: `http://localhost:8000/redoc`

### Linux/macOS equivalent

```bash
python3.12 -m venv Backend/.venv
Backend/.venv/bin/python -m pip install -r Backend/requirements.txt
Backend/.venv/bin/python Backend/seed_demo.py
cd Backend
.venv/bin/python -m uvicorn fastapi_app:app --host 0.0.0.0 --port 8000
```

The Windows local setup was verified. The Linux/macOS commands show the equivalent environment layout; they have not been validated as a VPS deployment.

## Build and install Android

Prerequisites: Android SDK, SDK Platform 34, Java 17, and a phone running Android 9 or newer. Set `ANDROID_HOME` and `JAVA_HOME` as needed. Java 11 in `compileOptions` describes source compatibility, not the JDK used to run Gradle.

Connect the laptop and phone to the same Wi-Fi. Use `ipconfig` to find the laptop's Wi-Fi IPv4 address; avoid the WSL/virtual-adapter address. `10.0.2.2` is for emulator access to the host and is not the laptop address to use on a physical phone.

```powershell
./build-phone.ps1 -ApiUrl http://YOUR_LAPTOP_WIFI_IP:8000/
```

Or build directly:

```powershell
cd "Frontend Android"
./gradlew.bat assembleDebug "-PAPI_BASE_URL=http://YOUR_LAPTOP_WIFI_IP:8000/"
```

The APK is generated at:

```text
Frontend Android/app/build/outputs/apk/debug/app-debug.apk
```

The Gradle property feeds `BuildConfig.API_BASE_URL` used by the shared API client. Its default is `https://healthguard.martlee.pk/`; override it explicitly when using a local server. Debug builds allow local HTTP. Release builds require HTTPS and a deployment URL such as `https://api.yourdomain.com/`. An installable release also needs release signing configured.

For wireless debugging, enable Developer options and Wireless debugging on a compatible phone, then:

```powershell
adb pair PHONE_IP:PAIRING_PORT
adb connect PHONE_IP:CONNECTION_PORT
adb devices -l
adb -s PHONE_IP:CONNECTION_PORT install -r "Frontend Android/app/build/outputs/apk/debug/app-debug.apk"
adb -s PHONE_IP:CONNECTION_PORT shell am start -n com.example.smart_disease_prediction_sys/.SplashActivity
```

Run the install command from the repository root. Pairing and connection ports differ and can change; enter the pairing code interactively. Check the backend `/health` URL in the phone's browser if connectivity fails. Windows Firewall and Wi-Fi client isolation can block local traffic. ADB can also deploy over USB while the app still uses Wi-Fi for its backend requests.

On Xiaomi/HyperOS, enable **Install via USB** if installation fails with `INSTALL_FAILED_USER_RESTRICTED`, and allow the on-device prompt. Automated taps may additionally require **USB debugging (Security settings)**; manual app use does not require automated-input permission.

## API reference

| Method | Endpoint | Purpose | Authentication |
|---|---|---|---|
| `GET` | `/health` | Loaded-model health and feature/risk information | No |
| `GET` | `/features` | Expected feature names and risk descriptions | No |
| `POST` | `/register-user` | Register JSON containing email, username, password | No |
| `POST` | `/login-user` | Validate JSON credentials and issue bearer token | No |
| `POST` | `/predict` | Predict and save an assessment by default | Required when saving |
| `POST` | `/predict?save=false` | Inference without persisting an assessment | No token required; supplied tokens are validated |
| `GET` | `/assessments` | Most recent 50 assessments for the signed-in user | Required |
| `POST` | `/predict-batch` | Batch inference without persistence | No |
| `GET` | `/example-patient` | Illustrative payload and feature order | No |
| `POST` | `/validate-features` | Feature-shape/name validation helper | No |

Send saved-request tokens as `Authorization: Bearer <token>`. A single prediction payload includes `features` (a dictionary with the exact 27 names or a list in `/features` order) and optionally `userid`. If supplied for a saved request, that user ID must match the authenticated account. The Android app requests detailed results. The current single-prediction endpoint returns the enriched result shape for standard and emergency assessments.

The `/example-patient` endpoint is a payload-format example; Android computes derived inputs using the feature-engineering formulas rather than copying its example constants. The feature-validation helper does not establish medical plausibility or calibration.

## Repository layout

```text
HealthGuard-AI/
|-- Backend/
|   |-- fastapi_app.py             # API, startup, validation, emergency overrides
|   |-- deployment.py              # Saved-model inference and triage
|   |-- auth.py                    # Password hashing and bearer sessions
|   |-- db.py                      # SQLite initialization and connections
|   |-- db_save_prediction.py      # Atomic assessment persistence
|   |-- seed_demo.py               # Explicit local demo account creation
|   |-- test_api.py                # Isolated SQLite/model integration tests
|   |-- requirements*.txt          # Runtime and test dependencies
|   |-- pulseox_*.pkl              # Deployed model artifacts
|   |-- pulseox_performance_report.json
|   |-- dataset_creation.py        # Synthetic data generator
|   |-- data_set_creation2.py      # Feature engineering and enrichment
|   |-- data_filter.py             # Earlier target filtering
|   |-- model.py                   # Earlier ensemble-training experiment
|   |-- predict.py                 # Artifact-based prediction analysis
|   `-- enhanced_model.py         # Additional inference analysis
|-- Frontend Android/
|   |-- app/src/main/java/.../     # Activities, Fragments, ViewModel, API models
|   |-- app/src/main/res/          # XML screens, themes, assets, release networking
|   |-- app/src/debug/res/         # Debug-only local HTTP configuration
|   `-- gradle/                    # Wrapper and dependency version catalog
|-- .github/workflows/             # Existing deployment workflows
|-- Dockerfile                     # Existing backend image definition
|-- start-backend.ps1
|-- build-phone.ps1
|-- CHANGELOG.md
`-- README.md
```

## Changes in this update

- Replaced SQL Server/pyodbc with self-initializing SQLite, foreign keys, WAL mode, and configurable database location.
- Consolidated assessment/input/prediction saving into a single transaction.
- Replaced plaintext credential comparison with salted password hashing and expiring bearer sessions; added account-scoped history and JSON registration.
- Added an explicit seed command for a local demo account and eight backend integration tests.
- Centralized Android networking and made the API address configurable through Gradle.
- Allowed local HTTP in debug builds while keeping release networking HTTPS-only.
- Corrected derived Android features to match the dataset-engineering formulas.
- Connected real history to the backend and enabled stored-report reopening; removed mock-result fallback and the invalid prediction-based connection probe.
- Corrected overall Critical risk handling, consent-button state, login-session checks, and malformed manifest text.
- Added native text sharing, a working onboarding start button, accurate demo copy, and Critical risk-label colors.
- Added local run/build scripts and excluded runtime data, dependencies, and build artifacts from source control.

See [CHANGELOG.md](CHANGELOG.md) for implementation and verification details. These changes reuse the existing trained artifacts; they do not introduce a new trained model.

## Validation and current limitations

Previously completed verification for this update:

- Eight backend integration tests passed with the bundled models and a temporary SQLite database: health, password storage/login rejection, duplicate registration, saved predictions/account isolation, emergency/list inputs, authorization, invalid features, and rollback.
- Docker Linux/amd64 image built successfully and runs as UID/GID 10001. Real-model prediction, authenticated history, persistence after replacement and Compose down/up, and online-backup export/integrity checks passed in an isolated disposable project.
- Local and VPS Compose configuration validation passed; Caddy accepted the HTTPS proxy configuration. Public DNS, live certificate issuance, and VPS rollout are not yet performed.
- Android `assembleDebug` succeeded.
- The app was installed on an Android phone; Wi-Fi login, a real model prediction from synthetic input, and database persistence were observed. The saved assessment contained all 27 inputs and the full five-risk response.
- History reopening and restart persistence were not independently confirmed through the phone UI. The latest onboarding/copy/color fixes compiled successfully; the observed phone installation preceded those final UI changes.

To run the backend checks yourself:

```powershell
./Backend/.venv/Scripts/python.exe -m pip install -r Backend/requirements-dev.txt
Push-Location Backend
./.venv/Scripts/python.exe -m unittest -v test_api
Pop-Location
```

Remaining limits include manual vital entry, synthetic-data training, incomplete deployed-training provenance, machine-specific paths in older experiment scripts, and no clinical validation or production-service guarantee. Sharing is text sharing through Android, not a PDF export. The application is not an offline on-device ML app.

## Docker and VPS deployment

The backend now has a Python 3.12 CPU-inference image, a persistent SQLite volume,
non-root execution, a model-aware health check, dedicated Cloudflare Tunnel support, and optional standalone Caddy HTTPS.

The shared Ubuntu VPS deployment uses a dedicated HealthGuard Cloudflare Tunnel with **no published host ports**, a separate Compose project, and its own SQLite volume. The existing Martlee containers and tunnel are independent.

For local container access:

```bash
docker compose -f compose.yaml -f compose.local.yaml up -d --build --wait
```

Open `http://localhost:28000/health` for the local override. The live Android build
uses **https://healthguard.martlee.pk/**. On the deployed shared VPS, use
`compose.yaml` with `compose.tunnel.yaml`; its connector routes only HealthGuard's
hostname to `backend:8000` and needs no host proxy or firewall change.

The loopback override remains available for an existing-proxy deployment. The
optional `compose.vps.yaml` with Caddy is for a standalone server with free ports
80/443. A fresh server database needs a private server account; the documented
local demo password is not used for the live account.

See **[Docker/VPS deployment guide](docs/DEPLOYMENT.md)** for server/DNS requirements,
account creation, persistent-volume behavior, online backups, updates, and the
Android connection steps. Named volumes survive container replacement and normal
Compose down/up; deleting volumes deletes the stored database.

The backend workflow builds and checks the container instead of automatically
replacing the legacy EC2 container. VPS rollout is manual. The existing
`android-ci.yml` workflow for the `android-deployment` branch remains unchanged.

The local phone/laptop setup remains available through `-PAPI_BASE_URL`. Android
version 1.1 (version code 2) targets the VPS URL. Live deployment verification
covered HTTPS, login, real-model prediction, saved history, container-recreation
persistence, and a consistent SQLite backup. Martlee container identities, start
times, restart counts, health, and tunnel configuration matched their baseline.
