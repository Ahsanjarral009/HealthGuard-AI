# Docker and VPS deployment

This setup packages the existing FastAPI/ML backend in a Linux container and stores SQLite in a **named Docker volume**. Android continues to run on the phone and connects to the backend's HTTPS URL.

```mermaid
flowchart LR
    Phone[Android APK] -->|HTTPS 443| Caddy[Caddy reverse proxy]
    Caddy -->|Internal Docker network| API[Non-root FastAPI container]
    API --> Models[Bundled CPU ML models]
    API --> DB[(Persistent SQLite volume)]
```

## Files and responsibilities

| File | Purpose |
|---|---|
| `Dockerfile` | Python 3.12 multi-stage image, CPU-only XGBoost, non-root UID/GID 10001, model health check, single Uvicorn worker |
| `.dockerignore` | Allowlist containing only runtime source, dependency manifests, and the five model artifacts; excludes local databases, Android, virtual environments, and CSVs |
| `compose.yaml` | Backend, persistent database volume, read-only container filesystem, temporary `/tmp`, restart policy, bounded logs, CPU/memory limits |
| `compose.local.yaml` | Optional host port, bound to `127.0.0.1:28000` by default |
| `compose.vps.yaml` | Caddy on ports 80/443 with persistent certificate/configuration volumes; backend has no published host port |
| `deploy/Caddyfile` | HTTPS hostname and reverse proxy to `backend:8000` |
| `.env.example` | Hostname, certificate email, optional image tag, local port, and resource settings |
| `Backend/create_user.py` | Interactive account creation; passwords do not go into command arguments or shell history |
| `Backend/backup_sqlite.py` | SQLite online-backup API with an integrity check; never copies an active database file directly |
| `scripts/smoke_container.py` | Isolated real-container verification of prediction, persistence across recreation/down/up, and online backup |

Normal Python installs use `requirements.txt`. The image uses `requirements-docker.txt`, sharing pinned core dependencies but substituting the CPU-only XGBoost 3.1.3 distribution. The Python import remains `xgboost`; GPU support is not needed for this inference service. See [XGBoost installation documentation](https://xgboost.readthedocs.io/en/release_3.1.0/install.html).

## Active shared-VPS deployment: dedicated Cloudflare Tunnel

The live hostname is **https://healthguard.martlee.pk/**. This deployment uses
`compose.yaml` + `compose.tunnel.yaml` and a separate remotely managed Cloudflare
Tunnel named `healthguard-api`. Cloudflare ingress maps only that hostname to
`http://backend:8000`, followed by a catch-all 404 rule. A proxied CNAME points to
the HealthGuard tunnel. The connector initiates outbound connections; neither
HealthGuard container publishes a host port.

This was selected after inspecting the running server: Martlee already had its
own healthy tunnel. HealthGuard did not reuse that connector, join its network,
edit its DNS/routing, or change any host proxy/firewall configuration.

The deployment bundle lives in the SSH user's `~/healthguard` directory. Its
`.env` selects the prebuilt backend image and pinned connector image. The tunnel
token is stored only at `secrets/tunnel-token`, mounted as a Compose secret, and
excluded from Git. Keep the secrets directory mode 0700. This local file-backed
Compose secret uses a read-only token file readable by the non-root connector;
the protected parent directory controls access on the host.

Operational commands from that deployment directory:

```bash
docker compose -f compose.yaml -f compose.tunnel.yaml ps
docker compose -f compose.yaml -f compose.tunnel.yaml logs --tail=100 backend tunnel
docker compose -f compose.yaml -f compose.tunnel.yaml up -d --no-build --wait
```

Create additional accounts through `python create_user.py` in the backend
container or the HTTPS registration endpoint. The private live demo account uses
a generated password; the public local-demo password in the README does not log
in to this server. No passwords or tunnel tokens are part of this repository.

For backups, use the commands below with `compose.tunnel.yaml` in place of
`compose.vps.yaml`. The initial deployment backup is stored under
`/var/lib/healthguard/backups/initial-deployment.sqlite3` in HealthGuard's volume.
Copy backups off-server to protect against loss of the VPS/volume.

Android version 1.1 (code 2) uses the live hostname by default. A custom server
still can be selected using `-PAPI_BASE_URL`.

Verified on the live deployment: HTTPS, private-account login, real-model
prediction, history, pre-existing-session persistence through container
recreation, and backup integrity. Martlee's eight container identities/start
times/restart counts/health and its tunnel configuration were unchanged from the
recorded baseline. Both public Martlee health checks returned 200.

## Earlier shared-host routing alternative: preserve Martlee

Martlee is already running on the target VPS. The Martlee deployment notes reserve
host ports 18080/18443 for its Caddy service and identify other services on 80/443;
those notes are not a live port inventory. HealthGuard must use a separate Compose
project, its own SQLite volume, a checked-free loopback port (candidate: 28000),
and a new hostname routed by the existing host proxy. Do not start the bundled
HealthGuard Caddy on this shared VPS unless a later inventory proves those public
ports are free and that is the chosen routing plan.

The intended shared-server rollout is:

1. Read-only inventory of OS/architecture, available RAM/disk, listening ports,
   existing proxy, and Martlee container health. Record a baseline first.
2. Build and verify the image on the laptop or CI for the VPS architecture; move
   the prebuilt image to the VPS. Avoid a dependency/image build on the busy host.
3. Start only the new HealthGuard backend with `compose.yaml` + `compose.local.yaml`
   and `--no-build`. Resource limits apply to HealthGuard, not Martlee.
4. Check the new loopback `/health`. Add a separate hostname to the existing proxy
   using its validated graceful-reload procedure; preserve all Martlee routing.
5. Verify HealthGuard HTTPS and compare Martlee health with the baseline. If the new
   route fails, remove only the new HealthGuard route/service.

The commands below are a runbook, not authorization to replace Martlee, change its
Cloudflare origin rule, restart Docker, reboot the VPS, reset a firewall, or prune
containers/volumes. This earlier alternative is retained as guidance; the active deployment above uses a separate tunnel instead.

Example prebuilt-image transfer, after confirming `linux/amd64` on the VPS:

```bash
# Development machine / CI:
docker build --platform linux/amd64 -t healthguard-backend:vps-demo .
docker save -o healthguard-backend-vps-demo.tar healthguard-backend:vps-demo
scp healthguard-backend-vps-demo.tar USER@VPS:/PATH/TO/HEALTHGUARD/

# VPS (after copying this repository/bundle and configuring .env):
docker load -i healthguard-backend-vps-demo.tar
# Set HEALTHGUARD_IMAGE=healthguard-backend:vps-demo in .env.
docker compose -f compose.yaml -f compose.local.yaml up -d --no-build --wait backend
```

Use the actual architecture instead of `linux/amd64` if the inventory reports
ARM64. Verify that port 28000 is free before choosing it. Keep the binding at
127.0.0.1 so the service is available to the host proxy, not directly to the public.

## 1. Verify the image locally

Prerequisites: Docker Engine / Docker Desktop running Linux containers and the Compose plugin. No local Python environment is needed to run the backend container.

From the repository root:

```bash
docker compose -f compose.yaml -f compose.local.yaml up -d --build --wait
```

Open `http://localhost:28000/health` and `http://localhost:28000/docs`.

Create an account with a password you choose:

```bash
docker compose -f compose.yaml -f compose.local.yaml exec backend python create_user.py presenter@example.com --username Presenter
```

The container does not seed a default account or bundle the laptop's database. The existing laptop account/history will not appear unless you explicitly migrate a database backup. You can also register through the JSON `/register-user` endpoint.

To test the built image with an isolated temporary database:

```bash
python scripts/smoke_container.py
```

The script requires host Python 3.12+ and Docker Compose, uses a unique `healthguard-smoke-*` project and a free loopback port, and removes only its own disposable containers/volume. It does not touch the `healthguard` deployment or the native laptop database. To test another built image, set `HEALTHGUARD_IMAGE` in the host environment first.

The local Compose override binds to loopback. For an intentional HTTP debug demo on the same Wi-Fi, set `BACKEND_BIND_ADDRESS=0.0.0.0`, allow the chosen port only on the local network, and build Android with `http://LAPTOP_WIFI_IP:28000/`. The VPS configuration below uses HTTPS.

## 2. Prepare the VPS

Use a Linux VPS with Docker Engine, Docker Compose, and enough free storage for the image/build cache and database. Start with at least 2 GiB total RAM for a small demo; actual needs depend on traffic and other services. The backend defaults to a 1 GiB container memory limit and half a CPU, adjustable in `.env`. Use one backend container on local disk with SQLite; do not share this volume over a network filesystem or scale multiple replicas against it.

Install Docker using the official instructions for your OS: [Docker Engine installation](https://docs.docker.com/engine/install/). The image must match the VPS CPU architecture; native builds use the server architecture automatically. Local verification is on Linux/amd64 through Docker Desktop; other architectures require their own build verification.

For the bundled Caddy setup:

1. Choose an API hostname, for example `api.yourdomain.com`.
2. Point its DNS A record to the VPS IPv4 address. If you also publish an AAAA record, it must reach the same service over IPv6.
3. Allow incoming TCP 80 and 443 in the provider firewall and host firewall; UDP 443 is optional for HTTP/3. Keep SSH available. Do not expose backend port 8000 or the SQLite files.
4. Check that ports 80/443 are available. If an existing proxy owns them, use the alternative in section 4.

Caddy obtains and renews the public TLS certificate when the hostname resolves and the server is reachable. See [Caddy's HTTPS requirements](https://caddyserver.com/docs/quick-starts/https).

## 3. Standalone VPS alternative: bundled HTTPS

For a separate server with free ports 80/443 (not the default Martlee shared-host route):

```bash
git clone https://github.com/Ahsanjarral009/HealthGuard-AI.git
cd HealthGuard-AI
cp .env.example .env
```

Edit `.env` with your real values:

```dotenv
API_DOMAIN=api.yourdomain.com
TLS_EMAIL=you@yourdomain.com
BACKEND_CPUS=0.5
BACKEND_MEMORY_LIMIT=1g
HEALTHGUARD_IMAGE=healthguard-backend:local
```

Then validate, build, and start:

```bash
docker compose -f compose.yaml -f compose.vps.yaml config --quiet
docker compose -f compose.yaml -f compose.vps.yaml up -d --build --wait
docker compose -f compose.yaml -f compose.vps.yaml ps
curl --fail https://api.yourdomain.com/health
```

Create the account that will be used on Android:

```bash
docker compose -f compose.yaml -f compose.vps.yaml exec backend python create_user.py presenter@yourdomain.com --username Presenter
```

Passwords are prompted interactively and hashed before storage. Use this account in the phone app. Do not create the publicly documented laptop demo account on the VPS.

Logs and operating state:

```bash
docker compose -f compose.yaml -f compose.vps.yaml logs --tail=100 backend caddy
docker compose -f compose.yaml -f compose.vps.yaml ps
```

The Caddy service waits for the backend's model-aware health check before starting. A failed health check marks a container unhealthy; Docker's restart policy restarts exited containers, not every unhealthy container automatically. Monitor `ps` and logs if startup or model loading fails.

## 4. If your VPS already has Nginx, Caddy, or another proxy

Do not start the bundled Caddy on occupied ports. Instead:

```bash
docker compose -f compose.yaml -f compose.local.yaml up -d --build --wait
```

Keep `BACKEND_BIND_ADDRESS=127.0.0.1` and `BACKEND_PORT=28000`. Configure the existing **host** reverse proxy to terminate HTTPS for your API hostname and forward to `http://127.0.0.1:28000`.

If that proxy itself runs in Docker, its `localhost` refers to its own container. Connect it to an appropriate Docker network and proxy to `backend:8000` instead; do not assume the host-loopback configuration works inside another container. Forwarded headers are trusted for the internal bundled-Caddy configuration; configure trust for a different proxy only after restricting who can reach the backend.

## 5. Connect Android to the VPS

No additional Android feature implementation is required: login, prediction, and history already use the shared API client.

First verify the HTTPS URL from the phone's browser. Then build on the development laptop:

```powershell
./build-phone.ps1 -ApiUrl https://api.yourdomain.com/
```

Install or update the debug APK:

```powershell
adb -s PHONE_IP:CONNECTION_PORT install -r "Frontend Android/app/build/outputs/apk/debug/app-debug.apk"
```

Use a real hostname with a publicly trusted certificate. Release builds reject plain HTTP. To prepare an unsigned release artifact for your signing process:

```powershell
cd "Frontend Android"
./gradlew.bat assembleRelease "-PAPI_BASE_URL=https://api.yourdomain.com/"
```

Sign release APKs using your own release signing setup. A debug-signed app can be updated with another debug build signed by the same key; switching signing keys requires a different installation path and can affect local app data.

Log out and log in with the VPS account after changing servers. A token from the laptop database is not valid in a fresh VPS database. Once the API is on the VPS, the phone no longer needs to share Wi-Fi with the laptop, and the laptop backend can be stopped.

## 6. SQLite persistence

The backend always uses:

```text
HEALTHGUARD_DB_PATH=/var/lib/healthguard/healthguard.sqlite3
```

The entire `/var/lib/healthguard` directory is mounted from the Compose `sqlite-data` volume, including SQLite's `-wal` and `-shm` sidecars when present. The fixed Compose project name is `healthguard`, so its default database volume is `healthguard_sqlite-data`. A fresh volume inherits the image directory's UID/GID 10001 ownership, allowing the non-root process to write it.

These operations retain the database:

```bash
docker compose -f compose.yaml -f compose.vps.yaml restart backend
docker compose -f compose.yaml -f compose.vps.yaml up -d --force-recreate backend
docker compose -f compose.yaml -f compose.vps.yaml down
docker compose -f compose.yaml -f compose.vps.yaml up -d --wait
```

**Do not use `down --volumes`, `docker volume rm`, or volume-pruning commands on this deployment if you want to keep its data.** A volume survives container replacement; it is not an off-server backup. Keep the same project/volume configuration when updating. Changing the Compose project name selects a different database volume.

## 7. Back up a running database

`backup_sqlite.py` uses SQLite's backup API, so it includes committed data consistently even when WAL mode is active. Its output path must be new; existing backups are not overwritten. Run on the VPS:

```bash
mkdir -p backups
backup_name="healthguard-$(date -u +%Y%m%dT%H%M%SZ).sqlite3"
docker compose -f compose.yaml -f compose.vps.yaml exec -T backend python backup_sqlite.py "/var/lib/healthguard/backups/$backup_name"
docker compose -f compose.yaml -f compose.vps.yaml cp "backend:/var/lib/healthguard/backups/$backup_name" "./backups/$backup_name"
```

The backup is first written under the mounted data volume so Docker can export it reliably; copying files directly from the container tmpfs is not supported consistently. Copy the backup off-server and manage these extra backup files explicitly so they do not fill the database volume. The in-volume copy is not protection against loss of that volume. Protect backups because they contain account hashes, sessions, and assessment data. Host `backups/` is ignored by Git.

For a laptop-to-VPS migration, create a consistent backup with the local Python helper:

```powershell
./Backend/.venv/Scripts/python.exe Backend/backup_sqlite.py backups/laptop-migration.sqlite3
```

Restore during a maintenance window with the backend stopped and a rollback backup available. Use the SQLite backup API or an offline replacement into the deployment's mounted database directory, then preserve UID/GID 10001 ownership. Do not overwrite a running SQLite database or mix a replacement file with old WAL/SHM files. Do not mount the only live database backup as the application's writable working database.

## 8. Update and rollback

Take a backup before updating. Keep explicit image tags if you need a predictable rollback:

```bash
git pull --ff-only
HEALTHGUARD_IMAGE=healthguard-backend:YOUR_RELEASE_TAG docker compose -f compose.yaml -f compose.vps.yaml build backend
```

Set `HEALTHGUARD_IMAGE=healthguard-backend:YOUR_RELEASE_TAG` in `.env`, then:

```bash
docker compose -f compose.yaml -f compose.vps.yaml up -d --wait
curl --fail https://api.yourdomain.com/health
```

To roll back the code, select a previously built image tag in `.env` and run `up -d --no-build --wait`. An image rollback does not roll back database contents/schema. Future schema changes need their own compatibility/migration plan. Docker image build cache and deployment volumes have different lifecycles.

## CI and current scope

`.github/workflows/fastapi-cd.yml` now builds the image and runs the isolated persistence/backup smoke check on relevant pushes, pull requests, and manual runs. It does not push images to a registry, connect to EC2, or deploy to a VPS. The existing Android/S3 workflow is unchanged.

This prepares a single-host demonstration deployment. A later rollout to a different server still requires that server and DNS information; the live deployment is described above. Keep using synthetic data. Before offering this beyond a controlled demo, assess request limits, anonymous registration/inference endpoints, HTTPS-only access, monitoring, backups, and the project's documented ML limitations.

## Local verification completed

- Linux/amd64 image built successfully; runtime UID/GID is 10001.
- Real saved-model loading, authenticated prediction, and history read passed.
- User credentials, session tokens, and full saved predictions survived forced container replacement and Compose down/up with the named volume retained.
- The online backup exported from the mounted data volume passed SQLite integrity and saved-record checks.
- Local/VPS Compose configurations and the Caddy configuration validated.
- Those local tests used only unique disposable `healthguard-smoke-*` projects; the subsequent live rollout is recorded in the active-deployment section above.

The first backup export attempt from `/tmp` hit Docker's tmpfs-copy limitation.
The verified runbook exports from the data volume instead. Those local checks were followed by the live deployment verification recorded above.
