# Web Console UI Guide

`EazyFaceProcessor` includes a self-contained, password-protected Web Console served directly by FastAPI at `/` and `/ui`. It requires no external CDN assets or frontend build step and works in air-gapped / intranet environments.

---

## Authentication

- **Default Password:** `P@ssw0rd@1`
- **Override Password:** Set `PROCESSOR_UI_PASSWORD` (or `UI_PASSWORD`) in your environment.
- **Disable UI:** Set `PROCESSOR_UI_ENABLED=false` to return `404` on all UI routes while keeping the REST API active.

### Multi-Worker Session Design
When you sign in at `/` via `POST /ui/api/login`, the server issues an `HttpOnly`, `SameSite=Lax` cookie named `eazyface_session` valid for **24 hours**.

The cookie value is a **stateless HMAC-SHA256 signed token** derived from `PROCESSOR_UI_PASSWORD`. Because no in-memory session table is needed, login sessions work seamlessly across multi-worker Uvicorn deployments (e.g. `uvicorn --workers 6`).

> **API Playground Access:** When `PROCESSOR_API_KEY` / `PROCESSOR_API_KEYS` is enabled, a valid `eazyface_session` cookie automatically authenticates requests to `/api/v1/*` from the built-in playgrounds (logged under `clientKeyId: "ui-admin"`).

---

## Dashboard Tabs

### 1. Overview & Live Statistics
- **Header Status Pills:** Service readiness (`Ready` / `Unavailable`), compute device (`CPU` or `CUDA GPU 0`), loaded model pack, auto-refresh toggle (5s), and manual refresh.
- **KPI Cards:**
  - Total HTTP Requests & Uptime
  - Total Faces Detected & Model Fingerprint
  - Average & Max Request Latency (ms)
  - Active In-Flight Requests vs. Concurrency Limit
  - Error Rate (%) & Rate-Limited Requests
- **Endpoint Statistics Table:** Per-endpoint call counts, `2xx`/`4xx`/`5xx` breakdown, faces detected, average latency bar, and max latency.
- **Runtime & Loaded Model Panel:** Recognition model name, embedding dimensions, detector size, enabled modules, liveness status, Python/OS version, and worker PID.
- **Recent Requests Table:** Ring buffer of the latest 50 requests (timestamp, HTTP method, endpoint, status badge, duration, client key ID, and `X-Request-ID`).

### 2. Full Configuration
Displays the complete `ProcessorConfig` grouped into four cards:
1. **Server & Runtime** (`host`, `port`, `logJson`, `uiEnabled`)
2. **Model & Vision Pipeline** (`ctxId`, `device`, `modelPack`, `detSize`, `enabledModules`, `ortThreads`, `livenessModelPath`, `livenessThreshold`)
3. **Limits & Backpressure** (`maxUploadBytes`, `maxPixels`, `maxFaces`, `maxBatchSize`, `maxConcurrency`, `requestTimeoutSeconds`, `rateLimitRpm`)
4. **Security & Authentication** (`apiKeyAuthEnabled`, masked `apiKeys`, UI password status)

API key secrets are always masked (e.g. `su••••ey`) and the UI password is never returned by any endpoint. A **Copy JSON** button lets you copy the full config + live statistics snapshot.

### 3. Extract Faces Playground
Upload or drag-and-drop an image (`JPEG`, `PNG`, `WEBP`, `HEIC`), toggle `Quality (FQA)`, `Landmarks`, `Attributes`, `Liveness`, and `Min Confidence`, and inspect the annotated image and aligned face crop cards.

### 4. Compare Faces (1:1) Playground
Upload a Source and Target image with a configurable cosine similarity threshold (`-1.0` to `1.0`) to inspect the match verdict, similarity score, and pairwise match JSON.

### 5. Redact / Blur Playground
Upload an image, choose `Gaussian Blur`, `Pixelate`, or `Solid Mask`, tune `Strength` and `Padding`, preview the anonymized output, and download the result.

---

## UI Backend Endpoints

These endpoints power the Web Console (hidden from `/docs` OpenAPI schema):

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/` , `/ui` | Public | Serves the single-page HTML console. |
| `GET` | `/ui/api/session` | Public | Returns `{"authenticated": true \| false}`. |
| `POST` | `/ui/api/login` | Password JSON | Body: `{"password": "..."}`. Sets `eazyface_session` cookie on success (`200`) or returns `401`. |
| `POST` | `/ui/api/logout` | Public | Clears the `eazyface_session` cookie. |
| `GET` | `/ui/api/overview` | UI Session (`401` if unauth) | Returns `status`, `livenessEnabled`, `modelInfo`, masked `config`, live `statistics`, and `system` metadata. |
