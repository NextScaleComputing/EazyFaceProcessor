# FaceProcessor

Commercial-grade, stateless face processing microservice built on FastAPI and InsightFace.

- **Zero-retention / stateless** — images are decoded and processed in memory and never persisted to disk or a database.
- **Core Vision Capabilities:**
  - Face detection, 5-point landmarks, 112x112 aligned crops, and L2-normalized 512-dim ArcFace embeddings (`POST /api/v1/image/faces/extract`)
  - **Face Quality Assessment (FQA)** — blur/sharpness, exposure/brightness, head pose (yaw/pitch/roll), face size, and composite acceptability score
  - **1:1 & 1:N Face Verification** — image-to-image (`POST /api/v1/image/faces/compare`) and embedding-to-embedding (`POST /api/v1/image/faces/compare/embeddings`)
  - **Batch Extraction** — multi-image ingestion with per-item partial failure isolation (`POST /api/v1/image/faces/extract/batch`)
  - **Privacy / Anonymization** — face redaction via Gaussian blur, pixelation, or solid mask (`POST /api/v1/image/faces/redact`)
  - **Optional Attributes & Passive Liveness** — opt-in InsightFace `genderage`/`landmark_3d_68` modules and pluggable ONNX Presentation Attack Detection (`POST /api/v1/image/faces/liveness`)
- **Production Hardening:** strict model version fingerprinting, bounded concurrency with `503` backpressure, request timeouts (`504`), multi-key `X-API-Key` auth, per-key rate limiting (`429`), structured JSON logs, and Prometheus `/metrics`.
- **Supported image formats:** JPEG, PNG, WEBP, HEIC/HEIF (with automatic EXIF orientation handling).

> **Commercial Licensing Note:** InsightFace's default pretrained `buffalo_l` / `buffalo_s` weights are licensed for non-commercial research use unless a commercial license is obtained from InsightFace. `FaceProcessor` exposes configurable model packs, module selection, and strict model version fingerprints so commercially licensed ONNX weights can be substituted without changing the API contract.

## Quick Start (Local)

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python main.py
```

By default, local startup binds `http://127.0.0.1:8000`.

## Interactive API Docs

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

For full endpoint contracts, payload schemas, error codes, and client examples, see [docs/API.md](./docs/API.md).

## Endpoints Summary

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/v1/image/faces/extract` | Optional `X-API-Key` | Extract faces, embeddings, optional crops/annotations, landmarks, FQA, attributes, and liveness. |
| `POST` | `/api/v1/image/faces/extract/batch` | Optional `X-API-Key` | Process multiple images in one call with partial failure isolation. |
| `POST` | `/api/v1/image/faces/compare` | Optional `X-API-Key` | Pairwise 1:1 / M:N face comparison between two uploaded images. |
| `POST` | `/api/v1/image/faces/compare/embeddings` | Optional `X-API-Key` | Vectorized 1:1 or 1:N cosine similarity comparison on 512-dim embeddings. |
| `POST` | `/api/v1/image/faces/redact` | Optional `X-API-Key` | Anonymize detected faces (`blur`, `pixelate`, `solid`) returning JSON or raw image bytes. |
| `POST` | `/api/v1/image/faces/liveness` | Optional `X-API-Key` | Passive anti-spoofing check using a configured ONNX PAD model (`501` if unconfigured). |
| `GET` | `/health` | Public | Lightweight liveness probe. |
| `GET` | `/health/ready` | Public | Readiness probe exposing loaded `modelInfo` fingerprint and `livenessEnabled`. |
| `GET` | `/metrics` | Public | Prometheus metrics exposition endpoint. |

## Configuration

All legacy `EXTRACTOR_*` and `FACE_EXTRACTOR_API_KEY` variables remain supported as fallbacks.

| Environment Variable | Fallback | Default | Description |
| --- | --- | --- | --- |
| `PROCESSOR_API_KEYS` | `FACE_EXTRACTOR_API_KEY` / `PROCESSOR_API_KEY` | *(empty)* | Multi-key `label:secret,label2:secret2` or single key for `X-API-Key` auth. |
| `PROCESSOR_HOST` | `EXTRACTOR_HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | Bind host address. |
| `PROCESSOR_PORT` | `EXTRACTOR_PORT` | `8000` (`80` in Docker) | Bind TCP port. |
| `PROCESSOR_CTX_ID` | `EXTRACTOR_CTX_ID` | `-1` | Execution device (`-1` = CPU, `0+` = CUDA GPU index). |
| `PROCESSOR_MODEL_PACK` | `EXTRACTOR_MODEL_PACK` | `buffalo_l` | InsightFace model pack (`buffalo_l`, `buffalo_s`, etc.). |
| `PROCESSOR_DET_SIZE` | `EXTRACTOR_DET_SIZE` | `640` | Square detector input size in pixels. |
| `PROCESSOR_ENABLED_MODULES` | `EXTRACTOR_ENABLED_MODULES` | `detection,recognition` | Comma-separated InsightFace modules (optional: `genderage`, `landmark_3d_68`, `landmark_2d_106`). |
| `PROCESSOR_ORT_THREADS` | — | `0` | ONNX Runtime intra-op thread count (`0` = auto). |
| `PROCESSOR_MAX_UPLOAD_BYTES` | `EXTRACTOR_MAX_UPLOAD_BYTES` | `20971520` (20 MB) | Maximum upload size per image in bytes. |
| `PROCESSOR_MAX_PIXELS` | `EXTRACTOR_MAX_PIXELS` | `40000000` (40 MP) | Maximum allowed image pixel count (`width * height`). |
| `PROCESSOR_MAX_FACES` | `EXTRACTOR_MAX_FACES` | `100` | Maximum detected faces allowed per image. |
| `PROCESSOR_MAX_BATCH_SIZE` | — | `10` | Maximum images allowed per `/extract/batch` request. |
| `PROCESSOR_MAX_CONCURRENCY` | — | `4` | Max concurrent in-flight inference requests before returning `503`. |
| `PROCESSOR_REQUEST_TIMEOUT_SECONDS` | — | `30.0` | Per-request processing timeout before returning `504`. |
| `PROCESSOR_RATE_LIMIT_RPM` | — | `0` | Per-API-key requests-per-minute limit (`0` = disabled). |
| `PROCESSOR_LIVENESS_MODEL_PATH` | — | *(empty)* | Optional path to a passive anti-spoofing ONNX model (e.g. MiniFASNet). |
| `PROCESSOR_LIVENESS_THRESHOLD` | — | `0.5` | Decision threshold for passive liveness (`0..1`). |
| `PROCESSOR_LOG_JSON` | — | `true` | Emit structured JSON logs. |

## Docker

```bash
docker build --platform linux/amd64 -t nextscalecomputing/face-processor:latest .
docker run --rm -p 8133:80 \
  --sysctl net.ipv4.ip_unprivileged_port_start=80 \
  -e PROCESSOR_API_KEY="your-secret-key" \
  nextscalecomputing/face-processor:latest
```

## Testing

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -p "test_*.py" -v
```
