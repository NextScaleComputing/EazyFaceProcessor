# EazyFaceExtractor

Stateless microservice dedicated to extracting faces and 512-dimensional ArcFace embeddings from uploaded images via `POST /api/v1/image/faces/extract`.

- **No database / no Qdrant dependency** — images are decoded and processed in memory and never persisted.
- **Model:** InsightFace `buffalo_l` (`detection` + `recognition`, 512-dim L2-normalized ArcFace embeddings).
- **Supported image formats:** JPEG, PNG, WEBP, HEIC/HEIF (with automatic EXIF orientation handling).

## Quick Start (Local)

From the repository root:

```powershell
python -m venv EazyFaceExtractor\.venv
.\EazyFaceExtractor\.venv\Scripts\pip install -r EazyFaceExtractor\requirements.txt
.\EazyFaceExtractor\.venv\Scripts\python -m EazyFaceExtractor.main
```

By default, local startup binds `http://127.0.0.1:8000`.

## Interactive API Docs

Once running, interactive documentation is available without authentication:

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

For the full endpoint contract, payload schemas, error codes, and client examples, see [docs/API.md](./docs/API.md).

## Configuration

| Environment Variable | Fallback | Default | Description |
| --- | --- | --- | --- |
| `FACE_EXTRACTOR_API_KEY` | `PROCESSOR_API_KEY` | *(empty)* | Optional API key checked via `X-API-Key` header. If empty, authentication is disabled. |
| `EXTRACTOR_HOST` | `PROCESSOR_HOST` | `127.0.0.1` (`0.0.0.0` in Docker) | Bind host address. |
| `EXTRACTOR_PORT` | `PROCESSOR_PORT` | `8000` (`80` in Docker) | Bind TCP port. |
| `EXTRACTOR_CTX_ID` | `PROCESSOR_CTX_ID` | `-1` | Execution device (`-1` = CPU, `0+` = CUDA GPU index). |
| `EXTRACTOR_MAX_UPLOAD_BYTES` | `PROCESSOR_MAX_UPLOAD_BYTES` | `20971520` (20 MB) | Maximum upload size in bytes. |
| `EXTRACTOR_MAX_PIXELS` | `PROCESSOR_MAX_PIXELS` | `40000000` (40 MP) | Maximum allowed image pixel count (`width * height`). |
| `EXTRACTOR_MAX_FACES` | `PROCESSOR_MAX_FACES` | `100` | Maximum detected faces allowed per image. |

## Endpoints Summary

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `POST` | `/api/v1/image/faces/extract` | Optional `X-API-Key` | Upload an image and extract face bounding boxes, 112x112 aligned crops, annotated image, and 512-dim embeddings. |
| `GET` | `/health` | Public | Lightweight liveness probe. |
| `GET` | `/health/ready` | Public | Readiness probe verifying the face model is loaded. |

## Docker

Build and run from the `EazyFaceExtractor` directory:

```bash
docker build --platform linux/amd64 -t bitengine/eazyface-extractor:latest .
docker run --rm -p 8133:80 \
  --sysctl net.ipv4.ip_unprivileged_port_start=80 \
  -e FACE_EXTRACTOR_API_KEY="your-secret-key" \
  bitengine/eazyface-extractor:latest
```

## Testing

```powershell
.\EazyFaceExtractor\.venv\Scripts\python -m unittest discover -s EazyFaceExtractor\tests -p "test_*.py" -v
```

