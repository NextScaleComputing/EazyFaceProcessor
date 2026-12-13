# EazyFaceProcessor API Documentation

Base URL (local default): `http://127.0.0.1:8000`

Interactive interfaces:
- **Web Console UI:** `GET /` (or `GET /ui`) — see [Web Console UI Guide](./WEB_UI.md)
- **Swagger UI:** `GET /docs`
- **ReDoc:** `GET /redoc`
- **OpenAPI Schema:** `GET /openapi.json`

---

## Authentication, Correlation & Rate Limiting

- **API Key (`X-API-Key`):** When `PROCESSOR_API_KEYS` (comma-separated `label:secret` pairs) or `PROCESSOR_API_KEY` / `FACE_EXTRACTOR_API_KEY` is configured, all `/api/v1/*` routes require `X-API-Key` (or a valid `eazyface_session` cookie from the Web Console UI).
- **Correlation ID (`X-Request-ID`):** Supplied `X-Request-ID` headers are echoed back on every response; otherwise a UUID v4 is generated.
- **Rate Limiting:** When `PROCESSOR_RATE_LIMIT_RPM > 0`, per-key (or per-client) token bucket limiting returns `429 Too Many Requests` with a `Retry-After` header.
- **Backpressure & Timeouts:** Requests exceeding `PROCESSOR_MAX_CONCURRENCY` receive `503 Service Unavailable` (`code: "server_busy"`). Requests exceeding `PROCESSOR_REQUEST_TIMEOUT_SECONDS` receive `504 Gateway Timeout` (`code: "request_timeout"`).
- **Public Endpoints:** `/health`, `/health/ready`, `/metrics`, `/docs`, `/redoc`, `/openapi.json`.

---

## Endpoints

### 1. Extract Faces

`POST /api/v1/image/faces/extract` (`multipart/form-data`)

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `image` | file | *(required)* | Image file (`JPEG`, `PNG`, `WEBP`, `HEIC`). |
| `requestId` | string | `""` | Optional correlation ID (max 128 chars). |
| `includeAnnotatedImage` | bool | `true` | Include base64 annotated source image. Set `false` to reduce payload size. |
| `includeFacePhotos` | bool | `true` | Include base64 112x112 aligned face crops. |
| `includeEmbeddings` | bool | `true` | Include 512-dim L2-normalized ArcFace embeddings. |
| `includeLandmarks` | bool | `false` | Include 5-point facial landmarks (`left_eye`, `right_eye`, `nose`, `left_mouth`, `right_mouth`). |
| `includeQuality` | bool | `false` | Include Face Quality Assessment (`overallScore`, `blurScore`, `brightness`, `faceSize`, `pose`, `isAcceptable`, `reasons`). |
| `includeAttributes` | bool | `false` | Include `age`, `gender` (requires `genderage` module), and `pose`. |
| `includeLiveness` | bool | `false` | Include passive liveness result when a PAD ONNX model is configured. |
| `minConfidence` | float | `0.0` | Filter out detections below this confidence (`0..1`). |
| `minFaceSize` | int | `0` | Filter out faces whose `min(width, height)` is below this pixel threshold. |
| `maxFaces` | int | *(none)* | Cap returned faces after sorting. |
| `sortBy` | string | `"default"` | Sort order: `default`, `confidence`, or `area`. |

Every response includes `modelInfo` (`pack`, `recognitionModel`, `embeddingDim`, `detSize`, `enabledModules`, `fingerprint`) and `processingTimeMs` so downstream vector databases can verify embedding compatibility.

---

### 2. Batch Extract Faces

`POST /api/v1/image/faces/extract/batch` (`multipart/form-data`)

Accepts repeated `images` file fields (up to `PROCESSOR_MAX_BATCH_SIZE`, default `10`) plus the same extraction option flags as `/extract` (`includeAnnotatedImage` defaults to `false` in batch mode). Returns per-item results (`status: "completed" | "failed"`) with partial failure isolation.

---

### 3. Compare Faces (Images)

`POST /api/v1/image/faces/compare` (`multipart/form-data`)

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `sourceImage` | file | *(required)* | Reference image. |
| `targetImage` | file | *(required)* | Comparison image. |
| `threshold` | float | `0.4` | Cosine similarity threshold (`-1..1`). |
| `minConfidence` | float | `0.0` | Optional detection confidence filter. |
| `minFaceSize` | int | `0` | Optional minimum face size filter. |
| `requestId` | string | `""` | Optional correlation ID. |

Returns `matched`, `similarity`, `bestMatch`, all pairwise `matches`, `sourceFaceCount`, `targetFaceCount`, and `modelInfo`.

---

### 4. Compare Embeddings (1:1 or 1:N)

`POST /api/v1/image/faces/compare/embeddings` (`application/json`)

```json
{
  "source": [0.01, "... 512 floats ..."],
  "targets": [[0.01, "... 512 floats ..."]],
  "threshold": 0.4,
  "requestId": "emb-001"
}
```

Returns vectorized cosine similarity for each target, `bestMatchIndex`, `bestSimilarity`, and `matched`.

---

### 5. Redact / Anonymize Faces

`POST /api/v1/image/faces/redact` (`multipart/form-data`)

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `image` | file | *(required)* | Image to anonymize. |
| `method` | string | `"blur"` | Redaction method: `blur`, `pixelate`, or `solid`. |
| `strength` | int | `25` | Redaction intensity (`1..100`). |
| `padding` | float | `0.1` | Relative bounding-box expansion (`0.0..1.0`). |
| `outputFormat` | string | `"jpeg"` | Encoded image format: `jpeg` or `png`. |
| `responseFormat` | string | `"json"` | `json` (metadata + base64) or `image` (raw image bytes with `X-Redacted-Face-Count` header). |

---

### 6. Passive Liveness Check

`POST /api/v1/image/faces/liveness` (`multipart/form-data`)

Evaluates detected faces against a configured ONNX PAD model (`PROCESSOR_LIVENESS_MODEL_PATH`). Returns `501 Not Implemented` (`code: "liveness_not_configured"`) when no liveness model is configured.

---

### 7. Monitoring & Observability

- `GET /health` — Lightweight liveness probe (`{"status": "ready"}`).
- `GET /health/ready` — Readiness probe returning `modelInfo` and `livenessEnabled` (`503` if model is not loaded).
- `GET /metrics` — Prometheus metrics (`face_processor_requests_total`, `face_processor_request_duration_seconds`, `face_processor_faces_detected_total`, `face_processor_inflight_requests`, `face_processor_rate_limited_total`).

---

## Quick `curl` Examples

### Extract faces with FQA and landmarks
```bash
curl -X POST http://127.0.0.1:8000/api/v1/image/faces/extract \
  -H "X-API-Key: your-secret-key" \
  -F "image=@photo.jpg" \
  -F "includeQuality=true" \
  -F "includeLandmarks=true"
```

### Compare two face images (1:1)
```bash
curl -X POST http://127.0.0.1:8000/api/v1/image/faces/compare \
  -H "X-API-Key: your-secret-key" \
  -F "sourceImage=@id_card.jpg" \
  -F "targetImage=@selfie.jpg" \
  -F "threshold=0.4"
```

### Redact faces and save raw JPEG
```bash
curl -X POST http://127.0.0.1:8000/api/v1/image/faces/redact \
  -H "X-API-Key: your-secret-key" \
  -F "image=@group.jpg" \
  -F "method=blur" \
  -F "strength=35" \
  -F "responseFormat=image" \
  --output redacted.jpg
```
