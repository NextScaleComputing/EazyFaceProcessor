# EazyFaceExtractor API Documentation

Base URL (local default): `http://127.0.0.1:8000`

Interactive OpenAPI documentation:
- Swagger UI: `GET /docs`
- ReDoc: `GET /redoc`
- OpenAPI Schema: `GET /openapi.json`

---

## Authentication

When `FACE_EXTRACTOR_API_KEY` (or fallback `PROCESSOR_API_KEY`) is configured, clients must include the API key in the request header for extraction requests:

```http
X-API-Key: <your-api-key>
```

- If no API key is configured, `POST /api/v1/image/faces/extract` accepts unauthenticated requests.
- Health (`/health`, `/health/ready`) and documentation (`/docs`, `/redoc`, `/openapi.json`) endpoints are always public.

---

## Endpoints

### 1. Extract Faces

`POST /api/v1/image/faces/extract`

Detects all faces in the uploaded image and returns:
- Source image dimensions (after EXIF orientation)
- An annotated JPEG image with bounding boxes and labels (`person-1`, `person-2`, ...)
- Per-face bounding boxes, confidence scores, aligned 112x112 JPEG crops, and L2-normalized 512-dimensional ArcFace embeddings.

#### Request (`multipart/form-data`)

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `image` | file | Yes | Image file (`image/jpeg`, `image/png`, `image/webp`, `image/heic`, etc.). Max size defaults to 20 MB. |
| `requestId` | string | No | Optional correlation ID (max 128 chars). A UUID v4 is generated if omitted or empty. |

#### Response (`200 OK`, `application/json`)

```json
{
  "requestId": "req-001",
  "status": "completed",
  "sourceImage": {
    "width": 1280,
    "height": 720
  },
  "coordinateSystem": "pixels-top-left",
  "detectionType": "face",
  "annotatedImage": {
    "mediaType": "image/jpeg",
    "base64": "/9j/4AAQSkZJRgABAQAAAQABAAD/..."
  },
  "persons": [
    {
      "id": "person-1",
      "confidence": 0.9124,
      "boundingBox": {
        "x": 420,
        "y": 150,
        "width": 180,
        "height": 220
      },
      "photo": {
        "mediaType": "image/jpeg",
        "base64": "/9j/4AAQSkZJRgABAQAAAQABAAD/..."
      },
      "encoding": {
        "type": "face-embedding",
        "model": "insightface/buffalo_l/ArcFace",
        "dimensions": 512,
        "normalized": true,
        "values": [0.0123, -0.0456, "... 510 more floats ..."]
      }
    }
  ]
}
```

> If no faces are detected in a valid image, the endpoint returns `200 OK` with `"persons": []`.

#### Error Responses

| HTTP Status | `detail.code` / Cause | Example Response |
| --- | --- | --- |
| `400 Bad Request` | `invalid_image` — empty file, corrupt/unsupported image, or invalid `Content-Length` | `{"detail": {"code": "invalid_image", "message": "The upload is not a supported, readable image.", "requestId": "..."}}` |
| `401 Unauthorized` | Missing or wrong `X-API-Key` when API key is configured | `{"detail": "Invalid API key."}` |
| `413 Payload Too Large` | `processing_limit` — upload bytes, pixel count, or detected face count exceeded | `{"detail": {"code": "processing_limit", "message": "Upload exceeds the size limit.", "requestId": "..."}}` |
| `422 Unprocessable Entity` | Missing required `image` field or `requestId` longer than 128 chars | FastAPI validation error payload |
| `500 Internal Server Error` | `processing_failed` — unexpected processing error | `{"detail": {"code": "processing_failed", "message": "Image processing failed.", "requestId": "..."}}` |

---

### 2. Liveness Probe

`GET /health`

Returns `200 OK`:

```json
{
  "status": "ready"
}
```

---

### 3. Readiness Probe

`GET /health/ready`

Returns `200 OK` when the face model is loaded, or `503 Service Unavailable` if not ready:

```json
{
  "status": "ready",
  "processor": "ready"
}
```

---

## Examples

### cURL

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/image/faces/extract" \
  -H "X-API-Key: your-api-key" \
  -F "image=@/path/to/photo.jpg" \
  -F "requestId=req-001"
```

### Python (`httpx`)

```python
import httpx

with open("photo.jpg", "rb") as f:
    response = httpx.post(
        "http://127.0.0.1:8000/api/v1/image/faces/extract",
        headers={"X-API-Key": "your-api-key"},
        files={"image": ("photo.jpg", f, "image/jpeg")},
        data={"requestId": "req-001"},
        timeout=30.0,
    )
response.raise_for_status()
result = response.json()
print(f"Detected {len(result['persons'])} face(s)")
```

### C# (`HttpClient`)

```csharp
using var client = new HttpClient();
client.DefaultRequestHeaders.Add("X-API-Key", "your-api-key");

using var form = new MultipartFormDataContent();
form.Add(new ByteArrayContent(File.ReadAllBytes("photo.jpg")), "image", "photo.jpg");
form.Add(new StringContent("req-001"), "requestId");

var response = await client.PostAsync("http://127.0.0.1:8000/api/v1/image/faces/extract", form);
response.EnsureSuccessStatusCode();
var json = await response.Content.ReadAsStringAsync();
```

