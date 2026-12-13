# Deployment & Production Guide

This guide covers deploying `EazyFaceProcessor` with Docker Compose (CPU or NVIDIA GPU), keeping models warm in RAM/VRAM, and monitoring in production.

---

## 1. Docker Compose (CPU)

The repository ships with a production-ready [Dockerfile](../Dockerfile) and [docker-compose.yaml](../docker-compose.yaml):

```bash
export PROCESSOR_API_KEY="replace-with-strong-api-key"
export PROCESSOR_UI_PASSWORD="replace-with-strong-ui-password"
docker compose up -d --build
```

The InsightFace model pack (`buffalo_l`) is cached in the named Docker volume `face_processor_models` mounted at `/home/app/.insightface` so container restarts do not re-download weights.

---

## 2. Multi-Worker & NVIDIA GPU Deployment

Prebuilt multi-arch (`linux/amd64` + `linux/arm64`) CUDA images are published as `bitengine/face-processor:gpu` (built from [Dockerfile.gpu](../Dockerfile.gpu) with `onnxruntime-gpu` + CUDA 13 runtime libraries and `PROCESSOR_CTX_ID=0`).

For high-throughput GPU deployments:
- Use `image: bitengine/face-processor:gpu` with `PROCESSOR_CTX_ID=0`.
- Launch Uvicorn with multiple worker processes:

```yaml
image: bitengine/face-processor:gpu
command: ["uvicorn", "FaceProcessor.app:app", "--host", "0.0.0.0", "--port", "80", "--workers", "6", "--no-access-log"]
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

> **Multi-worker note:** Each Uvicorn worker maintains its own ONNX Runtime session and process-local `/ui/api/overview` statistics. The Web Console login cookie (`eazyface_session`) is stateless HMAC-SHA256 signed, so sessions remain valid across all workers.

---

## 3. Preventing Cold Starts & Idle Swapping

Models loaded in FastAPI `lifespan` stay resident in RAM/VRAM indefinitely until the container stops. If a host runs other memory-heavy workloads (such as local LLMs), Linux may swap idle pages to disk:

1. **Disable container swap on Linux cgroup v2:** Set `mem_limit` and `memswap_limit` to the same value in `docker-compose.yaml` (cgroup v2 ignores `mem_swappiness: 0`):
   ```yaml
   mem_limit: 32g
   memswap_limit: 32g
   ```
   Verify with `memory.swap.max == 0` in the container's cgroup directory.
2. **Periodic keep-warm (optional):** On multi-worker GPU hosts, a lightweight cron job sending `N` concurrent tiny synthetic images to `POST /api/v1/image/faces/extract` (with `includeAnnotatedImage=false`, `includeFacePhotos=false`, `includeEmbeddings=false`) every 10 minutes keeps all worker CUDA/ONNX contexts hot.

---

## 4. Security Hardening Checklist

- [ ] Set a strong `PROCESSOR_UI_PASSWORD` (do not keep the default `P@ssw0rd@1` in production) or set `PROCESSOR_UI_ENABLED=false` if only the API is needed.
- [ ] Configure `PROCESSOR_API_KEYS` (multi-key `label:secret` format) for API key rotation and per-client audit logging.
- [ ] Set `PROCESSOR_RATE_LIMIT_RPM` to protect against abuse.
- [ ] Place a TLS-terminating reverse proxy (Nginx, Caddy, Traefik, or Cloudflare) in front of the container so cookies and `X-API-Key` headers travel over HTTPS.
- [ ] Keep `PROCESSOR_MAX_UPLOAD_BYTES`, `PROCESSOR_MAX_PIXELS`, `PROCESSOR_MAX_FACES`, and `PROCESSOR_MAX_CONCURRENCY` tuned to your available RAM/VRAM.

---

## 5. Health Probes & Prometheus Monitoring

- **Liveness Probe:** `GET /health` → `200 {"status": "ready"}`
- **Readiness Probe:** `GET /health/ready` → `200` with loaded `modelInfo` and `livenessEnabled` (`503` while models are still loading)
- **Prometheus Scrape Target:** `GET /metrics`
  - `face_processor_requests_total{endpoint, status}`
  - `face_processor_request_duration_seconds{endpoint}`
  - `face_processor_faces_detected_total{endpoint}`
  - `face_processor_inflight_requests`
  - `face_processor_rate_limited_total{client}`
