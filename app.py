from __future__ import annotations

import asyncio
import hmac
import logging
import os
import platform
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

try:
    from .config import ProcessorConfig
    from .image_processor import (
        ExtractOptions,
        FeatureUnavailable,
        ImageProcessor,
        InvalidImage,
        ProcessingLimit,
    )
    from .observability import MetricsRegistry, RateLimiter, configure_logging
    from .schemas import (
        BatchProcessingResult,
        CompareResult,
        EmbeddingCompareRequest,
        EmbeddingCompareResult,
        HealthResult,
        LivenessCheckResult,
        ProcessingResult,
        ReadinessResult,
        RedactResult,
    )
    from .ui import (
        UI_SESSION_COOKIE,
        UI_SESSION_TTL_SECONDS,
        create_session_token,
        render_ui_html,
        verify_session_token,
    )
except ImportError:
    from config import ProcessorConfig
    from image_processor import (
        ExtractOptions,
        FeatureUnavailable,
        ImageProcessor,
        InvalidImage,
        ProcessingLimit,
    )
    from observability import MetricsRegistry, RateLimiter, configure_logging
    from schemas import (
        BatchProcessingResult,
        CompareResult,
        EmbeddingCompareRequest,
        EmbeddingCompareResult,
        HealthResult,
        LivenessCheckResult,
        ProcessingResult,
        ReadinessResult,
        RedactResult,
    )
    from ui import (
        UI_SESSION_COOKIE,
        UI_SESSION_TTL_SECONDS,
        create_session_token,
        render_ui_html,
        verify_session_token,
    )

log = logging.getLogger(__name__)

EXTRACT_PATH = "/api/v1/image/faces/extract"
BATCH_EXTRACT_PATH = "/api/v1/image/faces/extract/batch"
COMPARE_PATH = "/api/v1/image/faces/compare"
COMPARE_EMBEDDINGS_PATH = "/api/v1/image/faces/compare/embeddings"
REDACT_PATH = "/api/v1/image/faces/redact"
LIVENESS_PATH = "/api/v1/image/faces/liveness"
METRICS_PATH = "/metrics"

_PROTECTED_PREFIX = "/api/v1/"
_MULTIPART_OVERHEAD_BYTES = 65_536


class _UiLoginRequest(BaseModel):
    password: str


def _load_default_processor(cfg: ProcessorConfig) -> ImageProcessor:
    return ImageProcessor.load(
        ctx_id=cfg.ctx_id,
        model_pack=cfg.model_pack,
        det_size=cfg.det_size,
        enabled_modules=cfg.enabled_modules,
        ort_threads=cfg.ort_threads,
        max_pixels=cfg.max_pixels,
        max_faces=cfg.max_faces,
        liveness_model_path=cfg.liveness_model_path,
        liveness_threshold=cfg.liveness_threshold,
    )


def _match_api_key(supplied: str, api_keys: dict[str, str]) -> str | None:
    if not supplied:
        return None
    supplied_bytes = supplied.encode("utf-8")
    for key_id, secret in api_keys.items():
        if hmac.compare_digest(supplied_bytes, secret.encode("utf-8")):
            return key_id
    return None


def _max_content_length_for_path(path: str, cfg: ProcessorConfig) -> int | None:
    if path in {EXTRACT_PATH, REDACT_PATH, LIVENESS_PATH}:
        return cfg.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES
    if path == COMPARE_PATH:
        return (cfg.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES) * 2
    if path == BATCH_EXTRACT_PATH:
        return (cfg.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES) * cfg.max_batch_size
    return None


def _validate_content_length(length: str | None, max_bytes: int | None) -> JSONResponse | None:
    if length is None or max_bytes is None:
        return None
    try:
        size = int(length)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
    if size < 0:
        return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
    if size > max_bytes:
        return JSONResponse(status_code=413, content={"detail": "Upload exceeds the size limit."})
    return None


def _read_upload_bytes(image: UploadFile, upload_limit: int) -> bytes:
    data = image.file.read(upload_limit + 1)
    if not data:
        raise InvalidImage("The image upload is empty.")
    if len(data) > upload_limit:
        raise ProcessingLimit("Upload exceeds the size limit.")
    return data


class _ConcurrencyGate:
    """Non-blocking concurrency gate returning immediate 503 backpressure when saturated."""

    def __init__(self, max_concurrency: int) -> None:
        self.max_concurrency = max_concurrency
        self._lock = threading.Lock()
        self._active = 0

    def try_acquire(self) -> bool:
        with self._lock:
            if self._active >= self.max_concurrency:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)


def create_app(
    processor=None,
    *,
    config: ProcessorConfig | None = None,
    max_upload_bytes: int | None = None,
    api_key: str | None = None,
    api_keys: dict[str, str] | None = None,
    max_concurrency: int | None = None,
    request_timeout_seconds: float | None = None,
    max_batch_size: int | None = None,
    rate_limit_rpm: int | None = None,
    ui_password: str | None = None,
    ui_enabled: bool | None = None,
) -> FastAPI:
    cfg = (
        config
        if config is not None
        else ProcessorConfig.from_env(
            max_upload_bytes=max_upload_bytes,
            api_key=api_key,
            api_keys=api_keys,
            max_concurrency=max_concurrency,
            request_timeout_seconds=request_timeout_seconds,
            max_batch_size=max_batch_size,
            rate_limit_rpm=rate_limit_rpm,
            ui_password=ui_password,
            ui_enabled=ui_enabled,
        )
    )
    configure_logging(json_enabled=cfg.log_json)

    metrics = MetricsRegistry()
    rate_limiter = RateLimiter(cfg.rate_limit_rpm)
    gate = _ConcurrencyGate(cfg.max_concurrency)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.processor = (
            processor if processor is not None else _load_default_processor(cfg)
        )
        application.state.executor = ThreadPoolExecutor(
            max_workers=cfg.max_concurrency,
            thread_name_prefix="face-worker",
        )
        try:
            yield
        finally:
            application.state.executor.shutdown(wait=False)
            application.state.processor = None

    application = FastAPI(
        title="EazyFaceProcessor",
        version="2.0.0",
        lifespan=lifespan,
        description=(
            "Commercial-grade stateless microservice for face detection, alignment, "
            "512-dimensional ArcFace embeddings, Face Quality Assessment (FQA), "
            "1:1 & 1:N verification, batch extraction, privacy redaction, and optional "
            "attributes & passive liveness detection. Images are processed in memory and never persisted."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    application.state.config = cfg
    application.state.metrics = metrics

    api_key_header = APIKeyHeader(name="X-API-Key", scheme_name="ProcessorApiKey", auto_error=False)
    protected = [Depends(api_key_header)] if cfg.api_keys else []

    async def _run_bounded(request: Request, correlation_id: str, fn, *args, **kwargs):
        if not gate.try_acquire():
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "server_busy",
                    "message": "Server is at maximum concurrency capacity. Please retry shortly.",
                    "requestId": correlation_id,
                },
                headers={"Retry-After": "1"},
            )
        metrics.set_inflight_delta(1)
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(request.app.state.executor, lambda: fn(*args, **kwargs)),
                timeout=cfg.request_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail={
                    "code": "request_timeout",
                    "message": "Processing exceeded the configured request timeout.",
                    "requestId": correlation_id,
                },
            ) from exc
        finally:
            metrics.set_inflight_delta(-1)
            gate.release()

    @application.middleware("http")
    async def request_guard_and_observability(request: Request, call_next):
        started = time.perf_counter()
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        request.state.client_key_id = "anonymous"
        path = request.url.path

        if path.startswith(_PROTECTED_PREFIX):
            if cfg.api_keys:
                matched_id = _match_api_key(request.headers.get("X-API-Key", ""), cfg.api_keys)
                if matched_id is None and cfg.ui_enabled and verify_session_token(
                    request.cookies.get(UI_SESSION_COOKIE), cfg.ui_password
                ):
                    matched_id = "ui-admin"
                if matched_id is None:
                    response = JSONResponse(
                        status_code=401, content={"detail": "Invalid API key."}
                    )
                    response.headers["X-Request-ID"] = request_id
                    metrics.record_request(
                        method=request.method,
                        endpoint=path,
                        status_code=401,
                        duration_sec=time.perf_counter() - started,
                        request_id=request_id,
                        client_key_id="anonymous",
                    )
                    return response
                request.state.client_key_id = matched_id

            if rate_limiter.enabled:
                client_bucket = (
                    request.state.client_key_id
                    if request.state.client_key_id != "anonymous"
                    else (request.client.host if request.client else "anonymous")
                )
                allowed, retry_after = rate_limiter.allow(client_bucket)
                if not allowed:
                    metrics.record_rate_limited(client_bucket)
                    metrics.record_request(
                        method=request.method,
                        endpoint=path,
                        status_code=429,
                        duration_sec=time.perf_counter() - started,
                        request_id=request_id,
                        client_key_id=request.state.client_key_id,
                    )
                    response = JSONResponse(
                        status_code=429,
                        content={
                            "detail": {
                                "code": "rate_limited",
                                "message": "Rate limit exceeded. Please retry later.",
                                "requestId": request_id,
                            }
                        },
                        headers={"Retry-After": str(int(retry_after))},
                    )
                    response.headers["X-Request-ID"] = request_id
                    return response

            rejection = _validate_content_length(
                request.headers.get("content-length"),
                _max_content_length_for_path(path, cfg),
            )
            if rejection is not None:
                rejection.headers["X-Request-ID"] = request_id
                metrics.record_request(
                    method=request.method,
                    endpoint=path,
                    status_code=rejection.status_code,
                    duration_sec=time.perf_counter() - started,
                    request_id=request_id,
                    client_key_id=request.state.client_key_id,
                )
                return rejection

        response = await call_next(request)
        duration_sec = time.perf_counter() - started
        response.headers.setdefault("X-Request-ID", request_id)
        metrics.record_request(
            method=request.method,
            endpoint=path,
            status_code=response.status_code,
            duration_sec=duration_sec,
            request_id=request_id,
            client_key_id=request.state.client_key_id,
            track_in_dashboard=not path.startswith("/ui/api/"),
        )
        log.info(
            "request_completed",
            extra={
                "requestId": request_id,
                "method": request.method,
                "path": path,
                "statusCode": response.status_code,
                "durationMs": round(duration_sec * 1000.0, 2),
                "clientKeyId": request.state.client_key_id,
            },
        )
        return response

    @application.get("/health", response_model=HealthResult, tags=["Monitoring"], summary="Liveness probe")
    def health():
        return {"status": "ready"}

    @application.get(
        "/health/ready",
        response_model=ReadinessResult,
        tags=["Monitoring"],
        summary="Readiness probe with model version info",
        responses={503: {"model": ReadinessResult}},
    )
    def readiness(request: Request):
        proc = getattr(request.app.state, "processor", None)
        ready = proc is not None
        status = "ready" if ready else "unavailable"
        payload = {
            "status": status,
            "processor": status,
            "modelInfo": proc.model_info if ready and hasattr(proc, "model_info") else None,
            "livenessEnabled": bool(getattr(proc, "liveness_enabled", False)) if ready else False,
        }
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    @application.get(
        METRICS_PATH,
        tags=["Monitoring"],
        summary="Prometheus metrics exposition endpoint",
        include_in_schema=True,
    )
    def prometheus_metrics():
        body, content_type = metrics.render()
        return Response(content=body, media_type=content_type)

    @application.post(
        EXTRACT_PATH,
        response_model=ProcessingResult,
        tags=["Faces"],
        summary="Extract faces, embeddings, landmarks, quality, and attributes from an image",
        dependencies=protected,
        responses={
            400: {"description": "Invalid image or parameter."},
            401: {"description": "Missing or invalid X-API-Key."},
            413: {"description": "Upload, pixel, or face limit exceeded."},
            429: {"description": "Rate limit exceeded."},
            500: {"description": "Image processing failed."},
            503: {"description": "Server busy (max concurrency reached)."},
            504: {"description": "Request timed out."},
        },
    )
    async def extract_faces(
        request: Request,
        image: UploadFile = File(..., description="Image file to scan for faces (JPEG, PNG, WEBP, HEIC)."),
        requestId: str = Form(default="", max_length=128, description="Optional correlation ID."),
        includeAnnotatedImage: bool = Form(default=True, description="Include base64 annotated source image."),
        includeFacePhotos: bool = Form(default=True, description="Include base64 112x112 aligned face crops."),
        includeEmbeddings: bool = Form(default=True, description="Include 512-dim ArcFace embeddings."),
        includeLandmarks: bool = Form(default=False, description="Include 5-point facial landmarks."),
        includeQuality: bool = Form(default=False, description="Include Face Quality Assessment (FQA) metrics."),
        includeAttributes: bool = Form(default=False, description="Include age, gender, and pose attributes."),
        includeLiveness: bool = Form(default=False, description="Include passive liveness score if configured."),
        minConfidence: float = Form(default=0.0, ge=0.0, le=1.0, description="Minimum detection confidence (0..1)."),
        minFaceSize: int = Form(default=0, ge=0, description="Minimum face bounding box side in pixels."),
        maxFaces: int | None = Form(default=None, ge=1, description="Maximum faces to return after sorting."),
        sortBy: Literal["default", "confidence", "area"] = Form(
            default="default", description="Sort order for returned faces."
        ),
    ):
        correlation_id = requestId or getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            opts = ExtractOptions(
                include_annotated_image=includeAnnotatedImage,
                include_face_photos=includeFacePhotos,
                include_embeddings=includeEmbeddings,
                include_landmarks=includeLandmarks,
                include_quality=includeQuality,
                include_attributes=includeAttributes,
                include_liveness=includeLiveness,
                min_confidence=minConfidence,
                min_face_size=minFaceSize,
                max_faces=maxFaces,
                sort_by=sortBy,
            )
            data = _read_upload_bytes(image, cfg.max_upload_bytes)
            result = await _run_bounded(
                request,
                correlation_id,
                request.app.state.processor.process,
                data,
                correlation_id,
                opts,
            )
            metrics.record_faces(EXTRACT_PATH, len(result["persons"]))
            return result
        except HTTPException:
            raise
        except InvalidImage as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_image", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except ProcessingLimit as exc:
            raise HTTPException(
                status_code=413,
                detail={"code": "processing_limit", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_parameter", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except Exception as exc:
            log.exception("Image processing failed", extra={"requestId": correlation_id})
            raise HTTPException(
                status_code=500,
                detail={
                    "code": "processing_failed",
                    "message": "Image processing failed.",
                    "requestId": correlation_id,
                },
            ) from exc
        finally:
            image.file.close()

    @application.post(
        BATCH_EXTRACT_PATH,
        response_model=BatchProcessingResult,
        tags=["Faces"],
        summary="Batch extract faces from multiple images with partial failure isolation",
        dependencies=protected,
    )
    async def extract_faces_batch(
        request: Request,
        images: list[UploadFile] = File(..., description="Multiple image files to process."),
        requestId: str = Form(default="", max_length=128),
        includeAnnotatedImage: bool = Form(default=False),
        includeFacePhotos: bool = Form(default=True),
        includeEmbeddings: bool = Form(default=True),
        includeLandmarks: bool = Form(default=False),
        includeQuality: bool = Form(default=False),
        includeAttributes: bool = Form(default=False),
        includeLiveness: bool = Form(default=False),
        minConfidence: float = Form(default=0.0, ge=0.0, le=1.0),
        minFaceSize: int = Form(default=0, ge=0),
        maxFaces: int | None = Form(default=None, ge=1),
        sortBy: Literal["default", "confidence", "area"] = Form(default="default"),
    ):
        started = time.perf_counter()
        correlation_id = requestId or getattr(request.state, "request_id", str(uuid.uuid4()))
        if not images:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_batch", "message": "At least one image is required.", "requestId": correlation_id},
            )
        if len(images) > cfg.max_batch_size:
            for img in images:
                img.file.close()
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "batch_limit_exceeded",
                    "message": f"Batch size exceeds maximum of {cfg.max_batch_size} images.",
                    "requestId": correlation_id,
                },
            )

        opts = ExtractOptions(
            include_annotated_image=includeAnnotatedImage,
            include_face_photos=includeFacePhotos,
            include_embeddings=includeEmbeddings,
            include_landmarks=includeLandmarks,
            include_quality=includeQuality,
            include_attributes=includeAttributes,
            include_liveness=includeLiveness,
            min_confidence=minConfidence,
            min_face_size=minFaceSize,
            max_faces=maxFaces,
            sort_by=sortBy,
        )

        payloads: list[tuple[int, str, bytes | None, dict | None]] = []
        for idx, upload in enumerate(images):
            fname = upload.filename or f"image-{idx}"
            try:
                raw = _read_upload_bytes(upload, cfg.max_upload_bytes)
                payloads.append((idx, fname, raw, None))
            except InvalidImage as exc:
                payloads.append((idx, fname, None, {"code": "invalid_image", "message": str(exc)}))
            except ProcessingLimit as exc:
                payloads.append((idx, fname, None, {"code": "processing_limit", "message": str(exc)}))
            finally:
                upload.file.close()

        def _process_batch_sync() -> list[dict]:
            items: list[dict] = []
            for idx, fname, raw, pre_err in payloads:
                if pre_err is not None or raw is None:
                    items.append(
                        {
                            "index": idx,
                            "filename": fname,
                            "status": "failed",
                            "result": None,
                            "error": pre_err,
                        }
                    )
                    continue
                item_req_id = f"{correlation_id}:{idx}"
                try:
                    res = request.app.state.processor.process(raw, item_req_id, opts)
                    items.append(
                        {
                            "index": idx,
                            "filename": fname,
                            "status": "completed",
                            "result": res,
                            "error": None,
                        }
                    )
                except InvalidImage as exc:
                    items.append(
                        {
                            "index": idx,
                            "filename": fname,
                            "status": "failed",
                            "result": None,
                            "error": {"code": "invalid_image", "message": str(exc)},
                        }
                    )
                except ProcessingLimit as exc:
                    items.append(
                        {
                            "index": idx,
                            "filename": fname,
                            "status": "failed",
                            "result": None,
                            "error": {"code": "processing_limit", "message": str(exc)},
                        }
                    )
                except Exception:
                    log.exception("Batch item failed", extra={"requestId": item_req_id})
                    items.append(
                        {
                            "index": idx,
                            "filename": fname,
                            "status": "failed",
                            "result": None,
                            "error": {"code": "processing_failed", "message": "Image processing failed."},
                        }
                    )
            return items

        items = await _run_bounded(request, correlation_id, _process_batch_sync)
        succeeded = sum(1 for item in items if item["status"] == "completed")
        failed = len(items) - succeeded
        total_faces = sum(
            len(item["result"]["persons"]) for item in items if item["result"] is not None
        )
        metrics.record_faces(BATCH_EXTRACT_PATH, total_faces)

        return {
            "requestId": correlation_id,
            "status": "completed" if failed == 0 else ("partial" if succeeded > 0 else "failed"),
            "total": len(items),
            "succeeded": succeeded,
            "failed": failed,
            "processingTimeMs": round((time.perf_counter() - started) * 1000.0, 2),
            "items": items,
        }

    @application.post(
        COMPARE_PATH,
        response_model=CompareResult,
        tags=["Verification"],
        summary="Compare faces between two uploaded images (1:1 / pairwise verification)",
        dependencies=protected,
    )
    async def compare_faces(
        request: Request,
        sourceImage: UploadFile = File(..., description="Source image containing reference face(s)."),
        targetImage: UploadFile = File(..., description="Target image to compare against source."),
        threshold: float = Form(default=0.4, ge=-1.0, le=1.0, description="Cosine similarity threshold."),
        minConfidence: float = Form(default=0.0, ge=0.0, le=1.0),
        minFaceSize: int = Form(default=0, ge=0),
        requestId: str = Form(default="", max_length=128),
    ):
        correlation_id = requestId or getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            src_bytes = _read_upload_bytes(sourceImage, cfg.max_upload_bytes)
            tgt_bytes = _read_upload_bytes(targetImage, cfg.max_upload_bytes)
            result = await _run_bounded(
                request,
                correlation_id,
                request.app.state.processor.compare_images,
                src_bytes,
                tgt_bytes,
                correlation_id,
                threshold=threshold,
                min_confidence=minConfidence,
                min_face_size=minFaceSize,
            )
            metrics.record_faces(
                COMPARE_PATH,
                result["sourceFaceCount"] + result["targetFaceCount"],
            )
            return result
        except HTTPException:
            raise
        except InvalidImage as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_image", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except ProcessingLimit as exc:
            raise HTTPException(
                status_code=413,
                detail={"code": "processing_limit", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except Exception as exc:
            log.exception("Face comparison failed", extra={"requestId": correlation_id})
            raise HTTPException(
                status_code=500,
                detail={"code": "processing_failed", "message": "Face comparison failed.", "requestId": correlation_id},
            ) from exc
        finally:
            sourceImage.file.close()
            targetImage.file.close()

    @application.post(
        COMPARE_EMBEDDINGS_PATH,
        response_model=EmbeddingCompareResult,
        tags=["Verification"],
        summary="Compare a source 512-dim embedding against one or more target embeddings (1:1 or 1:N)",
        dependencies=protected,
    )
    def compare_embeddings(request: Request, body: EmbeddingCompareRequest):
        correlation_id = body.requestId or getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            return ImageProcessor.compare_embeddings(
                body.source,
                body.targets,
                correlation_id,
                threshold=body.threshold,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_embedding", "message": str(exc), "requestId": correlation_id},
            ) from exc

    @application.post(
        REDACT_PATH,
        response_model=RedactResult,
        tags=["Privacy"],
        summary="Detect and anonymize/redact faces (blur, pixelate, or solid mask)",
        dependencies=protected,
    )
    async def redact_faces(
        request: Request,
        image: UploadFile = File(..., description="Image to redact faces from."),
        method: Literal["blur", "pixelate", "solid"] = Form(default="blur"),
        strength: int = Form(default=25, ge=1, le=100),
        padding: float = Form(default=0.1, ge=0.0, le=1.0),
        minConfidence: float = Form(default=0.0, ge=0.0, le=1.0),
        minFaceSize: int = Form(default=0, ge=0),
        outputFormat: Literal["jpeg", "png"] = Form(default="jpeg"),
        responseFormat: Literal["json", "image"] = Form(
            default="json", description="Return JSON metadata + base64 or raw image bytes."
        ),
        requestId: str = Form(default="", max_length=128),
    ):
        correlation_id = requestId or getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            data = _read_upload_bytes(image, cfg.max_upload_bytes)
            payload, raw_bytes = await _run_bounded(
                request,
                correlation_id,
                request.app.state.processor.redact_faces,
                data,
                correlation_id,
                method=method,
                strength=strength,
                padding=padding,
                min_confidence=minConfidence,
                min_face_size=minFaceSize,
                output_format=outputFormat,
            )
            metrics.record_faces(REDACT_PATH, payload["redactedFaceCount"])
            if responseFormat == "image":
                return Response(
                    content=raw_bytes,
                    media_type=payload["redactedImage"]["mediaType"],
                    headers={
                        "X-Request-ID": correlation_id,
                        "X-Redacted-Face-Count": str(payload["redactedFaceCount"]),
                    },
                )
            return payload
        except HTTPException:
            raise
        except InvalidImage as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_image", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except ProcessingLimit as exc:
            raise HTTPException(
                status_code=413,
                detail={"code": "processing_limit", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_parameter", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except Exception as exc:
            log.exception("Face redaction failed", extra={"requestId": correlation_id})
            raise HTTPException(
                status_code=500,
                detail={"code": "processing_failed", "message": "Face redaction failed.", "requestId": correlation_id},
            ) from exc
        finally:
            image.file.close()

    @application.post(
        LIVENESS_PATH,
        response_model=LivenessCheckResult,
        tags=["Security"],
        summary="Run passive liveness / anti-spoofing check on detected faces",
        dependencies=protected,
        responses={501: {"description": "Liveness ONNX model not configured."}},
    )
    async def check_liveness(
        request: Request,
        image: UploadFile = File(..., description="Image to evaluate for passive liveness."),
        minConfidence: float = Form(default=0.0, ge=0.0, le=1.0),
        minFaceSize: int = Form(default=0, ge=0),
        requestId: str = Form(default="", max_length=128),
    ):
        correlation_id = requestId or getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            data = _read_upload_bytes(image, cfg.max_upload_bytes)
            result = await _run_bounded(
                request,
                correlation_id,
                request.app.state.processor.check_liveness,
                data,
                correlation_id,
                min_confidence=minConfidence,
                min_face_size=minFaceSize,
            )
            metrics.record_faces(LIVENESS_PATH, len(result["faces"]))
            return result
        except HTTPException:
            raise
        except FeatureUnavailable as exc:
            raise HTTPException(
                status_code=501,
                detail={"code": "liveness_not_configured", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except InvalidImage as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_image", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except ProcessingLimit as exc:
            raise HTTPException(
                status_code=413,
                detail={"code": "processing_limit", "message": str(exc), "requestId": correlation_id},
            ) from exc
        except Exception as exc:
            log.exception("Liveness check failed", extra={"requestId": correlation_id})
            raise HTTPException(
                status_code=500,
                detail={"code": "processing_failed", "message": "Liveness check failed.", "requestId": correlation_id},
            ) from exc
        finally:
            image.file.close()

    if cfg.ui_enabled:
        def _is_ui_authenticated(request: Request) -> bool:
            return verify_session_token(request.cookies.get(UI_SESSION_COOKIE), cfg.ui_password)

        @application.get("/", response_class=HTMLResponse, include_in_schema=False)
        @application.get("/ui", response_class=HTMLResponse, include_in_schema=False)
        def ui_index():
            return HTMLResponse(content=render_ui_html())

        @application.get("/ui/api/session", include_in_schema=False)
        def ui_session(request: Request):
            return {"authenticated": _is_ui_authenticated(request)}

        @application.post("/ui/api/login", include_in_schema=False)
        def ui_login(body: _UiLoginRequest):
            if not cfg.ui_password or not hmac.compare_digest(
                body.password.encode("utf-8"), cfg.ui_password.encode("utf-8")
            ):
                raise HTTPException(status_code=401, detail="Invalid password.")
            token = create_session_token(cfg.ui_password)
            response = JSONResponse({"authenticated": True})
            response.set_cookie(
                key=UI_SESSION_COOKIE,
                value=token,
                max_age=UI_SESSION_TTL_SECONDS,
                httponly=True,
                samesite="lax",
                path="/",
            )
            return response

        @application.post("/ui/api/logout", include_in_schema=False)
        def ui_logout():
            response = JSONResponse({"authenticated": False})
            response.delete_cookie(key=UI_SESSION_COOKIE, path="/")
            return response

        @application.get("/ui/api/overview", include_in_schema=False)
        def ui_overview(request: Request):
            if not _is_ui_authenticated(request):
                raise HTTPException(status_code=401, detail="Authentication required.")
            proc = getattr(request.app.state, "processor", None)
            ready = proc is not None
            return {
                "status": "ready" if ready else "unavailable",
                "livenessEnabled": bool(getattr(proc, "liveness_enabled", False)) if ready else False,
                "modelInfo": proc.model_info if ready and hasattr(proc, "model_info") else None,
                "config": cfg.to_safe_dict(),
                "statistics": metrics.snapshot(),
                "system": {
                    "service": application.title,
                    "version": application.version,
                    "pid": os.getpid(),
                    "pythonVersion": platform.python_version(),
                    "platform": platform.system(),
                },
            }

    return application


app = create_app()
