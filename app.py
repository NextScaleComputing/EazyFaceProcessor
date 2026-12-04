from __future__ import annotations

import hmac
import logging
import os
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from .image_processor import ImageProcessor, InvalidImage, ProcessingLimit
from .schemas import HealthResult, ProcessingResult, ReadinessResult

log = logging.getLogger(__name__)

EXTRACT_PATH = "/api/v1/image/faces/extract"
_MULTIPART_OVERHEAD_BYTES = 65_536


def _resolve_upload_limit(max_upload_bytes: int | None) -> int:
    limit = (
        max_upload_bytes
        if max_upload_bytes is not None
        else int(os.getenv("EXTRACTOR_MAX_UPLOAD_BYTES") or os.getenv("PROCESSOR_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
    )
    if limit <= 0:
        raise ValueError("Upload limit must be positive.")
    return limit


def _resolve_api_key(api_key: str | None) -> str:
    if api_key is not None:
        return api_key
    return os.getenv("FACE_EXTRACTOR_API_KEY") or os.getenv("PROCESSOR_API_KEY", "")


def _load_default_processor() -> ImageProcessor:
    max_pixels = int(os.getenv("EXTRACTOR_MAX_PIXELS") or os.getenv("PROCESSOR_MAX_PIXELS", "40000000"))
    max_faces = int(os.getenv("EXTRACTOR_MAX_FACES") or os.getenv("PROCESSOR_MAX_FACES", "100"))
    if max_pixels <= 0 or max_faces <= 0:
        raise ValueError("Pixel and face limits must be positive.")
    ctx_id = int(os.getenv("EXTRACTOR_CTX_ID") or os.getenv("PROCESSOR_CTX_ID", "-1"))
    return ImageProcessor.load(ctx_id=ctx_id, max_pixels=max_pixels, max_faces=max_faces)


def _validate_request(request: Request, secret: str, upload_limit: int) -> JSONResponse | None:
    if request.url.path != EXTRACT_PATH:
        return None
    supplied_key = request.headers.get("X-API-Key", "")
    if secret and not hmac.compare_digest(supplied_key.encode(), secret.encode()):
        return JSONResponse(status_code=401, content={"detail": "Invalid API key."})
    return _validate_content_length(request.headers.get("content-length"), upload_limit)


def _validate_content_length(length: str | None, upload_limit: int) -> JSONResponse | None:
    if length is None:
        return None
    try:
        size = int(length)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
    if size < 0:
        return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
    if size > upload_limit + _MULTIPART_OVERHEAD_BYTES:
        return JSONResponse(status_code=413, content={"detail": "Upload exceeds the size limit."})
    return None


def _read_upload_bytes(image: UploadFile, upload_limit: int) -> bytes:
    data = image.file.read(upload_limit + 1)
    if not data:
        raise InvalidImage("The image upload is empty.")
    if len(data) > upload_limit:
        raise ProcessingLimit("Upload exceeds the size limit.")
    return data


def create_app(processor=None, *, max_upload_bytes: int | None = None, api_key: str | None = None) -> FastAPI:
    upload_limit = _resolve_upload_limit(max_upload_bytes)
    secret = _resolve_api_key(api_key)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.processor = processor if processor is not None else _load_default_processor()
        try:
            yield
        finally:
            application.state.processor = None

    application = FastAPI(
        title="EazyFaceExtractor",
        version="1.0.0",
        lifespan=lifespan,
        description=(
            "Stateless microservice for detecting faces in an uploaded image and returning "
            "bounding boxes, aligned face crops, annotated image, and 512-dimensional ArcFace embeddings. "
            "Images are processed in memory and never persisted."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    api_key_header = APIKeyHeader(name="X-API-Key", scheme_name="ExtractorApiKey", auto_error=False)
    protected = [Depends(api_key_header)] if secret else []

    @application.middleware("http")
    async def check_request(request: Request, call_next):
        rejection = _validate_request(request, secret, upload_limit)
        return rejection if rejection is not None else await call_next(request)

    @application.get("/health", response_model=HealthResult, tags=["Monitoring"], summary="Liveness probe")
    def health():
        return {"status": "ready"}

    @application.get(
        "/health/ready",
        response_model=ReadinessResult,
        tags=["Monitoring"],
        summary="Readiness probe",
        responses={503: {"model": ReadinessResult}},
    )
    def readiness(request: Request):
        ready = getattr(request.app.state, "processor", None) is not None
        status = "ready" if ready else "unavailable"
        return JSONResponse(status_code=200 if ready else 503, content={"status": status, "processor": status})

    @application.post(
        EXTRACT_PATH,
        response_model=ProcessingResult,
        tags=["Faces"],
        summary="Extract faces from an uploaded image",
        dependencies=protected,
        responses={
            400: {"description": "Invalid or empty image."},
            401: {"description": "Missing or invalid X-API-Key."},
            413: {"description": "Upload, pixel, or face limit exceeded."},
            500: {"description": "Image processing failed."},
        },
    )
    def extract_faces(
        request: Request,
        image: UploadFile = File(..., description="Image file to scan for faces (JPEG, PNG, WEBP, HEIC)."),
        requestId: str = Form(default="", max_length=128, description="Optional correlation ID."),
    ):
        """Detect faces and return aligned 112x112 crops, bounding boxes, an annotated image,
        and L2-normalized 512-dimensional ArcFace embeddings.
        """
        correlation_id = requestId or str(uuid.uuid4())
        try:
            data = _read_upload_bytes(image, upload_limit)
            return request.app.state.processor.process(data, correlation_id)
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
            log.exception("Image processing failed; requestId=%s", correlation_id)
            raise HTTPException(
                status_code=500,
                detail={"code": "processing_failed", "message": "Image processing failed.", "requestId": correlation_id},
            ) from exc
        finally:
            image.file.close()

    return application


app = create_app()

