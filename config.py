from __future__ import annotations

import os
from dataclasses import dataclass, field

ALLOWED_MODULES = frozenset(
    {"detection", "recognition", "genderage", "landmark_3d_68", "landmark_2d_106"}
)


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value is not None and value != "":
            return value
    return default


def _env_bool(*names: str, default: bool = False) -> bool:
    raw = _env(*names, default="")
    if not raw:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def parse_api_keys(
    raw_multi: str | None = None,
    single_key: str | None = None,
) -> dict[str, str]:
    """Parse API keys into a {key_id: secret} mapping.

    Supports:
    - Single key (legacy FACE_EXTRACTOR_API_KEY / PROCESSOR_API_KEY) -> {"default": key}
    - Multi-key PROCESSOR_API_KEYS as comma-separated "label:secret" or "secret" items.
    """
    keys: dict[str, str] = {}
    if raw_multi:
        for idx, token in enumerate(raw_multi.split(","), start=1):
            entry = token.strip()
            if not entry:
                continue
            if ":" in entry:
                label, secret = entry.split(":", 1)
                label = label.strip() or f"key-{idx}"
                secret = secret.strip()
            else:
                label, secret = f"key-{idx}", entry
            if secret:
                keys[label] = secret
    if not keys and single_key:
        keys["default"] = single_key
    return keys


def parse_enabled_modules(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ("detection", "recognition")
    parsed: list[str] = []
    for item in raw.split(","):
        mod = item.strip()
        if not mod:
            continue
        if mod not in ALLOWED_MODULES:
            raise ValueError(
                f"Unsupported InsightFace module '{mod}'. Allowed: {sorted(ALLOWED_MODULES)}"
            )
        if mod not in parsed:
            parsed.append(mod)
    if "detection" not in parsed:
        parsed.insert(0, "detection")
    return tuple(parsed)


@dataclass(frozen=True)
class ProcessorConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    ctx_id: int = -1
    model_pack: str = "buffalo_l"
    det_size: int = 640
    enabled_modules: tuple[str, ...] = ("detection", "recognition")
    ort_threads: int = 0
    max_upload_bytes: int = 20 * 1024 * 1024
    max_pixels: int = 40_000_000
    max_faces: int = 100
    max_batch_size: int = 10
    max_concurrency: int = 4
    request_timeout_seconds: float = 30.0
    api_keys: dict[str, str] = field(default_factory=dict)
    rate_limit_rpm: int = 0
    liveness_model_path: str = ""
    liveness_threshold: float = 0.5
    log_json: bool = True
    ui_enabled: bool = True
    ui_password: str = "P@ssw0rd@1"

    def __post_init__(self) -> None:
        if self.max_upload_bytes <= 0:
            raise ValueError("Upload limit must be positive.")
        if self.max_pixels <= 0 or self.max_faces <= 0:
            raise ValueError("Pixel and face limits must be positive.")
        if self.det_size <= 0:
            raise ValueError("det_size must be positive.")
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive.")
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive.")
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive.")
        if self.rate_limit_rpm < 0:
            raise ValueError("rate_limit_rpm cannot be negative.")
        if not 0.0 <= self.liveness_threshold <= 1.0:
            raise ValueError("liveness_threshold must be between 0.0 and 1.0.")

    @classmethod
    def from_env(
        cls,
        *,
        max_upload_bytes: int | None = None,
        api_key: str | None = None,
        api_keys: dict[str, str] | None = None,
        max_concurrency: int | None = None,
        request_timeout_seconds: float | None = None,
        max_batch_size: int | None = None,
        rate_limit_rpm: int | None = None,
        ui_password: str | None = None,
        ui_enabled: bool | None = None,
    ) -> ProcessorConfig:
        resolved_upload = (
            max_upload_bytes
            if max_upload_bytes is not None
            else int(
                _env(
                    "EXTRACTOR_MAX_UPLOAD_BYTES",
                    "PROCESSOR_MAX_UPLOAD_BYTES",
                    default=str(20 * 1024 * 1024),
                )
            )
        )
        if api_keys is not None:
            resolved_keys = dict(api_keys)
        elif api_key is not None:
            resolved_keys = {"default": api_key} if api_key else {}
        else:
            resolved_keys = parse_api_keys(
                raw_multi=_env("PROCESSOR_API_KEYS", default=""),
                single_key=_env("FACE_EXTRACTOR_API_KEY", "PROCESSOR_API_KEY", default=""),
            )

        return cls(
            host=_env("EXTRACTOR_HOST", "PROCESSOR_HOST", default="127.0.0.1"),
            port=int(_env("EXTRACTOR_PORT", "PROCESSOR_PORT", default="8000")),
            ctx_id=int(_env("EXTRACTOR_CTX_ID", "PROCESSOR_CTX_ID", default="-1")),
            model_pack=_env("PROCESSOR_MODEL_PACK", "EXTRACTOR_MODEL_PACK", default="buffalo_l"),
            det_size=int(_env("PROCESSOR_DET_SIZE", "EXTRACTOR_DET_SIZE", default="640")),
            enabled_modules=parse_enabled_modules(
                _env("PROCESSOR_ENABLED_MODULES", "EXTRACTOR_ENABLED_MODULES", default="")
            ),
            ort_threads=int(_env("PROCESSOR_ORT_THREADS", default="0")),
            max_upload_bytes=resolved_upload,
            max_pixels=int(
                _env("EXTRACTOR_MAX_PIXELS", "PROCESSOR_MAX_PIXELS", default="40000000")
            ),
            max_faces=int(_env("EXTRACTOR_MAX_FACES", "PROCESSOR_MAX_FACES", default="100")),
            max_batch_size=(
                max_batch_size
                if max_batch_size is not None
                else int(_env("PROCESSOR_MAX_BATCH_SIZE", default="10"))
            ),
            max_concurrency=(
                max_concurrency
                if max_concurrency is not None
                else int(_env("PROCESSOR_MAX_CONCURRENCY", default="4"))
            ),
            request_timeout_seconds=(
                request_timeout_seconds
                if request_timeout_seconds is not None
                else float(_env("PROCESSOR_REQUEST_TIMEOUT_SECONDS", default="30.0"))
            ),
            api_keys=resolved_keys,
            rate_limit_rpm=(
                rate_limit_rpm
                if rate_limit_rpm is not None
                else int(_env("PROCESSOR_RATE_LIMIT_RPM", default="0"))
            ),
            liveness_model_path=_env("PROCESSOR_LIVENESS_MODEL_PATH", default=""),
            liveness_threshold=float(_env("PROCESSOR_LIVENESS_THRESHOLD", default="0.5")),
            log_json=_env_bool("PROCESSOR_LOG_JSON", default=True),
            ui_enabled=(
                ui_enabled
                if ui_enabled is not None
                else _env_bool("PROCESSOR_UI_ENABLED", default=True)
            ),
            ui_password=(
                ui_password
                if ui_password is not None
                else _env("PROCESSOR_UI_PASSWORD", "UI_PASSWORD", default="P@ssw0rd@1")
            ),
        )

    def to_safe_dict(self) -> dict:
        """Return full configuration dictionary with secrets masked for UI display."""
        masked_keys: dict[str, str] = {}
        for key_id, secret in self.api_keys.items():
            if len(secret) <= 4:
                masked_keys[key_id] = "••••"
            else:
                masked_keys[key_id] = f"{secret[:2]}••••{secret[-2:]}"
        return {
            "server": {
                "host": self.host,
                "port": self.port,
                "logJson": self.log_json,
                "uiEnabled": self.ui_enabled,
            },
            "model": {
                "ctxId": self.ctx_id,
                "device": "CPU" if self.ctx_id < 0 else f"CUDA GPU {self.ctx_id}",
                "modelPack": self.model_pack,
                "detSize": self.det_size,
                "enabledModules": list(self.enabled_modules),
                "ortThreads": self.ort_threads,
                "livenessModelPath": self.liveness_model_path or None,
                "livenessThreshold": self.liveness_threshold,
            },
            "limits": {
                "maxUploadBytes": self.max_upload_bytes,
                "maxUploadMb": round(self.max_upload_bytes / (1024 * 1024), 2),
                "maxPixels": self.max_pixels,
                "maxMegapixels": round(self.max_pixels / 1_000_000, 2),
                "maxFaces": self.max_faces,
                "maxBatchSize": self.max_batch_size,
                "maxConcurrency": self.max_concurrency,
                "requestTimeoutSeconds": self.request_timeout_seconds,
                "rateLimitRpm": self.rate_limit_rpm,
            },
            "security": {
                "apiKeyAuthEnabled": bool(self.api_keys),
                "apiKeyCount": len(self.api_keys),
                "apiKeys": masked_keys,
                "uiPasswordSet": bool(self.ui_password),
                "uiUsingDefaultPassword": self.ui_password == "P@ssw0rd@1",
            },
        }
