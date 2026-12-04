from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime, timezone

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class JsonLogFormatter(logging.Formatter):
    """Structured single-line JSON log formatter that never dumps raw image payloads."""

    _STANDARD_ATTRS = frozenset(
        {
            "name",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "taskName",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(json_enabled: bool = True, level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        root.addHandler(handler)
    root.setLevel(level)
    if json_enabled:
        formatter = JsonLogFormatter()
        for handler in root.handlers:
            handler.setFormatter(formatter)


class MetricsRegistry:
    """Isolated Prometheus metrics registry per FastAPI app instance."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.requests_total = Counter(
            "face_processor_requests_total",
            "Total HTTP requests handled by FaceProcessor.",
            labelnames=("endpoint", "status"),
            registry=self.registry,
        )
        self.request_duration_seconds = Histogram(
            "face_processor_request_duration_seconds",
            "End-to-end HTTP request latency in seconds.",
            labelnames=("endpoint",),
            buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
            registry=self.registry,
        )
        self.faces_detected_total = Counter(
            "face_processor_faces_detected_total",
            "Total number of faces detected across requests.",
            labelnames=("endpoint",),
            registry=self.registry,
        )
        self.inflight_requests = Gauge(
            "face_processor_inflight_requests",
            "Current number of active in-flight processing requests.",
            registry=self.registry,
        )
        self.rate_limited_total = Counter(
            "face_processor_rate_limited_total",
            "Total requests rejected due to per-client rate limiting.",
            labelnames=("client",),
            registry=self.registry,
        )

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


class RateLimiter:
    """Thread-safe per-client token bucket rate limiter (requests per minute)."""

    def __init__(self, rpm: int) -> None:
        self.rpm = int(rpm)
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    @property
    def enabled(self) -> bool:
        return self.rpm > 0

    def allow(self, client_id: str) -> tuple[bool, float]:
        if not self.enabled:
            return True, 0.0
        now = time.monotonic()
        capacity = float(self.rpm)
        refill_per_sec = capacity / 60.0
        with self._lock:
            tokens, last_ts = self._buckets.get(client_id, (capacity, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(capacity, tokens + elapsed * refill_per_sec)
            if tokens >= 1.0:
                self._buckets[client_id] = (tokens - 1.0, now)
                return True, 0.0
            self._buckets[client_id] = (tokens, now)
            wait_seconds = (1.0 - tokens) / refill_per_sec
            return False, max(1.0, float(math.ceil(wait_seconds)))
