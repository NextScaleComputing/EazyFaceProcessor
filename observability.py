from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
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
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._total_requests = 0
        self._total_errors = 0
        self._total_faces = 0
        self._total_rate_limited = 0
        self._total_duration_ms = 0.0
        self._max_duration_ms = 0.0
        self._inflight = 0
        self._endpoints: dict[str, dict] = {}
        self._recent: deque[dict] = deque(maxlen=50)

    def set_inflight_delta(self, delta: int) -> None:
        if delta > 0:
            self.inflight_requests.inc(delta)
        elif delta < 0:
            self.inflight_requests.dec(-delta)
        with self._lock:
            self._inflight = max(0, self._inflight + delta)

    def record_faces(self, endpoint: str, count: int) -> None:
        self.faces_detected_total.labels(endpoint=endpoint).inc(count)
        if count <= 0:
            return
        with self._lock:
            self._total_faces += count
            ep = self._endpoints.setdefault(
                endpoint,
                {
                    "endpoint": endpoint,
                    "requests": 0,
                    "status2xx": 0,
                    "status4xx": 0,
                    "status5xx": 0,
                    "facesDetected": 0,
                    "totalDurationMs": 0.0,
                    "maxDurationMs": 0.0,
                },
            )
            ep["facesDetected"] += count

    def record_rate_limited(self, client: str) -> None:
        self.rate_limited_total.labels(client=client).inc()
        with self._lock:
            self._total_rate_limited += 1

    def record_request(
        self,
        *,
        method: str,
        endpoint: str,
        status_code: int,
        duration_sec: float,
        request_id: str,
        client_key_id: str,
        track_in_dashboard: bool = True,
    ) -> None:
        self.requests_total.labels(endpoint=endpoint, status=str(status_code)).inc()
        self.request_duration_seconds.labels(endpoint=endpoint).observe(duration_sec)
        if not track_in_dashboard:
            return
        duration_ms = round(duration_sec * 1000.0, 2)
        with self._lock:
            self._total_requests += 1
            if status_code >= 400:
                self._total_errors += 1
            self._total_duration_ms += duration_ms
            if duration_ms > self._max_duration_ms:
                self._max_duration_ms = duration_ms
            ep = self._endpoints.setdefault(
                endpoint,
                {
                    "endpoint": endpoint,
                    "requests": 0,
                    "status2xx": 0,
                    "status4xx": 0,
                    "status5xx": 0,
                    "facesDetected": 0,
                    "totalDurationMs": 0.0,
                    "maxDurationMs": 0.0,
                },
            )
            ep["requests"] += 1
            if 200 <= status_code < 300:
                ep["status2xx"] += 1
            elif 400 <= status_code < 500:
                ep["status4xx"] += 1
            elif status_code >= 500:
                ep["status5xx"] += 1
            ep["totalDurationMs"] += duration_ms
            if duration_ms > ep["maxDurationMs"]:
                ep["maxDurationMs"] = duration_ms
            self._recent.appendleft(
                {
                    "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                    "method": method,
                    "endpoint": endpoint,
                    "statusCode": status_code,
                    "durationMs": duration_ms,
                    "clientKeyId": client_key_id,
                    "requestId": request_id,
                }
            )

    def snapshot(self) -> dict:
        with self._lock:
            uptime_seconds = max(0.0, time.time() - self._started_at)
            avg_ms = (
                round(self._total_duration_ms / self._total_requests, 2)
                if self._total_requests > 0
                else 0.0
            )
            error_rate = (
                round((self._total_errors / self._total_requests) * 100.0, 2)
                if self._total_requests > 0
                else 0.0
            )
            endpoints = []
            for ep in sorted(self._endpoints.values(), key=lambda x: x["requests"], reverse=True):
                ep_avg = (
                    round(ep["totalDurationMs"] / ep["requests"], 2)
                    if ep["requests"] > 0
                    else 0.0
                )
                endpoints.append(
                    {
                        "endpoint": ep["endpoint"],
                        "requests": ep["requests"],
                        "status2xx": ep["status2xx"],
                        "status4xx": ep["status4xx"],
                        "status5xx": ep["status5xx"],
                        "facesDetected": ep["facesDetected"],
                        "avgDurationMs": ep_avg,
                        "maxDurationMs": round(ep["maxDurationMs"], 2),
                    }
                )
            return {
                "uptimeSeconds": round(uptime_seconds, 1),
                "startedAt": datetime.fromtimestamp(self._started_at, tz=timezone.utc).isoformat(),
                "totalRequests": self._total_requests,
                "totalErrors": self._total_errors,
                "errorRatePercent": error_rate,
                "totalFacesDetected": self._total_faces,
                "inflightRequests": self._inflight,
                "rateLimitedTotal": self._total_rate_limited,
                "avgDurationMs": avg_ms,
                "maxDurationMs": round(self._max_duration_ms, 2),
                "endpoints": endpoints,
                "recentRequests": list(self._recent),
            }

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
