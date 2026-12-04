from __future__ import annotations

import io
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import EXTRACT_PATH, METRICS_PATH, create_app
from config import ProcessorConfig, parse_api_keys, parse_enabled_modules
from image_processor import EMBEDDING_DIM, ImageProcessor


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), color=(110, 130, 150)).save(buf, format="JPEG")
    return buf.getvalue()


class FastStubAnalyser:
    def get(self, _bgr):
        return [
            SimpleNamespace(
                bbox=np.array([20.0, 20.0, 80.0, 80.0], dtype=np.float32),
                det_score=0.9,
                kps=None,
                embedding=np.ones(EMBEDDING_DIM, dtype=np.float32),
            )
        ]


class SlowStubAnalyser:
    def __init__(self, delay_sec: float = 0.4):
        self.delay_sec = delay_sec
        self.started = threading.Event()

    def get(self, _bgr):
        self.started.set()
        time.sleep(self.delay_sec)
        return []


class ProductionHardeningTests(unittest.TestCase):
    def test_config_parsing_and_validation(self):
        keys = parse_api_keys("tenantA:secA, tenantB:secB, bareSecret")
        self.assertEqual(keys, {"tenantA": "secA", "tenantB": "secB", "key-3": "bareSecret"})

        mods = parse_enabled_modules("recognition,genderage")
        self.assertEqual(mods, ("detection", "recognition", "genderage"))

        with self.assertRaises(ValueError):
            parse_enabled_modules("detection,unknown_mod")

        with self.assertRaises(ValueError):
            ProcessorConfig(max_concurrency=0)

    def test_multi_key_auth_and_per_key_rate_limiting(self):
        processor = ImageProcessor(FastStubAnalyser())
        app = create_app(
            processor,
            api_keys={"tenantA": "secret-a", "tenantB": "secret-b"},
            rate_limit_rpm=2,
        )
        img = _make_jpeg_bytes()
        with TestClient(app) as client:
            for _ in range(2):
                r = client.post(
                    EXTRACT_PATH,
                    headers={"X-API-Key": "secret-a"},
                    files={"image": ("a.jpg", img, "image/jpeg")},
                    data={"includeAnnotatedImage": "false"},
                )
                self.assertEqual(r.status_code, 200)
                self.assertIn("x-request-id", r.headers)

            # 3rd request for tenantA hits rate limit
            r3 = client.post(
                EXTRACT_PATH,
                headers={"X-API-Key": "secret-a"},
                files={"image": ("a.jpg", img, "image/jpeg")},
            )
            self.assertEqual(r3.status_code, 429)
            self.assertIn("retry-after", r3.headers)

            # tenantB still has its own independent quota
            rb = client.post(
                EXTRACT_PATH,
                headers={"X-API-Key": "secret-b"},
                files={"image": ("b.jpg", img, "image/jpeg")},
                data={"includeAnnotatedImage": "false"},
            )
            self.assertEqual(rb.status_code, 200)

            # Metrics should reflect requests, faces, and rate limits
            metrics_resp = client.get(METRICS_PATH)
            self.assertEqual(metrics_resp.status_code, 200)
            text = metrics_resp.text
            self.assertIn("face_processor_requests_total", text)
            self.assertIn("face_processor_faces_detected_total", text)
            self.assertIn("face_processor_rate_limited_total", text)

    def test_request_timeout_returns_504(self):
        processor = ImageProcessor(SlowStubAnalyser(delay_sec=0.3))
        app = create_app(processor, api_key="", request_timeout_seconds=0.05)
        with TestClient(app) as client:
            resp = client.post(
                EXTRACT_PATH,
                files={"image": ("slow.jpg", _make_jpeg_bytes(), "image/jpeg")},
            )
            self.assertEqual(resp.status_code, 504)
            self.assertEqual(resp.json()["detail"]["code"], "request_timeout")

    def test_concurrency_backpressure_returns_503(self):
        slow = SlowStubAnalyser(delay_sec=0.3)
        processor = ImageProcessor(slow)
        app = create_app(processor, api_key="", max_concurrency=1, request_timeout_seconds=5.0)
        img = _make_jpeg_bytes()

        with TestClient(app) as client:
            results: list[int] = []

            def _worker():
                r = client.post(EXTRACT_PATH, files={"image": ("1.jpg", img, "image/jpeg")})
                results.append(r.status_code)

            t = threading.Thread(target=_worker)
            t.start()
            self.assertTrue(slow.started.wait(timeout=2.0))

            busy = client.post(EXTRACT_PATH, files={"image": ("2.jpg", img, "image/jpeg")})
            self.assertEqual(busy.status_code, 503)
            self.assertEqual(busy.json()["detail"]["code"], "server_busy")
            t.join(timeout=3.0)
            self.assertEqual(results, [200])


if __name__ == "__main__":
    unittest.main()
