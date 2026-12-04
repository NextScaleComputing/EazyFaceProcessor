from __future__ import annotations

import base64
import io
import unittest
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import EXTRACT_PATH, LIVENESS_PATH, REDACT_PATH, create_app
from image_processor import EMBEDDING_DIM, ImageProcessor


def _make_textured_png_bytes(width: int = 160, height: int = 160) -> bytes:
    arr = np.full((height, width, 3), 200, dtype=np.uint8)
    # Put high-contrast stripes inside the face region (40..120, 40..120)
    arr[40:120:4, 40:120] = (20, 40, 220)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class StubAnalyser:
    def get(self, _bgr):
        return [
            SimpleNamespace(
                bbox=np.array([40.0, 40.0, 120.0, 120.0], dtype=np.float32),
                det_score=0.98,
                kps=None,
                embedding=np.ones(EMBEDDING_DIM, dtype=np.float32),
            )
        ]


class StubLivenessDetector:
    model_name = "stub-pad-v1.onnx"
    threshold = 0.5

    def __init__(self, score: float = 0.92):
        self.score = score

    def predict(self, _bgr, _box):
        return {
            "isLive": self.score >= self.threshold,
            "score": self.score,
            "threshold": self.threshold,
            "model": self.model_name,
        }


class RedactAndLivenessTests(unittest.TestCase):
    def test_redact_methods_modify_face_and_preserve_background(self):
        raw_png = _make_textured_png_bytes()
        orig = np.array(Image.open(io.BytesIO(raw_png)))
        processor = ImageProcessor(StubAnalyser())

        with TestClient(create_app(processor, api_key="")) as client:
            for method in ("blur", "pixelate", "solid"):
                resp = client.post(
                    REDACT_PATH,
                    files={"image": ("face.png", raw_png, "image/png")},
                    data={"method": method, "padding": "0.0", "outputFormat": "png", "responseFormat": "json"},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["method"], method)
                self.assertEqual(body["redactedFaceCount"], 1)
                redacted = np.array(
                    Image.open(io.BytesIO(base64.b64decode(body["redactedImage"]["base64"])))
                )
                self.assertEqual(redacted.shape, orig.shape)
                # Background corner pixel (5, 5) must remain untouched
                self.assertTrue(np.array_equal(redacted[5, 5], orig[5, 5]))
                # Face region must be modified
                self.assertFalse(np.array_equal(redacted[40:120, 40:120], orig[40:120, 40:120]))

            raw_resp = client.post(
                REDACT_PATH,
                files={"image": ("face.png", raw_png, "image/png")},
                data={"method": "solid", "outputFormat": "png", "responseFormat": "image"},
            )
            self.assertEqual(raw_resp.status_code, 200)
            self.assertEqual(raw_resp.headers["content-type"], "image/png")
            self.assertEqual(raw_resp.headers["x-redacted-face-count"], "1")

    def test_liveness_returns_501_when_unconfigured_and_200_when_configured(self):
        raw_png = _make_textured_png_bytes()
        unconfigured = ImageProcessor(StubAnalyser())
        with TestClient(create_app(unconfigured, api_key="")) as client:
            resp = client.post(LIVENESS_PATH, files={"image": ("face.png", raw_png, "image/png")})
            self.assertEqual(resp.status_code, 501)
            self.assertEqual(resp.json()["detail"]["code"], "liveness_not_configured")

        configured = ImageProcessor(StubAnalyser(), liveness_detector=StubLivenessDetector(score=0.91))
        with TestClient(create_app(configured, api_key="")) as client:
            ready = client.get("/health/ready").json()
            self.assertTrue(ready["livenessEnabled"])

            resp = client.post(LIVENESS_PATH, files={"image": ("face.png", raw_png, "image/png")})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(len(body["faces"]), 1)
            self.assertTrue(body["faces"][0]["liveness"]["isLive"])
            self.assertAlmostEqual(body["faces"][0]["liveness"]["score"], 0.91, places=3)

            ext = client.post(
                EXTRACT_PATH,
                files={"image": ("face.png", raw_png, "image/png")},
                data={"includeLiveness": "true", "includeAnnotatedImage": "false"},
            )
            self.assertEqual(ext.status_code, 200)
            self.assertTrue(ext.json()["persons"][0]["liveness"]["isLive"])


if __name__ == "__main__":
    unittest.main()
