from __future__ import annotations

import base64
import io
import math
import unittest
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from EazyFaceExtractor.app import EXTRACT_PATH, create_app
from EazyFaceExtractor.image_processor import EMBEDDING_DIM, MODEL_NAME, ImageProcessor

TEST_API_KEY = "test-extractor-key"


def _make_jpeg_bytes(width: int = 200, height: int = 160, color: tuple[int, int, int] = (120, 160, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_fake_face(bbox=(30.0, 20.0, 110.0, 120.0), det_score=0.95):
    embedding = np.arange(1, EMBEDDING_DIM + 1, dtype=np.float32)
    return SimpleNamespace(
        bbox=np.array(bbox, dtype=np.float32),
        det_score=det_score,
        kps=None,
        embedding=embedding,
    )


class StubAnalyser:
    def __init__(self, faces=None):
        self.faces = faces if faces is not None else [_make_fake_face()]

    def get(self, _bgr):
        return self.faces


class ExtractFacesEndpointTests(unittest.TestCase):
    def _build_client(self, *, faces=None, api_key=TEST_API_KEY, max_upload_bytes=None, max_pixels=40_000_000, max_faces=100):
        processor = ImageProcessor(StubAnalyser(faces), max_pixels=max_pixels, max_faces=max_faces)
        return self.enterContext(
            TestClient(create_app(processor, max_upload_bytes=max_upload_bytes, api_key=api_key))
        )

    def test_upload_image_extracts_face_crop_annotation_and_normalized_embedding(self):
        client = self._build_client()
        response = client.post(
            EXTRACT_PATH,
            headers={"X-API-Key": TEST_API_KEY},
            files={"image": ("portrait.jpg", _make_jpeg_bytes(200, 160), "image/jpeg")},
            data={"requestId": "req-upload-1"},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["requestId"], "req-upload-1")
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["sourceImage"], {"width": 200, "height": 160})
        self.assertEqual(body["coordinateSystem"], "pixels-top-left")
        self.assertEqual(body["detectionType"], "face")

        annotated = Image.open(io.BytesIO(base64.b64decode(body["annotatedImage"]["base64"])))
        self.assertEqual(annotated.size, (200, 160))

        self.assertEqual(len(body["persons"]), 1)
        person = body["persons"][0]
        self.assertEqual(person["id"], "person-1")
        self.assertAlmostEqual(person["confidence"], 0.95, places=4)
        self.assertEqual(person["boundingBox"], {"x": 30, "y": 20, "width": 80, "height": 100})

        crop = Image.open(io.BytesIO(base64.b64decode(person["photo"]["base64"])))
        self.assertEqual(crop.size, (112, 112))

        encoding = person["encoding"]
        self.assertEqual(encoding["model"], MODEL_NAME)
        self.assertEqual(encoding["dimensions"], EMBEDDING_DIM)
        self.assertTrue(encoding["normalized"])
        self.assertEqual(len(encoding["values"]), EMBEDDING_DIM)
        self.assertAlmostEqual(math.hypot(*encoding["values"]), 1.0, places=5)

    def test_generates_request_id_when_omitted(self):
        client = self._build_client(faces=[], api_key="")
        response = client.post(
            EXTRACT_PATH,
            files={"image": ("empty_scene.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(len(body["requestId"]) >= 32)
        self.assertEqual(body["persons"], [])

    def test_rejects_empty_and_corrupt_images_with_400(self):
        client = self._build_client(api_key="")
        empty_resp = client.post(EXTRACT_PATH, files={"image": ("empty.jpg", b"", "image/jpeg")})
        self.assertEqual(empty_resp.status_code, 400)
        self.assertEqual(empty_resp.json()["detail"]["code"], "invalid_image")

        corrupt_resp = client.post(EXTRACT_PATH, files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")})
        self.assertEqual(corrupt_resp.status_code, 400)
        self.assertEqual(corrupt_resp.json()["detail"]["code"], "invalid_image")

    def test_enforces_upload_pixel_and_face_limits_with_413(self):
        small_upload_client = self._build_client(api_key="", max_upload_bytes=100)
        r_size = small_upload_client.post(
            EXTRACT_PATH, files={"image": ("big.jpg", _make_jpeg_bytes(200, 200), "image/jpeg")}
        )
        self.assertEqual(r_size.status_code, 413)

        small_pixel_client = self._build_client(api_key="", max_pixels=100)
        r_pixels = small_pixel_client.post(
            EXTRACT_PATH, files={"image": ("wide.jpg", _make_jpeg_bytes(50, 50), "image/jpeg")}
        )
        self.assertEqual(r_pixels.status_code, 413)
        self.assertEqual(r_pixels.json()["detail"]["code"], "processing_limit")

        few_faces_client = self._build_client(api_key="", faces=[_make_fake_face(), _make_fake_face()], max_faces=1)
        r_faces = few_faces_client.post(
            EXTRACT_PATH, files={"image": ("crowd.jpg", _make_jpeg_bytes(), "image/jpeg")}
        )
        self.assertEqual(r_faces.status_code, 413)
        self.assertEqual(r_faces.json()["detail"]["code"], "processing_limit")

    def test_api_key_authentication(self):
        client = self._build_client(api_key=TEST_API_KEY)
        missing = client.post(EXTRACT_PATH, files={"image": ("a.jpg", _make_jpeg_bytes(), "image/jpeg")})
        self.assertEqual(missing.status_code, 401)

        wrong = client.post(
            EXTRACT_PATH,
            headers={"X-API-Key": "wrong-key"},
            files={"image": ("a.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        self.assertEqual(wrong.status_code, 401)

    def test_health_and_openapi_only_expose_extract_endpoint(self):
        client = self._build_client(api_key=TEST_API_KEY)
        self.assertEqual(client.get("/health").json(), {"status": "ready"})
        self.assertEqual(client.get("/health/ready").json(), {"status": "ready", "processor": "ready"})
        self.assertEqual(client.get("/docs").status_code, 200)
        self.assertEqual(client.get("/redoc").status_code, 200)

        spec = client.get("/openapi.json").json()
        self.assertEqual(set(spec["paths"].keys()), {EXTRACT_PATH, "/health", "/health/ready"})


if __name__ == "__main__":
    unittest.main()

