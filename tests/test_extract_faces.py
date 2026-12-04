from __future__ import annotations

import base64
import io
import math
import unittest
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import (
    BATCH_EXTRACT_PATH,
    COMPARE_EMBEDDINGS_PATH,
    COMPARE_PATH,
    EXTRACT_PATH,
    LIVENESS_PATH,
    METRICS_PATH,
    REDACT_PATH,
    create_app,
)
from image_processor import EMBEDDING_DIM, MODEL_NAME, ImageProcessor

TEST_API_KEY = "test-extractor-key"


def _make_jpeg_bytes(width: int = 200, height: int = 160, color: tuple[int, int, int] = (120, 160, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_fake_face(
    bbox=(30.0, 20.0, 110.0, 120.0),
    det_score=0.95,
    embedding=None,
    kps=None,
    age=None,
    gender=None,
    pose=None,
):
    emb = (
        np.asarray(embedding, dtype=np.float32)
        if embedding is not None
        else np.arange(1, EMBEDDING_DIM + 1, dtype=np.float32)
    )
    return SimpleNamespace(
        bbox=np.array(bbox, dtype=np.float32),
        det_score=det_score,
        kps=np.array(kps, dtype=np.float32) if kps is not None else None,
        embedding=emb,
        age=age,
        gender=gender,
        pose=np.array(pose, dtype=np.float32) if pose is not None else None,
    )


class StubAnalyser:
    def __init__(self, faces=None):
        self.faces = faces if faces is not None else [_make_fake_face()]

    def get(self, _bgr):
        return self.faces


class ExtractFacesEndpointTests(unittest.TestCase):
    def _build_client(
        self,
        *,
        faces=None,
        api_key=TEST_API_KEY,
        max_upload_bytes=None,
        max_pixels=40_000_000,
        max_faces=100,
    ):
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
        self.assertEqual(body["modelInfo"]["pack"], "buffalo_l")
        self.assertEqual(body["modelInfo"]["embeddingDim"], EMBEDDING_DIM)
        self.assertEqual(len(body["modelInfo"]["fingerprint"]), 12)
        self.assertGreaterEqual(body["processingTimeMs"], 0.0)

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

    def test_selective_outputs_and_optional_metadata(self):
        kps = [[50, 50], [90, 50], [70, 70], [55, 95], [85, 95]]
        face = _make_fake_face(kps=kps, age=29, gender=1, pose=[2.0, -5.0, 1.0])
        client = self._build_client(faces=[face], api_key="")
        response = client.post(
            EXTRACT_PATH,
            files={"image": ("portrait.jpg", _make_jpeg_bytes(200, 160), "image/jpeg")},
            data={
                "includeAnnotatedImage": "false",
                "includeFacePhotos": "false",
                "includeEmbeddings": "false",
                "includeLandmarks": "true",
                "includeQuality": "true",
                "includeAttributes": "true",
            },
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIsNone(body["annotatedImage"])
        person = body["persons"][0]
        self.assertIsNone(person["photo"])
        self.assertIsNone(person["encoding"])
        self.assertEqual(len(person["landmarks"]), 5)
        self.assertEqual(person["landmarks"][0]["name"], "left_eye")
        self.assertIsNotNone(person["quality"])
        self.assertIn("overallScore", person["quality"])
        self.assertEqual(person["attributes"]["age"], 29)
        self.assertEqual(person["attributes"]["gender"], "male")
        self.assertEqual(person["attributes"]["pose"]["source"], "3d_landmarks")

    def test_filtering_sorting_and_max_faces(self):
        faces = [
            _make_fake_face(bbox=(10, 10, 30, 30), det_score=0.40),   # 20x20, low conf
            _make_fake_face(bbox=(40, 20, 100, 80), det_score=0.80),  # 60x60, area 3600
            _make_fake_face(bbox=(110, 20, 190, 120), det_score=0.92),  # 80x100, area 8000
        ]
        client = self._build_client(faces=faces, api_key="")
        response = client.post(
            EXTRACT_PATH,
            files={"image": ("group.jpg", _make_jpeg_bytes(200, 160), "image/jpeg")},
            data={
                "minConfidence": "0.5",
                "minFaceSize": "50",
                "sortBy": "area",
                "maxFaces": "1",
                "includeAnnotatedImage": "false",
            },
        )
        self.assertEqual(response.status_code, 200)
        persons = response.json()["persons"]
        self.assertEqual(len(persons), 1)
        self.assertEqual(persons[0]["boundingBox"]["width"], 80)
        self.assertAlmostEqual(persons[0]["confidence"], 0.92, places=3)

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

    def test_health_and_openapi_expose_all_commercial_endpoints(self):
        client = self._build_client(api_key=TEST_API_KEY)
        self.assertEqual(client.get("/health").json(), {"status": "ready"})
        ready = client.get("/health/ready").json()
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["processor"], "ready")
        self.assertEqual(ready["modelInfo"]["pack"], "buffalo_l")
        self.assertFalse(ready["livenessEnabled"])
        self.assertEqual(client.get("/docs").status_code, 200)
        self.assertEqual(client.get("/redoc").status_code, 200)

        spec = client.get("/openapi.json").json()
        expected = {
            EXTRACT_PATH,
            BATCH_EXTRACT_PATH,
            COMPARE_PATH,
            COMPARE_EMBEDDINGS_PATH,
            REDACT_PATH,
            LIVENESS_PATH,
            METRICS_PATH,
            "/health",
            "/health/ready",
        }
        self.assertEqual(set(spec["paths"].keys()), expected)


if __name__ == "__main__":
    unittest.main()
