from __future__ import annotations

import io
import unittest
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import BATCH_EXTRACT_PATH, COMPARE_EMBEDDINGS_PATH, COMPARE_PATH, create_app
from image_processor import EMBEDDING_DIM, ImageProcessor


def _make_jpeg_bytes(width: int = 160, height: int = 160, color=(100, 140, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


class SequentialStubAnalyser:
    """Returns a sequence of face lists on successive calls to get()."""

    def __init__(self, responses: list[list]):
        self._responses = list(responses)
        self._idx = 0

    def get(self, _bgr):
        res = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return res


def _face(vec: np.ndarray, bbox=(20.0, 20.0, 100.0, 100.0), score=0.95):
    return SimpleNamespace(
        bbox=np.array(bbox, dtype=np.float32),
        det_score=score,
        kps=None,
        embedding=vec,
    )


class CompareAndBatchTests(unittest.TestCase):
    def test_compare_images_match_and_mismatch(self):
        v1 = _unit_vec(1)
        v2 = -v1
        analyser = SequentialStubAnalyser([[_face(v1)], [_face(v1)], [_face(v1)], [_face(v2)]])
        processor = ImageProcessor(analyser)
        with TestClient(create_app(processor, api_key="")) as client:
            same = client.post(
                COMPARE_PATH,
                files={
                    "sourceImage": ("a.jpg", _make_jpeg_bytes(), "image/jpeg"),
                    "targetImage": ("b.jpg", _make_jpeg_bytes(), "image/jpeg"),
                },
                data={"threshold": "0.5"},
            )
            self.assertEqual(same.status_code, 200)
            body = same.json()
            self.assertTrue(body["matched"])
            self.assertAlmostEqual(body["similarity"], 1.0, places=5)
            self.assertEqual(len(body["matches"]), 1)

            diff = client.post(
                COMPARE_PATH,
                files={
                    "sourceImage": ("a.jpg", _make_jpeg_bytes(), "image/jpeg"),
                    "targetImage": ("c.jpg", _make_jpeg_bytes(), "image/jpeg"),
                },
                data={"threshold": "0.5"},
            )
            self.assertEqual(diff.status_code, 200)
            body_diff = diff.json()
            self.assertFalse(body_diff["matched"])
            self.assertAlmostEqual(body_diff["similarity"], -1.0, places=5)

    def test_compare_embeddings_one_to_many(self):
        v_src = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        v_src[0] = 1.0
        v_orth = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        v_orth[1] = 1.0
        v_same = v_src * 3.5  # unnormalized, should normalize cleanly

        processor = ImageProcessor(SequentialStubAnalyser([[]]))
        with TestClient(create_app(processor, api_key="")) as client:
            resp = client.post(
                COMPARE_EMBEDDINGS_PATH,
                json={
                    "source": v_src.tolist(),
                    "targets": [v_orth.tolist(), v_same.tolist()],
                    "threshold": 0.4,
                    "requestId": "emb-1",
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["requestId"], "emb-1")
            self.assertTrue(body["matched"])
            self.assertEqual(body["bestMatchIndex"], 1)
            self.assertAlmostEqual(body["bestSimilarity"], 1.0, places=5)
            self.assertFalse(body["results"][0]["matched"])
            self.assertTrue(body["results"][1]["matched"])

    def test_batch_extract_partial_failure_and_batch_limit(self):
        v1 = _unit_vec(7)
        processor = ImageProcessor(SequentialStubAnalyser([[_face(v1)]]))
        with TestClient(create_app(processor, api_key="", max_batch_size=2)) as client:
            resp = client.post(
                BATCH_EXTRACT_PATH,
                files=[
                    ("images", ("good.jpg", _make_jpeg_bytes(), "image/jpeg")),
                    ("images", ("corrupt.jpg", b"not-an-image", "image/jpeg")),
                ],
                data={"requestId": "batch-1"},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "partial")
            self.assertEqual(body["total"], 2)
            self.assertEqual(body["succeeded"], 1)
            self.assertEqual(body["failed"], 1)
            self.assertEqual(body["items"][0]["status"], "completed")
            self.assertEqual(len(body["items"][0]["result"]["persons"]), 1)
            self.assertEqual(body["items"][1]["status"], "failed")
            self.assertEqual(body["items"][1]["error"]["code"], "invalid_image")

            too_many = client.post(
                BATCH_EXTRACT_PATH,
                files=[
                    ("images", ("1.jpg", _make_jpeg_bytes(), "image/jpeg")),
                    ("images", ("2.jpg", _make_jpeg_bytes(), "image/jpeg")),
                    ("images", ("3.jpg", _make_jpeg_bytes(), "image/jpeg")),
                ],
            )
            self.assertEqual(too_many.status_code, 413)
            self.assertEqual(too_many.json()["detail"]["code"], "batch_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
