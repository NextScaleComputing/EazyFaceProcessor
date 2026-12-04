from __future__ import annotations

import base64
import io
import threading

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

register_heif_opener()

MODEL_NAME = "insightface/buffalo_l/ArcFace"
EMBEDDING_DIM = 512
_ARC_FACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class InvalidImage(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


class ProcessingLimit(ValueError):
    """Raised when image size, pixel count, or face count exceeds configured limits."""


class ImageProcessor:
    """Detects faces, generates aligned crops, and extracts normalized ArcFace embeddings."""

    def __init__(self, analyser, max_pixels: int = 40_000_000, max_faces: int = 100):
        self.analyser = analyser
        self.max_pixels = max_pixels
        self.max_faces = max_faces
        self._lock = threading.Lock()

    @classmethod
    def load(cls, ctx_id: int = -1, **kwargs) -> ImageProcessor:
        from insightface.app import FaceAnalysis

        providers = (
            ["CPUExecutionProvider"]
            if ctx_id < 0
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        analyser = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        analyser.prepare(ctx_id=ctx_id, det_size=(640, 640))
        return cls(analyser, **kwargs)

    def process(self, data: bytes, request_id: str) -> dict:
        bgr = self._decode_bgr(data)
        faces = self._detect_faces(bgr)
        height, width = bgr.shape[:2]
        annotated = bgr.copy()
        persons = self._build_persons(bgr, annotated, faces, width, height)
        return {
            "requestId": request_id,
            "status": "completed",
            "sourceImage": {"width": width, "height": height},
            "coordinateSystem": "pixels-top-left",
            "detectionType": "face",
            "annotatedImage": self._jpeg(annotated),
            "persons": persons,
        }

    def _decode_bgr(self, data: bytes) -> np.ndarray:
        try:
            with Image.open(io.BytesIO(data)) as source:
                if source.width * source.height > self.max_pixels:
                    raise ProcessingLimit("Image exceeds the pixel limit.")
                image = ImageOps.exif_transpose(source).convert("RGB")
                return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except Image.DecompressionBombError as exc:
            raise ProcessingLimit("Image exceeds the pixel limit.") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            if isinstance(exc, ProcessingLimit):
                raise
            raise InvalidImage("The upload is not a supported, readable image.") from exc

    def _detect_faces(self, bgr: np.ndarray) -> list:
        with self._lock:
            faces = self.analyser.get(bgr)
        if len(faces) > self.max_faces:
            raise ProcessingLimit("Image exceeds the detected-face limit.")
        return faces

    def _build_persons(self, bgr, annotated, faces, width: int, height: int) -> list[dict]:
        persons: list[dict] = []
        for index, face in enumerate(faces, start=1):
            box = self._clamp_box(face.bbox, width, height)
            if box is None:
                continue
            person_id = f"person-{index}"
            self._annotate_face(annotated, box, person_id)
            crop = self._aligned_crop(bgr, face, box)
            x1, y1, x2, y2 = box
            persons.append(
                {
                    "id": person_id,
                    "confidence": float(face.det_score),
                    "boundingBox": {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
                    "photo": self._jpeg(crop),
                    "encoding": self._build_encoding(face.embedding),
                }
            )
        return persons

    @staticmethod
    def _clamp_box(bbox, width: int, height: int) -> tuple[int, int, int, int] | None:
        x1, y1 = np.floor(bbox[:2]).astype(int)
        x2, y2 = np.ceil(bbox[2:]).astype(int)
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width, int(x2)), min(height, int(y2))
        return None if x2 <= x1 or y2 <= y1 else (x1, y1, x2, y2)

    @staticmethod
    def _annotate_face(annotated, box: tuple[int, int, int, int], label: str) -> None:
        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    @staticmethod
    def _build_encoding(raw_embedding) -> dict | None:
        if raw_embedding is None:
            return None
        vector = np.asarray(raw_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if vector.size != EMBEDDING_DIM or not np.isfinite(vector).all() or norm <= 0:
            raise RuntimeError("The model returned an invalid face embedding.")
        return {
            "type": "face-embedding",
            "model": MODEL_NAME,
            "dimensions": EMBEDDING_DIM,
            "normalized": True,
            "values": (vector / norm).tolist(),
        }

    @staticmethod
    def _aligned_crop(bgr, face, box: tuple[int, int, int, int]):
        if face.kps is not None:
            from skimage.transform import SimilarityTransform

            if hasattr(SimilarityTransform, "from_estimate"):
                transform = SimilarityTransform.from_estimate(face.kps, _ARC_FACE_TEMPLATE)
                estimated = bool(transform)
            else:
                transform = SimilarityTransform()
                estimated = transform.estimate(face.kps, _ARC_FACE_TEMPLATE)
            if estimated:
                return cv2.warpAffine(bgr, transform.params[:2], (112, 112))
        x1, y1, x2, y2 = box
        return cv2.resize(bgr[y1:y2, x1:x2], (112, 112))

    @staticmethod
    def _jpeg(bgr) -> dict:
        success, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not success:
            raise RuntimeError("Could not encode the result image.")
        return {"mediaType": "image/jpeg", "base64": base64.b64encode(encoded).decode("ascii")}

