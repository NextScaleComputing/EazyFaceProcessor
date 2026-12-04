from __future__ import annotations

import base64
import hashlib
import io
import threading
import time
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

try:
    from .liveness import LivenessDetector, load_liveness_detector
    from .quality import assess_face_quality, estimate_pose
except ImportError:
    from liveness import LivenessDetector, load_liveness_detector
    from quality import assess_face_quality, estimate_pose

register_heif_opener()

MODEL_NAME = "insightface/buffalo_l/ArcFace"
EMBEDDING_DIM = 512
_LANDMARK_NAMES = ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")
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


class FeatureUnavailable(RuntimeError):
    """Raised when an optional model capability (e.g. liveness) is not configured."""


@dataclass(frozen=True)
class ExtractOptions:
    include_annotated_image: bool = True
    include_face_photos: bool = True
    include_embeddings: bool = True
    include_landmarks: bool = False
    include_quality: bool = False
    include_attributes: bool = False
    include_liveness: bool = False
    min_confidence: float = 0.0
    min_face_size: int = 0
    max_faces: int | None = None
    sort_by: Literal["default", "confidence", "area"] = "default"

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0.0 and 1.0.")
        if self.min_face_size < 0:
            raise ValueError("min_face_size cannot be negative.")
        if self.max_faces is not None and self.max_faces <= 0:
            raise ValueError("max_faces must be positive.")
        if self.sort_by not in {"default", "confidence", "area"}:
            raise ValueError("sort_by must be one of: default, confidence, area.")


class ImageProcessor:
    """Detects faces, generates aligned crops, extracts ArcFace embeddings, FQA, and redaction."""

    def __init__(
        self,
        analyser,
        max_pixels: int = 40_000_000,
        max_faces: int = 100,
        *,
        model_pack: str = "buffalo_l",
        det_size: int = 640,
        enabled_modules: tuple[str, ...] = ("detection", "recognition"),
        liveness_detector: LivenessDetector | None = None,
    ):
        self.analyser = analyser
        self.max_pixels = max_pixels
        self.max_faces = max_faces
        self.model_pack = model_pack
        self.det_size = det_size
        self.enabled_modules = tuple(enabled_modules)
        self.liveness_detector = liveness_detector
        self._lock = threading.Lock()
        self._recognition_model = f"insightface/{model_pack}/ArcFace"
        self._model_info = self._build_model_info()

    def _build_model_info(self) -> dict:
        raw_sig = f"{self.model_pack}:{self._recognition_model}:{EMBEDDING_DIM}:{self.det_size}"
        fingerprint = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:12]
        return {
            "pack": self.model_pack,
            "recognitionModel": self._recognition_model,
            "embeddingDim": EMBEDDING_DIM,
            "detSize": self.det_size,
            "enabledModules": list(self.enabled_modules),
            "fingerprint": fingerprint,
        }

    @property
    def model_info(self) -> dict:
        return dict(self._model_info)

    @property
    def liveness_enabled(self) -> bool:
        return self.liveness_detector is not None

    @classmethod
    def load(
        cls,
        ctx_id: int = -1,
        *,
        model_pack: str = "buffalo_l",
        det_size: int = 640,
        enabled_modules: tuple[str, ...] = ("detection", "recognition"),
        ort_threads: int = 0,
        liveness_model_path: str = "",
        liveness_threshold: float = 0.5,
        **kwargs,
    ) -> ImageProcessor:
        from insightface.app import FaceAnalysis

        providers = (
            ["CPUExecutionProvider"]
            if ctx_id < 0
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        sess_options = None
        if ort_threads > 0:
            import onnxruntime as ort

            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = ort_threads
            sess_options.inter_op_num_threads = max(1, ort_threads // 2)

        init_kwargs = {
            "name": model_pack,
            "allowed_modules": list(enabled_modules),
            "providers": providers,
        }
        if sess_options is not None:
            init_kwargs["sess_options"] = sess_options

        analyser = FaceAnalysis(**init_kwargs)
        analyser.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
        liveness_detector = load_liveness_detector(
            liveness_model_path,
            threshold=liveness_threshold,
            ctx_id=ctx_id,
        )
        return cls(
            analyser,
            model_pack=model_pack,
            det_size=det_size,
            enabled_modules=enabled_modules,
            liveness_detector=liveness_detector,
            **kwargs,
        )

    def process(
        self,
        data: bytes,
        request_id: str,
        options: ExtractOptions | None = None,
    ) -> dict:
        started = time.perf_counter()
        opts = options or ExtractOptions()
        bgr = self._decode_bgr(data)
        faces = self._detect_faces(bgr)
        height, width = bgr.shape[:2]
        selected = self._filter_and_sort_faces(faces, width, height, opts)

        annotated = bgr.copy() if opts.include_annotated_image else None
        persons = self._build_persons(bgr, annotated, selected, width, height, opts)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return {
            "requestId": request_id,
            "status": "completed",
            "sourceImage": {"width": width, "height": height},
            "coordinateSystem": "pixels-top-left",
            "detectionType": "face",
            "modelInfo": self.model_info,
            "processingTimeMs": elapsed_ms,
            "annotatedImage": self._jpeg(annotated) if annotated is not None else None,
            "persons": persons,
        }

    def compare_images(
        self,
        source_data: bytes,
        target_data: bytes,
        request_id: str,
        *,
        threshold: float = 0.4,
        min_confidence: float = 0.0,
        min_face_size: int = 0,
    ) -> dict:
        started = time.perf_counter()
        opts = ExtractOptions(
            include_annotated_image=False,
            include_face_photos=False,
            include_embeddings=True,
            min_confidence=min_confidence,
            min_face_size=min_face_size,
            sort_by="area",
        )
        src_bgr = self._decode_bgr(source_data)
        tgt_bgr = self._decode_bgr(target_data)

        src_faces = self._filter_and_sort_faces(
            self._detect_faces(src_bgr), src_bgr.shape[1], src_bgr.shape[0], opts
        )
        tgt_faces = self._filter_and_sort_faces(
            self._detect_faces(tgt_bgr), tgt_bgr.shape[1], tgt_bgr.shape[0], opts
        )

        src_vecs: list[tuple[str, np.ndarray]] = []
        for idx, (face, _box) in enumerate(src_faces, start=1):
            vec = self._normalize_embedding(getattr(face, "embedding", None))
            if vec is not None:
                src_vecs.append((f"source-person-{idx}", vec))

        tgt_vecs: list[tuple[str, np.ndarray]] = []
        for idx, (face, _box) in enumerate(tgt_faces, start=1):
            vec = self._normalize_embedding(getattr(face, "embedding", None))
            if vec is not None:
                tgt_vecs.append((f"target-person-{idx}", vec))

        matches: list[dict] = []
        for src_id, s_vec in src_vecs:
            for tgt_id, t_vec in tgt_vecs:
                sim = float(np.clip(np.dot(s_vec, t_vec), -1.0, 1.0))
                matches.append(
                    {
                        "sourceFaceId": src_id,
                        "targetFaceId": tgt_id,
                        "similarity": round(sim, 6),
                        "matched": sim >= threshold,
                        "threshold": threshold,
                    }
                )

        matches.sort(key=lambda item: item["similarity"], reverse=True)
        best = matches[0] if matches else None
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return {
            "requestId": request_id,
            "status": "completed",
            "threshold": threshold,
            "matched": bool(best and best["matched"]),
            "similarity": best["similarity"] if best else None,
            "sourceFaceCount": len(src_faces),
            "targetFaceCount": len(tgt_faces),
            "modelInfo": self.model_info,
            "processingTimeMs": elapsed_ms,
            "bestMatch": best,
            "matches": matches,
        }

    @staticmethod
    def compare_embeddings(
        source: list[float],
        targets: list[list[float]],
        request_id: str,
        *,
        threshold: float = 0.4,
    ) -> dict:
        started = time.perf_counter()
        src_vec = ImageProcessor._normalize_embedding(source)
        if src_vec is None:
            raise ValueError("Source embedding is invalid or zero-norm.")

        tgt_matrix = np.asarray(targets, dtype=np.float32)
        if tgt_matrix.ndim != 2 or tgt_matrix.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"All target embeddings must have length {EMBEDDING_DIM}.")
        if not np.isfinite(tgt_matrix).all():
            raise ValueError("Target embeddings contain non-finite values.")
        norms = np.linalg.norm(tgt_matrix, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("Target embeddings must have positive norm.")
        tgt_normed = tgt_matrix / norms

        sims = np.clip(tgt_normed @ src_vec, -1.0, 1.0)
        results = [
            {
                "index": idx,
                "similarity": round(float(sim), 6),
                "matched": bool(float(sim) >= threshold),
            }
            for idx, sim in enumerate(sims)
        ]

        best_idx = int(np.argmax(sims)) if results else None
        best_sim = results[best_idx]["similarity"] if best_idx is not None else None
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return {
            "requestId": request_id,
            "status": "completed",
            "threshold": threshold,
            "bestMatchIndex": best_idx,
            "bestSimilarity": best_sim,
            "matched": bool(best_sim is not None and best_sim >= threshold),
            "results": results,
            "processingTimeMs": elapsed_ms,
        }

    def redact_faces(
        self,
        data: bytes,
        request_id: str,
        *,
        method: Literal["blur", "pixelate", "solid"] = "blur",
        strength: int = 25,
        padding: float = 0.1,
        min_confidence: float = 0.0,
        min_face_size: int = 0,
        output_format: Literal["jpeg", "png"] = "jpeg",
    ) -> tuple[dict, bytes]:
        started = time.perf_counter()
        if method not in {"blur", "pixelate", "solid"}:
            raise ValueError("method must be one of: blur, pixelate, solid.")
        if strength < 1 or strength > 100:
            raise ValueError("strength must be between 1 and 100.")
        if padding < 0.0 or padding > 1.0:
            raise ValueError("padding must be between 0.0 and 1.0.")

        bgr = self._decode_bgr(data)
        faces = self._detect_faces(bgr)
        height, width = bgr.shape[:2]
        opts = ExtractOptions(min_confidence=min_confidence, min_face_size=min_face_size)
        selected = self._filter_and_sort_faces(faces, width, height, opts)

        redacted = bgr.copy()
        boxes_out: list[dict] = []
        for _face, box in selected:
            padded = self._pad_box(box, width, height, padding)
            self._apply_redaction(redacted, padded, method=method, strength=strength)
            x1, y1, x2, y2 = padded
            boxes_out.append({"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1})

        if output_format == "png":
            success, encoded = cv2.imencode(".png", redacted)
            media_type = "image/png"
        else:
            success, encoded = cv2.imencode(".jpg", redacted, [cv2.IMWRITE_JPEG_QUALITY, 90])
            media_type = "image/jpeg"
        if not success:
            raise RuntimeError("Could not encode the redacted image.")

        raw_bytes = encoded.tobytes()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        payload = {
            "requestId": request_id,
            "status": "completed",
            "method": method,
            "sourceImage": {"width": width, "height": height},
            "redactedFaceCount": len(boxes_out),
            "boundingBoxes": boxes_out,
            "redactedImage": {
                "mediaType": media_type,
                "base64": base64.b64encode(raw_bytes).decode("ascii"),
            },
            "processingTimeMs": elapsed_ms,
        }
        return payload, raw_bytes

    def check_liveness(
        self,
        data: bytes,
        request_id: str,
        *,
        min_confidence: float = 0.0,
        min_face_size: int = 0,
    ) -> dict:
        if self.liveness_detector is None:
            raise FeatureUnavailable(
                "Passive liveness detection is not configured. Set PROCESSOR_LIVENESS_MODEL_PATH."
            )
        started = time.perf_counter()
        bgr = self._decode_bgr(data)
        faces = self._detect_faces(bgr)
        height, width = bgr.shape[:2]
        opts = ExtractOptions(min_confidence=min_confidence, min_face_size=min_face_size)
        selected = self._filter_and_sort_faces(faces, width, height, opts)

        results: list[dict] = []
        for idx, (face, box) in enumerate(selected, start=1):
            with self._lock:
                live = self.liveness_detector.predict(bgr, box)
            x1, y1, x2, y2 = box
            results.append(
                {
                    "id": f"person-{idx}",
                    "confidence": float(face.det_score),
                    "boundingBox": {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
                    "liveness": live,
                }
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "requestId": request_id,
            "status": "completed",
            "sourceImage": {"width": width, "height": height},
            "faces": results,
            "processingTimeMs": elapsed_ms,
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

    def _filter_and_sort_faces(
        self,
        faces: list,
        width: int,
        height: int,
        opts: ExtractOptions,
    ) -> list[tuple[object, tuple[int, int, int, int]]]:
        filtered: list[tuple[object, tuple[int, int, int, int]]] = []
        for face in faces:
            box = self._clamp_box(face.bbox, width, height)
            if box is None:
                continue
            conf = float(face.det_score)
            if conf < opts.min_confidence:
                continue
            x1, y1, x2, y2 = box
            if min(x2 - x1, y2 - y1) < opts.min_face_size:
                continue
            filtered.append((face, box))

        if opts.sort_by == "confidence":
            filtered.sort(key=lambda pair: float(pair[0].det_score), reverse=True)
        elif opts.sort_by == "area":
            filtered.sort(
                key=lambda pair: (pair[1][2] - pair[1][0]) * (pair[1][3] - pair[1][1]),
                reverse=True,
            )

        if opts.max_faces is not None:
            filtered = filtered[: opts.max_faces]
        return filtered

    def _build_persons(
        self,
        bgr: np.ndarray,
        annotated: np.ndarray | None,
        selected: list[tuple[object, tuple[int, int, int, int]]],
        width: int,
        height: int,
        opts: ExtractOptions,
    ) -> list[dict]:
        persons: list[dict] = []
        for index, (face, box) in enumerate(selected, start=1):
            person_id = f"person-{index}"
            if annotated is not None:
                self._annotate_face(annotated, box, person_id)

            need_crop = opts.include_face_photos or opts.include_quality
            crop = self._aligned_crop(bgr, face, box) if need_crop else None
            x1, y1, x2, y2 = box

            person: dict = {
                "id": person_id,
                "confidence": float(face.det_score),
                "boundingBox": {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
                "photo": self._jpeg(crop) if (opts.include_face_photos and crop is not None) else None,
                "encoding": (
                    self._build_encoding(getattr(face, "embedding", None))
                    if opts.include_embeddings
                    else None
                ),
            }

            if opts.include_landmarks:
                person["landmarks"] = self._build_landmarks(getattr(face, "kps", None))
            if opts.include_quality and crop is not None:
                person["quality"] = assess_face_quality(crop, box, (height, width), face=face)
            if opts.include_attributes:
                person["attributes"] = self._build_attributes(face, box)
            if opts.include_liveness and self.liveness_detector is not None:
                with self._lock:
                    person["liveness"] = self.liveness_detector.predict(bgr, box)

            persons.append(person)
        return persons

    @staticmethod
    def _build_landmarks(kps) -> list[dict] | None:
        if kps is None:
            return None
        pts = np.asarray(kps, dtype=np.float32)
        if pts.shape != (5, 2) or not np.isfinite(pts).all():
            return None
        return [
            {"name": name, "x": round(float(pt[0]), 2), "y": round(float(pt[1]), 2)}
            for name, pt in zip(_LANDMARK_NAMES, pts)
        ]

    @staticmethod
    def _build_attributes(face, box: tuple[int, int, int, int]) -> dict:
        raw_age = getattr(face, "age", None)
        age = int(round(float(raw_age))) if raw_age is not None else None
        raw_gender = getattr(face, "gender", None)
        gender: str | None = None
        if raw_gender is not None:
            if isinstance(raw_gender, str):
                g = raw_gender.strip().lower()
                gender = "male" if g in {"m", "male", "1"} else "female" if g in {"f", "female", "0"} else None
            else:
                gender = "male" if int(raw_gender) == 1 else "female"
        pose = estimate_pose(face, box)
        return {"age": age, "gender": gender, "pose": pose}

    @staticmethod
    def _clamp_box(bbox, width: int, height: int) -> tuple[int, int, int, int] | None:
        x1, y1 = np.floor(bbox[:2]).astype(int)
        x2, y2 = np.ceil(bbox[2:]).astype(int)
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width, int(x2)), min(height, int(y2))
        return None if x2 <= x1 or y2 <= y1 else (x1, y1, x2, y2)

    @staticmethod
    def _pad_box(
        box: tuple[int, int, int, int], width: int, height: int, padding: float
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(round(bw * padding))
        pad_y = int(round(bh * padding))
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(width, x2 + pad_x),
            min(height, y2 + pad_y),
        )

    @staticmethod
    def _apply_redaction(
        bgr: np.ndarray,
        box: tuple[int, int, int, int],
        *,
        method: str,
        strength: int,
    ) -> None:
        x1, y1, x2, y2 = box
        roi = bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return
        if method == "solid":
            bgr[y1:y2, x1:x2] = (0, 0, 0)
        elif method == "pixelate":
            h, w = roi.shape[:2]
            blocks = max(2, int(round(max(2, 32 - strength * 0.28))))
            small = cv2.resize(roi, (min(w, blocks), min(h, blocks)), interpolation=cv2.INTER_LINEAR)
            bgr[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            kernel = max(3, (strength * 2) | 1)
            bgr[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kernel, kernel), 0)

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
    def _normalize_embedding(raw_embedding) -> np.ndarray | None:
        if raw_embedding is None:
            return None
        vector = np.asarray(raw_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if vector.size != EMBEDDING_DIM or not np.isfinite(vector).all() or norm <= 0:
            raise RuntimeError("The model returned an invalid face embedding.")
        return vector / norm

    def _build_encoding(self, raw_embedding) -> dict | None:
        normalized = self._normalize_embedding(raw_embedding)
        if normalized is None:
            return None
        return {
            "type": "face-embedding",
            "model": self._recognition_model,
            "dimensions": EMBEDDING_DIM,
            "normalized": True,
            "values": normalized.tolist(),
        }

    @staticmethod
    def _aligned_crop(bgr, face, box: tuple[int, int, int, int]):
        if getattr(face, "kps", None) is not None:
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
