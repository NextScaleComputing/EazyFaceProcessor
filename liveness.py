from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class LivenessDetector(Protocol):
    model_name: str
    threshold: float

    def predict(self, bgr: np.ndarray, box: tuple[int, int, int, int]) -> dict:
        ...


class OnnxLivenessDetector:
    """Pluggable ONNX passive Presentation Attack Detection (PAD) detector.

    Compatible with standard single-input NCHW anti-spoofing ONNX models
    (e.g., MiniFASNet / Silent-Face-Anti-Spoofing) that output either:
    - a single logit/probability for 'live', or
    - 2/3-class logits where index 1 corresponds to 'live' (standard MiniFASNet convention).
    """

    def __init__(
        self,
        model_path: str,
        *,
        threshold: float = 0.5,
        ctx_id: int = -1,
        context_scale: float = 2.0,
    ) -> None:
        resolved = Path(model_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Liveness ONNX model not found at: {model_path}")

        import onnxruntime as ort

        providers = (
            ["CPUExecutionProvider"]
            if ctx_id < 0
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(str(resolved), providers=providers)
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name
        shape = input_meta.shape
        self._input_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 80
        self._input_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 80
        self.model_name = resolved.name
        self.threshold = float(threshold)
        self._context_scale = float(context_scale)

    def predict(self, bgr: np.ndarray, box: tuple[int, int, int, int]) -> dict:
        patch = self._crop_with_context(bgr, box, self._context_scale)
        resized = cv2.resize(patch, (self._input_w, self._input_h))
        tensor = resized.astype(np.float32).transpose(2, 0, 1)[None, ...]
        outputs = self._session.run(None, {self._input_name: tensor})
        score = self._interpret_logits(outputs[0])
        return {
            "isLive": score >= self.threshold,
            "score": round(score, 4),
            "threshold": self.threshold,
            "model": self.model_name,
        }

    @staticmethod
    def _crop_with_context(
        bgr: np.ndarray, box: tuple[int, int, int, int], scale: float
    ) -> np.ndarray:
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = box
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        side = max(x2 - x1, y2 - y1) * scale
        nx1 = max(0, int(cx - side * 0.5))
        ny1 = max(0, int(cy - side * 0.5))
        nx2 = min(w, int(cx + side * 0.5))
        ny2 = min(h, int(cy + side * 0.5))
        if nx2 <= nx1 or ny2 <= ny1:
            return bgr[y1:y2, x1:x2]
        return bgr[ny1:ny2, nx1:nx2]

    @staticmethod
    def _interpret_logits(raw_output) -> float:
        arr = np.asarray(raw_output, dtype=np.float32).reshape(-1)
        if arr.size == 1:
            val = float(arr[0])
            if 0.0 <= val <= 1.0:
                return val
            return float(1.0 / (1.0 + np.exp(-val)))
        shifted = arr - float(np.max(arr))
        probs = np.exp(shifted) / float(np.sum(np.exp(shifted)))
        live_idx = 1 if probs.size >= 2 else 0
        return float(probs[live_idx])


def load_liveness_detector(
    model_path: str, *, threshold: float = 0.5, ctx_id: int = -1
) -> LivenessDetector | None:
    if not model_path or not model_path.strip():
        return None
    return OnnxLivenessDetector(
        os.path.expandvars(model_path.strip()),
        threshold=threshold,
        ctx_id=ctx_id,
    )
