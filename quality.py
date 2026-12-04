from __future__ import annotations

import math

import cv2
import numpy as np


def compute_blur_score(crop_bgr: np.ndarray) -> tuple[float, float]:
    """Return (normalized_blur_score [0..1], raw_laplacian_variance).

    Higher values indicate sharper images.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0, 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if not math.isfinite(variance) or variance <= 0.0:
        return 0.0, 0.0
    normalized = variance / (variance + 100.0)
    return round(normalized, 4), round(variance, 2)


def compute_brightness(crop_bgr: np.ndarray) -> tuple[float, float]:
    """Return (mean_luminance [0..255], exposure_score [0..1])."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0, 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    mean_lum = float(np.mean(gray))
    if 70.0 <= mean_lum <= 190.0:
        score = 1.0
    elif mean_lum < 70.0:
        score = max(0.0, mean_lum / 70.0)
    else:
        score = max(0.0, (255.0 - mean_lum) / 65.0)
    return round(mean_lum, 2), round(score, 4)


def estimate_pose(face, box: tuple[int, int, int, int]) -> dict | None:
    """Extract head pose (pitch, yaw, roll in degrees) from 3D pose or 5-point landmarks."""
    raw_pose = getattr(face, "pose", None)
    if raw_pose is not None:
        arr = np.asarray(raw_pose, dtype=np.float32).reshape(-1)
        if arr.size >= 3 and np.isfinite(arr[:3]).all():
            return {
                "pitch": round(float(arr[0]), 2),
                "yaw": round(float(arr[1]), 2),
                "roll": round(float(arr[2]), 2),
                "source": "3d_landmarks",
            }

    kps = getattr(face, "kps", None)
    if kps is not None:
        pts = np.asarray(kps, dtype=np.float32)
        if pts.shape == (5, 2) and np.isfinite(pts).all():
            left_eye, right_eye, nose, left_mouth, right_mouth = pts
            dx = float(right_eye[0] - left_eye[0])
            dy = float(right_eye[1] - left_eye[1])
            eye_dist = math.hypot(dx, dy)
            if eye_dist > 1e-3:
                roll = math.degrees(math.atan2(dy, dx))
                eye_mid = (left_eye + right_eye) * 0.5
                mouth_mid = (left_mouth + right_mouth) * 0.5
                yaw_ratio = float(nose[0] - eye_mid[0]) / (eye_dist * 0.5)
                yaw = max(-90.0, min(90.0, yaw_ratio * 45.0))
                vertical_span = max(float(mouth_mid[1] - eye_mid[1]), 1.0)
                expected_nose_y = float(eye_mid[1]) + vertical_span * 0.5
                pitch_ratio = (float(nose[1]) - expected_nose_y) / (vertical_span * 0.5)
                pitch = max(-90.0, min(90.0, pitch_ratio * 45.0))
                return {
                    "pitch": round(pitch, 2),
                    "yaw": round(yaw, 2),
                    "roll": round(roll, 2),
                    "source": "5pt_heuristic",
                }
    return None


def assess_face_quality(
    crop_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    face=None,
) -> dict:
    """Compute Face Quality Assessment (FQA) metrics for a detected face."""
    x1, y1, x2, y2 = box
    face_w = max(1, x2 - x1)
    face_h = max(1, y2 - y1)
    img_h, img_w = image_shape[:2]
    min_side = min(face_w, face_h)
    area_ratio = round((face_w * face_h) / max(1, img_w * img_h), 6)

    blur_score, blur_variance = compute_blur_score(crop_bgr)
    brightness, brightness_score = compute_brightness(crop_bgr)
    pose = estimate_pose(face, box) if face is not None else None

    size_score = min(1.0, min_side / 80.0)
    if pose is not None:
        max_angle = max(abs(pose["yaw"]), abs(pose["pitch"]), abs(pose["roll"]))
        if max_angle <= 20.0:
            pose_score = 1.0
        else:
            pose_score = max(0.0, 1.0 - (max_angle - 20.0) / 50.0)
    else:
        pose_score = 1.0

    overall_score = round(
        0.35 * blur_score + 0.20 * brightness_score + 0.25 * size_score + 0.20 * pose_score,
        4,
    )

    reasons: list[str] = []
    if blur_variance < 50.0:
        reasons.append("too_blurry")
    if brightness < 45.0:
        reasons.append("too_dark")
    elif brightness > 220.0:
        reasons.append("too_bright")
    if min_side < 40:
        reasons.append("face_too_small")
    if pose is not None and max(abs(pose["yaw"]), abs(pose["pitch"]), abs(pose["roll"])) > 35.0:
        reasons.append("extreme_pose")

    return {
        "overallScore": overall_score,
        "blurScore": blur_score,
        "blurVariance": blur_variance,
        "brightness": brightness,
        "brightnessScore": brightness_score,
        "faceSize": {"minSide": min_side, "areaRatio": area_ratio},
        "pose": pose,
        "isAcceptable": len(reasons) == 0 and overall_score >= 0.45,
        "reasons": reasons,
    }
