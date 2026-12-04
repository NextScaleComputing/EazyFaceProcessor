from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from quality import assess_face_quality, compute_blur_score, compute_brightness, estimate_pose


class QualityAssessmentTests(unittest.TestCase):
    def test_blur_score_distinguishes_sharp_from_uniform(self):
        uniform = np.full((112, 112, 3), 128, dtype=np.uint8)
        blur_norm, blur_var = compute_blur_score(uniform)
        self.assertEqual(blur_norm, 0.0)
        self.assertEqual(blur_var, 0.0)

        checker = np.zeros((112, 112, 3), dtype=np.uint8)
        checker[::2, ::2] = 255
        checker[1::2, 1::2] = 255
        sharp_norm, sharp_var = compute_blur_score(checker)
        self.assertGreater(sharp_norm, 0.9)
        self.assertGreater(sharp_var, 1000.0)

    def test_brightness_scores_exposure_ranges(self):
        dark = np.full((64, 64, 3), 15, dtype=np.uint8)
        mid = np.full((64, 64, 3), 130, dtype=np.uint8)
        bright = np.full((64, 64, 3), 245, dtype=np.uint8)

        dark_lum, dark_score = compute_brightness(dark)
        mid_lum, mid_score = compute_brightness(mid)
        bright_lum, bright_score = compute_brightness(bright)

        self.assertLess(dark_lum, 30.0)
        self.assertLess(dark_score, 0.3)
        self.assertEqual(mid_score, 1.0)
        self.assertGreater(bright_lum, 230.0)
        self.assertLess(bright_score, 0.3)

    def test_pose_estimation_from_5pt_landmarks_and_3d_pose(self):
        frontal_kps = np.array(
            [[40, 40], [80, 40], [60, 60], [45, 80], [75, 80]],
            dtype=np.float32,
        )
        face_5pt = SimpleNamespace(kps=frontal_kps, pose=None)
        pose_5pt = estimate_pose(face_5pt, (20, 20, 100, 100))
        self.assertIsNotNone(pose_5pt)
        self.assertEqual(pose_5pt["source"], "5pt_heuristic")
        self.assertAlmostEqual(pose_5pt["yaw"], 0.0, places=2)
        self.assertAlmostEqual(pose_5pt["roll"], 0.0, places=2)

        face_3d = SimpleNamespace(kps=frontal_kps, pose=np.array([5.0, -12.0, 3.0], dtype=np.float32))
        pose_3d = estimate_pose(face_3d, (20, 20, 100, 100))
        self.assertEqual(pose_3d["source"], "3d_landmarks")
        self.assertEqual(pose_3d["yaw"], -12.0)

    def test_assess_face_quality_flags_poor_and_accepts_good_crops(self):
        poor = np.full((112, 112, 3), 20, dtype=np.uint8)
        q_poor = assess_face_quality(poor, (0, 0, 24, 24), (200, 200), face=None)
        self.assertFalse(q_poor["isAcceptable"])
        self.assertIn("too_blurry", q_poor["reasons"])
        self.assertIn("too_dark", q_poor["reasons"])
        self.assertIn("face_too_small", q_poor["reasons"])

        good = np.full((112, 112, 3), 120, dtype=np.uint8)
        good[::4, ::4] = 175
        good[2::4, 2::4] = 85
        q_good = assess_face_quality(good, (20, 20, 140, 140), (300, 300), face=None)
        self.assertTrue(q_good["isAcceptable"])
        self.assertEqual(q_good["reasons"], [])
        self.assertGreaterEqual(q_good["overallScore"], 0.7)


if __name__ == "__main__":
    unittest.main()
