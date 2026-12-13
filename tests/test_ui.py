from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app import EXTRACT_PATH, create_app
from image_processor import ImageProcessor
from tests.test_extract_faces import StubAnalyser, _make_jpeg_bytes
from ui import UI_SESSION_COOKIE


class WebUiTests(unittest.TestCase):
    def _build_client(self, **app_kwargs) -> TestClient:
        processor = ImageProcessor(StubAnalyser())
        application = create_app(processor=processor, **app_kwargs)
        return TestClient(application)

    def test_ui_index_serves_html(self):
        with self._build_client() as client:
            for path in ("/", "/ui"):
                res = client.get(path)
                self.assertEqual(res.status_code, 200)
                self.assertIn("text/html", res.headers["content-type"])
                self.assertIn("EazyFaceProcessor", res.text)

    def test_default_password_login_overview_config_and_live_stats(self):
        with self._build_client(api_key="super-secret-api-key") as client:
            # Unauthenticated overview is rejected
            self.assertEqual(client.get("/ui/api/overview").status_code, 401)
            self.assertEqual(client.get("/ui/api/session").json(), {"authenticated": False})

            # Wrong password rejected
            bad = client.post("/ui/api/login", json={"password": "wrong-password"})
            self.assertEqual(bad.status_code, 401)

            # Default password accepted
            ok = client.post("/ui/api/login", json={"password": "P@ssw0rd@1"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json(), {"authenticated": True})
            self.assertIn(UI_SESSION_COOKIE, ok.cookies)
            self.assertEqual(client.get("/ui/api/session").json(), {"authenticated": True})

            # Logged-in UI session can invoke protected API endpoints without X-API-Key
            img = _make_jpeg_bytes()
            extract_res = client.post(
                EXTRACT_PATH,
                files={"image": ("sample.jpg", img, "image/jpeg")},
            )
            self.assertEqual(extract_res.status_code, 200)
            self.assertEqual(len(extract_res.json()["persons"]), 1)

            # Overview exposes full config (masked secrets) + live statistics
            ov_res = client.get("/ui/api/overview")
            self.assertEqual(ov_res.status_code, 200)
            ov = ov_res.json()
            self.assertEqual(ov["status"], "ready")
            self.assertIn("modelInfo", ov)
            self.assertIn("system", ov)

            cfg = ov["config"]
            self.assertEqual(cfg["model"]["modelPack"], "buffalo_l")
            self.assertTrue(cfg["security"]["apiKeyAuthEnabled"])
            self.assertTrue(cfg["security"]["uiUsingDefaultPassword"])
            # Raw API key must never be leaked
            self.assertNotIn("super-secret-api-key", str(cfg))
            self.assertEqual(cfg["security"]["apiKeys"]["default"], "su••••ey")

            stats = ov["statistics"]
            self.assertGreaterEqual(stats["totalRequests"], 1)
            self.assertEqual(stats["totalFacesDetected"], 1)
            extract_ep = next(e for e in stats["endpoints"] if e["endpoint"] == EXTRACT_PATH)
            self.assertEqual(extract_ep["requests"], 1)
            self.assertEqual(extract_ep["status2xx"], 1)
            self.assertEqual(extract_ep["facesDetected"], 1)
            self.assertEqual(stats["recentRequests"][0]["clientKeyId"], "ui-admin")

            # Logout clears cookie and blocks overview again
            out = client.post("/ui/api/logout")
            self.assertEqual(out.status_code, 200)
            self.assertEqual(client.get("/ui/api/overview").status_code, 401)

    def test_custom_ui_password_and_disabled_ui(self):
        with self._build_client(ui_password="Custom#Password99") as client:
            self.assertEqual(
                client.post("/ui/api/login", json={"password": "P@ssw0rd@1"}).status_code,
                401,
            )
            self.assertEqual(
                client.post("/ui/api/login", json={"password": "Custom#Password99"}).status_code,
                200,
            )
            ov = client.get("/ui/api/overview").json()
            self.assertFalse(ov["config"]["security"]["uiUsingDefaultPassword"])

        with self._build_client(ui_enabled=False) as client:
            self.assertEqual(client.get("/").status_code, 404)
            self.assertEqual(client.get("/ui/api/overview").status_code, 404)


if __name__ == "__main__":
    unittest.main()
