"""Automated tests for web pages and JSON API routes (works with Flask or offline HTTP runner)."""
import json
import threading
import unittest
import urllib.request
import urllib.error

from src.offline_server import start_offline_server


class TestRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls.ctx = start_offline_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_all_html_pages_return_200(self):
        for route in ["/", "/analyze", "/batch", "/history", "/analytics", "/model-info", "/training-monitor", "/training-lab", "/about"]:
            with urllib.request.urlopen(self.base + route) as resp:
                self.assertEqual(resp.status, 200, f"Route {route} failed")
                html = resp.read().decode("utf-8")
                self.assertIn("Sentiment Analysis", html)

    def test_api_predict_endpoint(self):
        req = urllib.request.Request(
            self.base + "/api/predict",
            data=json.dumps({"comment": "I really enjoyed the service. Everything was excellent."}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["result"]["predicted_sentiment"], "Positive")

    def test_api_predict_rejects_empty_comment(self):
        req = urllib.request.Request(
            self.base + "/api/predict",
            data=json.dumps({"comment": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
