import csv
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from app.server import create_server


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name) / "data"
        (self.data_dir / "processed").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "annotations").mkdir(parents=True, exist_ok=True)

        with (self.data_dir / "processed" / "test_150.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["Record_ID", "narrative"])
            writer.writeheader()
            writer.writerow(
                {
                    "Record_ID": "R-1",
                    "narrative": "Roofer fell from ladder without fall arrest harness while roofing.",
                }
            )
            writer.writerow(
                {
                    "Record_ID": "R-2",
                    "narrative": "Laborer injured in unshored trench collapse during excavation.",
                }
            )

        self.server = create_server(host="127.0.0.1", port=0, data_dir=self.data_dir)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp_dir.cleanup()

    def _get(self, path: str):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post_json(self, path: str, payload: dict):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_serves_index_and_health(self):
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("Site Safety Intelligence", html)

        status, health_raw = self._get("/api/health")
        self.assertEqual(status, 200)
        health = json.loads(health_raw)
        self.assertEqual(health["status"], "ok")

    def test_analyze_endpoint_extracts_fields_and_evidence(self):
        status, result = self._post_json(
            "/api/analyze",
            {
                "narrative": "Electrician shocked by energized panel that was not locked out during wiring."
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(result["primary_cause"], "electrocution")
        self.assertEqual(result["work_activity"], "electrical wiring")
        self.assertEqual(result["missing_control"], "lockout/tagout")
        self.assertTrue(len(result["evidence_spans"]) >= 2)

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post_json("/api/analyze", {"narrative": "   "})
        self.assertEqual(ctx.exception.code, 400)

    def test_overview_and_records_endpoints(self):
        status, overview_raw = self._get("/api/overview")
        self.assertEqual(status, 200)
        overview = json.loads(overview_raw)
        self.assertEqual(overview["counts"]["test_records"], 2)

        status, records_raw = self._get("/api/records?q=trench")
        self.assertEqual(status, 200)
        records = json.loads(records_raw)
        self.assertEqual(records["total"], 1)
        self.assertEqual(records["records"][0]["Record_ID"], "R-2")
        self.assertEqual(records["records"][0]["baseline"]["primary_cause"], "trench/collapse")


if __name__ == "__main__":
    unittest.main()
