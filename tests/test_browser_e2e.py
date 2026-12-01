"""Reference-free diagnostic routes reject drift, cross-origin writes and overwrite."""

import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from mona_runtime.assets import sha256


class BrowserE2ETests(unittest.TestCase):
    def setup_fixture(self, root: Path):
        (root / "fixtures").mkdir()
        (root / "observations").mkdir()
        bundle = root / "bundle.json"
        bundle.write_text("{}")
        fixture = root / "fixtures/00.json"
        fixture.write_text(json.dumps(dict(samples=[[.1] * 8] * 50, contract=dict(mode="replay"))))
        manifest = dict(candidate=str(bundle), candidate_sha256=sha256(bundle), token="test-only",
                        records=[dict(fixture_sha256=sha256(fixture))], protocol={})
        (root / "manifest.json").write_text(json.dumps(manifest))
        with patch.dict(os.environ, {"MONA_E2E_ROOT": str(root)}):
            module = importlib.import_module("mona_runtime.browser_e2e")
            # No lifespan is entered: these HTTP-only tests never load a model/GPU.
            return TestClient(module.create_e2e_app(root))

    def test_same_origin_token_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            client = self.setup_fixture(Path(directory))
            try:
                payload = dict(recording_index=0, events=[])
                self.assertEqual(client.post("/e2e-observation/0", json=payload).status_code, 403)
                headers = {"origin": "http://untrusted.example", "x-e2e-token": "test-only"}
                self.assertEqual(client.post("/e2e-observation/0", json=payload, headers=headers).status_code, 403)
                headers["origin"] = "http://testserver"
                self.assertEqual(client.post("/e2e-observation/0", json={**payload, "samples": []}, headers=headers).status_code, 400)
                self.assertEqual(client.post("/e2e-observation/0", json=payload, headers=headers).status_code, 200)
                self.assertEqual(client.post("/e2e-observation/0", json=payload, headers=headers).status_code, 409)
            finally:
                client.close()

    def test_fixture_is_reference_free_and_drift_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            client = self.setup_fixture(root)
            try:
                response = client.get("/e2e-fixture/0")
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("reference", response.json())
                self.assertNotIn("text", response.json())
                self.assertEqual(client.get("/e2e-fixture/99").status_code, 404)
                (root / "fixtures/00.json").write_text("{}")
                self.assertEqual(client.get("/e2e-fixture/0").status_code, 409)
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
