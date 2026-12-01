"""The watchdog owns only its child handle and preserves failed validation evidence."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

from scripts.run_bounded_latency import digest, run_child, verify_report, workspace_path


class BoundedLatencyTests(unittest.TestCase):
    def test_success_has_durable_exit_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = dict(receipt_path=str(root / "receipt.json"))
            code = run_child([sys.executable, "-c", "print('owned child complete')"], root / "success",
                             receipt, "validation", 10)
            self.assertEqual(code, 0)
            saved = json.loads((root / "receipt.json").read_text())
            self.assertTrue(saved["validation"]["exit_confirmed"])
            self.assertEqual(saved["validation"]["returncode"], 0)
            self.assertIn("owned child complete", (root / "success.stdout.log").read_text())

    def test_deadline_stops_only_the_owned_child_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = dict(receipt_path=str(root / "receipt.json"))
            with self.assertRaises(TimeoutError):
                run_child([sys.executable, "-c", "import time; time.sleep(60)"], root / "timeout",
                          receipt, "probe", .1)
            saved = json.loads((root / "receipt.json").read_text())
            self.assertTrue(saved["probe"]["exit_confirmed"])
            self.assertEqual(saved["probe"]["timeout"], "total")
            self.assertEqual(len(list(root.glob("*.stdout.log"))), 1)

    def test_failed_or_changed_accuracy_report_cannot_authorize_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "artifact.txt"
            artifact.write_text("fixed")
            report = dict(complete=True, passed=True, gates=dict(accuracy=True),
                          protected_artifacts={str(artifact): digest(artifact)})
            path = root / "report.json"
            path.write_text(json.dumps(report))
            verify_report(path)
            report["gates"]["accuracy"] = False
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                verify_report(path)
            report["gates"]["accuracy"] = True
            path.write_text(json.dumps(report))
            artifact.write_text("changed")
            with self.assertRaises(ValueError):
                verify_report(path)
        with self.assertRaises(ValueError):
            workspace_path(Path(".."))


if __name__ == "__main__":
    unittest.main()
