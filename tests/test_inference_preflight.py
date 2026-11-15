import importlib.util
import tempfile
import unittest
import json
import struct
import zipfile
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "inference_preflight", Path(__file__).resolve().parents[1] / "inference_preflight.py")
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


class ReadinessTests(unittest.TestCase):
    def test_checkpoint_directory_and_empty_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "checkpoints").mkdir()
            (root / "hparams.yaml").write_text("{}\n", encoding="utf-8")
            checkpoint = root / "checkpoints" / "sample.ckpt"
            with zipfile.ZipFile(checkpoint, "w") as archive:
                archive.writestr("archive/data.pkl", b"not a valid pickle")
                archive.writestr("archive/data/0", b"fake tensor")
            result = preflight.inspect_checkpoint(checkpoint)
            self.assertEqual(result["adjacent_config"]["content_status"], "empty")
            self.assertEqual(result["tensor_storage_members"], 1)
            self.assertEqual(result["compatibility"], "unverified_no_deserialization")

    def test_npy_bundle_and_truncated_payload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "100_emg.npy"
            header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 8)}\n"
            prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
            path.write_bytes(prefix + bytes(64))
            (root / "100_info.json").write_text(json.dumps({"text": "test sentence"}), encoding="utf-8")
            report = preflight.inspect_recording(path)
            self.assertTrue(report["payload_size_matches"])
            self.assertTrue(report["has_reference_text"])
            self.assertEqual(report["preprocessing_parity"], "not_tested")
            path.write_bytes(prefix + bytes(4))
            self.assertFalse(preflight.inspect_recording(path)["payload_size_matches"])

    def test_object_array_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1_emg.npy"
            header = b"{'descr': '|O8', 'fortran_order': False, 'shape': (2, 8)}\n"
            path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header)
            self.assertIn("recording_error", preflight.inspect_recording(path))

    def test_header_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1_emg.npy"
            path.write_bytes(b"\x93NUMPY\x02\x00" + struct.pack("<I", 70000))
            self.assertIn("exceeds audit limit", preflight.inspect_recording(path)["recording_error"])

    def test_missing_repo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = preflight.audit(Path(directory), None, None)
        self.assertFalse(report["ready_for_verified_inference"])
        self.assertIn("error", report["sources"]["helpers.py"])

    def test_source_not_executed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "helpers.py"
            path.write_text("raise RuntimeError('never execute')\nx.cuda()\n", encoding="utf-8")
            self.assertEqual(preflight.inspect_source(path)["cuda_calls"], [2])

    def test_invalid_syntax(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.py"
            path.write_text("def broken(\n", encoding="utf-8")
            self.assertIn("error", preflight.inspect_source(path))

    def test_asset_metadata_only(self) -> None:
        self.assertEqual(preflight.inspect_asset(None)["status"], "not_supplied")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fake.ckpt"
            path.write_bytes(b"not a checkpoint")
            self.assertEqual(preflight.inspect_asset(path)["status"], "present_unvalidated")
            path.write_bytes(b"")
            self.assertEqual(preflight.inspect_asset(path)["status"], "empty")
            self.assertEqual(preflight.inspect_asset(Path(directory))["status"], "missing_or_not_file")

    def test_present_files_do_not_certify_inference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("helpers.py", "architecture.py", "read_emg.py"):
                (root / name).write_text("pass\n", encoding="utf-8")
            asset = root / "fake.bin"
            asset.write_bytes(b"unverified")
            report = preflight.audit(root, asset, asset)
        self.assertFalse(report["ready_for_verified_inference"])
        self.assertGreaterEqual(len(report["blockers"]), 3)


if __name__ == "__main__":
    unittest.main()
