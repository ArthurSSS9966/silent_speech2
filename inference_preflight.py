"""Read-only MONA audit. Does not execute model code or deserialize assets."""

import argparse
import ast
import json
import re
import struct
import zipfile
from pathlib import Path
from typing import Any


def inspect_source(path: Path) -> dict[str, Any]:
    """Parse source without importing it; report explicit CUDA calls."""
    result: dict[str, Any] = {"path": str(path), "cuda_calls": []}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        result["cuda_calls"] = sorted(
            node.lineno for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "cuda"
        )
    except (OSError, UnicodeError, SyntaxError) as error:
        result["error"] = str(error)
    return result


def inspect_asset(path: Path | None) -> dict[str, Any]:
    """Check metadata only; presence does not prove model compatibility."""
    if path is None:
        return {"status": "not_supplied"}
    try:
        if not path.is_file():
            return {"path": str(path), "status": "missing_or_not_file"}
        size = path.stat().st_size
        return {"path": str(path), "bytes": size,
                "status": "present_unvalidated" if size else "empty"}
    except OSError as error:
        return {"path": str(path), "status": "unreadable", "error": str(error)}


def inspect_checkpoint(path: Path | None) -> dict[str, Any]:
    """Inspect archive directory only, never unpickle tensors or configuration."""
    result = inspect_asset(path)
    if path is None or result["status"] != "present_unvalidated":
        return result
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            result["pickle_members"] = [item.filename for item in entries
                                        if item.filename.endswith("/data.pkl")]
            result["tensor_storage_members"] = sum(
                "/data/" in item.filename for item in entries)
        result["format"] = "zip_directory_only"
        if path.parent.name == "checkpoints":
            config = path.parent.parent / "hparams.yaml"
            result["adjacent_config"] = inspect_asset(config)
            if config.is_file() and config.stat().st_size <= 65536:
                text = config.read_text(encoding="utf-8-sig").strip()
                result["adjacent_config"]["content_status"] = (
                    "empty" if text in ("", "{}") else "unvalidated_nonempty")
        result["compatibility"] = "unverified_no_deserialization"
    except (OSError, ValueError, zipfile.BadZipFile, UnicodeError) as error:
        result["container_error"] = str(error)
    return result


def inspect_recording(path: Path | None) -> dict[str, Any]:
    """Read bounded NPY header and paired metadata without loading signal values."""
    result = inspect_asset(path)
    if path is None or result["status"] != "present_unvalidated":
        return result
    try:
        with path.open("rb") as stream:
            if stream.read(6) != b"\x93NUMPY":
                raise ValueError("Not an NPY file")
            version = stream.read(2)
            if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
                raise ValueError("Unsupported NPY version")
            fmt = "<H" if version[0] == 1 else "<I"
            length_bytes = stream.read(struct.calcsize(fmt))
            if len(length_bytes) != struct.calcsize(fmt):
                raise ValueError("Truncated NPY length")
            length = struct.unpack(fmt, length_bytes)[0]
            if length > 65536:
                raise ValueError("NPY header exceeds audit limit")
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError("Truncated NPY header")
            header = ast.literal_eval(raw.decode("utf-8" if version[0] == 3 else "latin1"))
            shape = header["shape"]
            dtype = header["descr"]
            if not isinstance(shape, tuple) or len(shape) != 2 or any(
                type(n) is not int or n <= 0 for n in shape
            ):
                raise ValueError("Expected positive (samples, channels) shape")
            match = re.fullmatch(r"[<>=|]?[fiu](1|2|4|8)", dtype) if isinstance(dtype, str) else None
            if match is None:
                raise ValueError("Unsupported/non-numeric dtype; never load object arrays")
            expected = shape[0] * shape[1] * int(match.group(1))
            result["header"] = {"shape": shape, "dtype": dtype,
                                "fortran_order": header["fortran_order"]}
            result["payload_size_matches"] = path.stat().st_size - stream.tell() == expected
        stem = path.name.removesuffix("_emg.npy")
        if not stem.isdecimal() or not path.name.endswith("_emg.npy"):
            raise ValueError("Expected numeric_id_emg.npy for paired metadata")
        metadata = path.with_name(f"{stem}_info.json")
        if metadata.stat().st_size > 65536:
            raise ValueError("Metadata exceeds audit limit")
        info = json.loads(metadata.read_text(encoding="utf-8"))
        transcript = info.get("text")
        result["reference_text"] = transcript if isinstance(transcript, str) else None
        result["has_reference_text"] = isinstance(transcript, str) and bool(transcript.strip())
        result["audio"] = inspect_asset(path.with_name(f"{stem}_audio_clean.flac"))
        result["neighbors"] = {
            str(offset): inspect_asset(path.with_name(f"{int(stem) + offset}_emg.npy"))
            for offset in (-1, 1)
        }
        result["sample_rate"] = "not_established_from_header"
        result["preprocessing_parity"] = "not_tested"
    except (OSError, ValueError, SyntaxError, KeyError, TypeError, AttributeError) as error:
        result["recording_error"] = str(error)
    return result


def audit(repo: Path, checkpoint: Path | None, emg_file: Path | None) -> dict[str, Any]:
    sources = {name: inspect_source(repo / name)
               for name in ("helpers.py", "architecture.py", "read_emg.py")}
    blockers = [
        "Checkpoint/configuration compatibility is unverified.",
        "Standalone preprocessing parity with training is unverified.",
        "Decoded transcript correctness, CPU inference and optional audio are unverified.",
    ]
    for name, result in sources.items():
        if "error" in result:
            blockers.append(f"Cannot parse {name}")
    if sources["helpers.py"]["cuda_calls"]:
        blockers.append("helpers.py has explicit .cuda() calls; CPU fallback unverified.")
    assets = {"checkpoint": inspect_checkpoint(checkpoint), "emg_file": inspect_recording(emg_file),
              "normalizers": inspect_asset(repo / "normalizers.pkl")}
    if assets["checkpoint"].get("adjacent_config", {}).get("content_status") == "empty":
        blockers.append("Checkpoint's adjacent hparams.yaml is empty; exact training config missing.")
    for name, error_key in (("checkpoint", "container_error"), ("emg_file", "recording_error")):
        if error_key in assets[name]:
            blockers.append(f"{name}: {assets[name][error_key]}")
    if emg_file is not None and not assets["emg_file"].get("has_reference_text"):
        blockers.append("No nonempty reference transcript verified for recording.")
    if assets["emg_file"].get("payload_size_matches") is False:
        blockers.append("Recording payload size does not match NPY header.")
    for name in ("checkpoint", "emg_file"):
        if assets[name]["status"] != "present_unvalidated":
            blockers.append(f"{name}: {assets[name]['status']}")
    return {"schema_version": 1, "scope": "MONA EMG readiness, not EEG inference",
            "ready_for_verified_inference": False, "sources": sources,
            "assets": assets, "blockers": blockers,
            "limitations": "No model execution, compatibility test, WER or latency measurement."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--emg_file", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.repo, args.checkpoint, args.emg_file), indent=2))
    return 2  # Never signal verified inference from a static audit.


if __name__ == "__main__":
    raise SystemExit(main())
