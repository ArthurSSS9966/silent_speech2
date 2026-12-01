"""Supervise one frozen latency validation without importing CUDA in the parent."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def workspace_path(value: Path) -> Path:
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("All diagnostic paths must remain in this workspace")
    return path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def verify_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report["complete"] or not report["passed"] or not report["gates"] or not all(report["gates"].values()):
        raise ValueError("No complete passed accuracy report")
    for name, expected in report["protected_artifacts"].items():
        artifact = Path(name)
        if not artifact.is_absolute():
            artifact = ROOT / artifact
        if digest(artifact) != expected:
            raise ValueError(f"Frozen validation artifact changed: {name}")
    return report


def run_child(command: list[str], stem: Path, receipt: dict, key: str,
              deadline_seconds: float, startup_seconds: float | None = None) -> int:
    """Keep the original process handle; terminate no process found by PID search."""
    stdout, stderr = Path(str(stem) + ".stdout.log"), Path(str(stem) + ".stderr.log")
    with stdout.open("xb") as output, stderr.open("xb") as errors:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=errors,
                                   creationflags=flags)
        state = dict(pid=process.pid, command=command, utc_start=now(), stdout=str(stdout),
                     stderr=str(stderr), exit_confirmed=False)
        receipt[key] = state
        save(Path(receipt["receipt_path"]), receipt)
        print(json.dumps(dict(stage=key, **state)), flush=True)
        started, initialized = time.monotonic(), False
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if startup_seconds is not None and not initialized:
                    text = stdout.read_text(encoding="utf-8", errors="replace")
                    initialized = '"stage": "warmup"' in text or '"stage": "paced_replay"' in text
                if elapsed > deadline_seconds or (startup_seconds is not None and not initialized
                                                  and elapsed > startup_seconds):
                    state["timeout"] = "startup" if not initialized and startup_seconds else "total"
                    process.kill()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        state["exit_confirmed"] = False
                    raise TimeoutError(f"Owned {key} exceeded its deadline; no automatic retry")
                time.sleep(.5)
            state["exit_confirmed"] = True
            state["returncode"] = process.returncode
            return process.returncode
        finally:
            state.update(utc_end=now(), elapsed_seconds=time.monotonic() - started,
                         exit_confirmed=process.poll() is not None)
            save(Path(receipt["receipt_path"]), receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("confirm", "replay"))
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log-stem", type=Path, required=True)
    args = parser.parse_args()
    selection, output, stem = (workspace_path(p) for p in (args.selection, args.output, args.log_stem))
    receipt_path = Path(str(stem) + ".receipt.json")
    if output.exists() or any(stem.parent.glob(stem.name + ".*")):
        parser.error("Use new output and log paths; preserve every previous attempt")
    stem.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(mode=args.mode, utc_start=now(), output=str(output), receipt_path=str(receipt_path),
                   parent_pid=os.getpid(), status="preflight", selection_sha256=digest(selection),
                   supervisor_sha256=digest(Path(__file__)), training_launched=False,
                   test_access=False, live_qualified=False)
    with receipt_path.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2)
    try:
        selected_report = verify_report(selection)
        receipt["protected_artifacts_checked"] = len(selected_report["protected_artifacts"])
        executable = str(ROOT / ".conda/mona_train/python.exe")
        if args.mode == "confirm":
            command = [executable, "-u", "scripts/validate_predictive_latency.py", "confirm",
                       "--selection", str(selection.parent), "--output", str(output)]
        else:
            if args.confirmation is None:
                raise ValueError("Replay requires frozen confirmation evidence")
            confirmation = workspace_path(args.confirmation)
            report = verify_report(confirmation)
            if report["selection_sha256"] != digest(selection):
                raise ValueError("Confirmation does not match the calibration")
            command = [executable, "-u", "scripts/replay_latency_candidate.py", "--selection", str(selection),
                       "--confirmation", str(confirmation), "--output", str(output)]
        probe = [executable, "-u", "scripts/cuda_readiness_probe.py", "torch"]
        if run_child(probe, Path(str(stem) + ".probe"), receipt, "probe", 30) != 0:
            raise RuntimeError("CUDA readiness operation failed; no validation dispatched")
        receipt["status"] = "running"
        code = run_child(command, stem, receipt, "validation", 1800, 240)
        if code != 0:
            raise RuntimeError(f"Validation process returned {code}")
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        receipt.update(status="passed" if report["passed"] else "gate-failed",
                       report_sha256=digest(output / "report.json"), gates=report["gates"])
        if not report["complete"] or not report["passed"] or not all(report["gates"].values()):
            raise ValueError("Validation gate failed; no retry or promotion is authorized")
    except Exception as error:
        if receipt["status"] != "gate-failed":
            receipt["status"] = "failed"
        receipt["error"] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        receipt["utc_end"] = now()
        save(receipt_path, receipt)
        print(json.dumps(dict(stage="supervisor_complete", status=receipt["status"], receipt=str(receipt_path))), flush=True)


if __name__ == "__main__":
    main()
