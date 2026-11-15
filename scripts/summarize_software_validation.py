"""Verify local evidence and produce an honest, hash-bound software handoff."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mona_runtime.assets import sha256
from mona_runtime.training import MONATrainingModule, TrainingDataset


def read_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def replay_summary(relative: str) -> dict:
    report = read_json(relative)
    assert report["mode"] == "replay" and not report["live_qualified"]
    assert report["duplicate_final_events"] == 0
    assert all(r["audio_valid"] and r["audio_nonzero"] for r in report["results"])
    return {key: report[key] for key in (
        "mode", "cycles", "wall_seconds", "duplicate_final_events", "stage_p50_p95_seconds"
    )} | {"final_text": report["results"][-1]["final_text"],
         "final_events": report["results"][-1]["final_events"],
         "audio_count": report["results"][-1]["audio_count"],
         "phrase_timings": report["results"][-1]["phrase_timings"], "report": relative}


def resume_summary() -> dict:
    paths = ["prepared/unified-cli-smoke/checkpoints/last.ckpt",
             "prepared/unified-cli-resume/checkpoints/last.ckpt"]
    saved = [torch.load(ROOT / p, map_location="cpu", weights_only=True) for p in paths]
    rows = []
    for path, checkpoint in zip(paths, saved):
        steps = sorted({int(v["step"]) for v in checkpoint["optimizer_states"][0]["state"].values()})
        scheduler_step = checkpoint["lr_schedulers"][0]["last_epoch"]
        assert steps == [checkpoint["global_step"]] and scheduler_step == checkpoint["global_step"]
        assert {"torch", "numpy", "python", "cuda"} <= checkpoint["rng_state"].keys()
        rows.append({"path": path, "sha256": sha256(ROOT / path),
                     "global_step": checkpoint["global_step"], "optimizer_steps": steps,
                     "scheduler_step": scheduler_step, "rng_keys": list(checkpoint["rng_state"])})
    assert rows[0]["global_step"] == 4 and rows[1]["global_step"] == 6
    checkpoint = saved[1]
    parameters = checkpoint["hyper_parameters"]
    data = TrainingDataset(ROOT / "prepared/mona-data-v1", "dev", parameters["config"], 1)
    example = data[0]
    predictions, draws = [], []
    for _ in range(2):
        model = MONATrainingModule(**parameters).eval()
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.on_load_checkpoint(checkpoint)
        draws.append((random.random(), float(np.random.random()), float(torch.rand(()))))
        x, lengths = model._pad([example["raw_emg"]], parameters["config"]["window_samples"])
        with torch.inference_mode():
            predictions.append(model.network(x, lengths))
    assert draws[0] == draws[1]
    assert torch.equal(predictions[0], predictions[1])
    return {"checkpoints": rows, "fixed_dev_id": data.rows[0]["id"],
            "strict_reload_fixed_batch_identical": True, "rng_draws_identical": True,
            "cuda_rng_restore_exercised": False}


def environment(python: Path) -> dict:
    check = subprocess.run([str(python), "-m", "pip", "check"], text=True,
                           capture_output=True, check=True)
    code = ("import json,sys,torch,torchaudio,pytorch_lightning; "
            "print(json.dumps(dict(python=sys.version.split()[0],torch=torch.__version__,"
            "torchaudio=torchaudio.__version__,cuda_binaries=torch.version.cuda,"
            "lightning=pytorch_lightning.__version__)))")
    versions = json.loads(subprocess.check_output([str(python), "-c", code], text=True))
    return {**versions, "pip_check": check.stdout.strip(), "gpu_training_launched": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--docker-report", default="reports/final-docker-raw-v2.json")
    parser.add_argument("--docker-receipt", default="reports/docker-verified-receipt.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve prior evidence; choose a new summary path")
    torch.set_num_threads(4)
    test_file = "reports/software-tests-final.stderr.txt"
    tests = (ROOT / test_file).read_text(encoding="utf-8-sig")
    match = re.search(r"Ran (\d+) tests", tests)
    assert match and tests.rstrip().endswith("OK")
    client = subprocess.check_output(["node", "tests/test_client.cjs"], cwd=ROOT, text=True).strip()
    diagnostic = read_json("prepared/causal-overfit-v1/report.json")
    assert diagnostic["passed"] and diagnostic["reload_predictions_identical"]
    assert diagnostic["final"]["training_phone_error"] <= .05
    soak = read_json("reports/software-soak-30min.json")
    assert soak["wall_seconds"] >= 1800 and soak["duplicate_final_events"] == 0
    assert all(r["audio_valid"] and r["audio_nonzero"] for r in soak["results"])
    dev = read_json("reports/software-dev-evaluation.json")
    repeat = read_json("reports/software-dev-repeat.json")
    assert dev["split"] == repeat["split"] == "dev"
    fields = ("id", "reference", "hypothesis", "phone_ids", "word_edits", "phone_edits")
    assert [[r[k] for k in fields] for r in dev["rows"]] == [[r[k] for k in fields] for r in repeat["rows"]]
    assert dev["aggregate"] == repeat["aggregate"]
    report_paths = [test_file, "prepared/causal-overfit-v1/report.json",
                    "reports/software-soak-30min.json", "reports/software-dev-evaluation.json",
                    "reports/software-dev-repeat.json", "reports/final-host-raw-v2.json",
                    "reports/final-long-raw-v2.json", args.docker_report,
                    args.docker_receipt, "prepared/release-raw-diagnostic-v2/bundle.json"]
    sources = sorted((ROOT / "mona_runtime").rglob("*.py")) + [ROOT / p for p in (
        "icml_models.py", "run_pipeline.py", "Dockerfile.runtime", ".dockerignore",
        "mona_cpu.py", "transformer.py", "kenlm_adapter.py", "prepared_data.py",
        "mona_runtime/web/index.html", "tests/test_client.cjs",
        "scripts/summarize_software_validation.py")]
    receipt = read_json(args.docker_receipt)
    assert receipt["health"] == "healthy" and receipt["pip_check"] == "No broken requirements found."
    bundle = read_json("prepared/release-raw-diagnostic-v2/bundle.json")
    assert not bundle["live_qualified"]
    report = {
        "schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Hardware-independent software integration; not independent model-quality acceptance",
        "tests": {"python_count": int(match[1]), "python_passed": True,
                  "client_logic": client, "real_browser_visual_autoplay_verified": False},
        "resume": resume_summary(),
        "environments": {"cpu": environment(ROOT / ".conda/mona_minimal/python.exe"),
                         "cuda": environment(ROOT / ".conda/mona_train/python.exe")},
        "causal_diagnostic": {"steps": diagnostic["completed_steps"],
            "training_per": diagnostic["final"]["training_phone_error"],
            "utterances": diagnostic["final"]["nonempty_count"],
            "checkpoint_sha256": diagnostic["checkpoint_sha256"], "window_samples": bundle["window_samples"]},
        "raw_host": replay_summary("reports/final-host-raw-v2.json"),
        "raw_multi_window": replay_summary("reports/final-long-raw-v2.json"),
        "raw_docker": replay_summary(args.docker_report),
        "docker": receipt,
        "prepared_frontend_soak": {k: soak[k] for k in (
            "mode", "wall_seconds", "cycles", "duplicate_final_events", "processing_p50_p95_seconds")},
        "development_integration_model": {"metrics": dev["aggregate"],
            "repeat_predictions_and_metrics_identical": True, "limited_to_four_examples": True,
            "quality_gate_passed": False},
        "asset_hashes": bundle["assets"],
        "evidence_sha256": {p: sha256(ROOT / p) for p in report_paths},
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
        "full_gpu_training": "Deferred by user; manual launcher only, no scheduler or process termination",
        "live_qualified": False,
        "remaining": ["Full GPU training and independent model-quality acceptance",
            "Real EMG device, calibration, rest/endpoint threshold qualification",
            "Physical audible-onset measurement", "Real-browser visual/mobile/autoplay QA",
            "Exact historical speech-only LibriSpeech mixing/Slurm recipe is not certified"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"python_tests": report["tests"]["python_count"],
                      "raw_text": report["raw_host"]["final_text"], "live_qualified": False}))


if __name__ == "__main__":
    main()
