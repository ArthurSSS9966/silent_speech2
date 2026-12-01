"""Confirm a label-free recording-session gain correction without promoting it."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_cpu import MONACPU
from mona_runtime.signal_calibration import fit_channel_gains, apply_channel_gains
from mona_runtime.error_analysis import summarize, align_errors, greedy_ids
from scripts.calibrate_phone_decoder import split_group, paired_interval


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite a calibration decision")
    torch.set_num_threads(4)
    protocol_path = Path("configs/per-improvement-protocol-v1.json")
    protocol = json.loads(protocol_path.read_text())
    index_path = Path("prepared/per-diagnostics-20261023-v1/index.json")
    index = json.loads(index_path.read_text())
    train = [r for r in index["records"] if r["role"] == "train" and r["family"] == "silent_parallel_data"]
    dev = [r for r in index["records"] if r["role"] == "dev"]
    calibration = [r for r in dev if split_group(r["text"], protocol["seed"], protocol["calibration_fraction"]) == "calibration"]
    confirmation = [r for r in dev if r not in calibration]
    raw = {r["id"]: np.load(r["cache"], allow_pickle=False)["raw"] for r in train + dev}
    gains = fit_channel_gains([raw[r["id"]] for r in train], [raw[r["id"]] for r in calibration],
                             tuple(protocol["channel_gain_range"]))
    path = Path("prepared/causal-primary-stable-20261022-0300/model.pt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = MONACPU(saved["config"]).cuda().eval()
    model.load_state_dict(saved["state_dict"], strict=True)

    def evaluate(rows: list[dict], use_calibration: bool) -> list[dict]:
        results = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(rows), 2):
                entries = rows[start:start + 2]
                arrays = [apply_channel_gains(raw[r["id"]], gains) if use_calibration else raw[r["id"]] for r in entries]
                x = torch.stack([F.pad(torch.from_numpy(a), (0, 0, 0, saved["window_samples"] - len(a))) for a in arrays]).cuda()
                lengths = torch.tensor([len(a) for a in arrays], device="cuda")
                logits = model(x, lengths).float().cpu().numpy()
                for row, pred, a in zip(entries, logits, arrays):
                    predicted = greedy_ids(pred[:len(a) // 8], 40)
                    counts = align_errors(row["reference"], predicted)
                    counts.pop("operations")
                    results.append({"id": row["id"], "predicted": predicted, **counts})
        return results

    base_cal = evaluate(calibration, False)
    candidate_cal = evaluate(calibration, True)
    gates = {"calibration_improvement": summarize(base_cal)["per"] - summarize(candidate_cal)["per"] >= protocol["minimum_calibration_per_improvement"]}
    report = {"gates": gates, "gains": gains.tolist(), "baseline_calibration": summarize(base_cal),
              "candidate_calibration": summarize(candidate_cal), "calibration_ids": [r["id"] for r in calibration],
              "reference_train_ids": [r["id"] for r in train], "model_sha256": sha256(path),
              "protocol_sha256": sha256(protocol_path), "index_sha256": sha256(index_path),
              "source_sha256": {str(p): sha256(p) for p in (Path(__file__), Path("mona_runtime/signal_calibration.py"))},
              "test_access": False, "model_unchanged": True, "deployment_promoted": False,
              "calibration_labels_used_for_gain_fit": False, "confirmation_labels_used_for_fit": False,
              "scope": protocol["confirmation_warning"]}
    if gates["calibration_improvement"]:
        baseline = evaluate(confirmation, False)
        candidate = evaluate(confirmation, True)
        interval = paired_interval(baseline, candidate, protocol["seed"], protocol["bootstrap_replicates"])
        gates.update(confirmation_improvement=summarize(baseline)["per"] - summarize(candidate)["per"] >= protocol["minimum_confirmation_per_improvement"],
                     confirmation_interval=interval["candidate_minus_baseline_95_interval"][1] < 0,
                     nonempty=summarize(candidate)["empty"] == 0)
        report.update(baseline_confirmation=summarize(baseline), candidate_confirmation=summarize(candidate),
                      confirmation_interval=interval, confirmation_rows=candidate)
    report["passed"] = all(gates.values())
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("calibration_ids", "reference_train_ids", "confirmation_rows")}))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
