"""Select on one development slice and confirm once on disjoint prompt groups."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.error_analysis import align_errors, summarize
from mona_runtime.phone_decoder import PhoneDecoder


def split_group(text: str, seed: int, fraction: float) -> str:
    key = " ".join(text.lower().split())
    value = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 2 ** 32
    return "calibration" if value < fraction else "confirmation"


def paired_interval(baseline: list[dict], candidate: list[dict], seed: int, replicates: int) -> dict:
    if [r["id"] for r in baseline] != [r["id"] for r in candidate]:
        raise ValueError("Paired bootstrap IDs differ")
    differences = np.array([a["edits"] - b["edits"] for a, b in zip(candidate, baseline)])
    denominators = np.array([r["reference_phones"] for r in baseline])
    rng = np.random.default_rng(seed)
    selections = rng.integers(len(baseline), size=(replicates, len(baseline)))
    values = differences[selections].sum(1) / denominators[selections].sum(1)
    return {"method": "paired utterance bootstrap within one development session, not cross-session uncertainty",
            "replicates": replicates, "seed": seed, "candidate_minus_baseline_95_interval": np.quantile(values, [.025, .975]).tolist()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("prepared/per-diagnostics-20261023-v1/index.json"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/per-improvement-protocol-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite an improvement decision")
    protocol = json.loads(args.protocol.read_text())
    index = json.loads(args.index.read_text())
    tokens = json.loads(Path("prepared/mona-data-v1/manifest.json").read_text())["tokens"]
    dev = [r for r in index["records"] if r["role"] == "dev"]
    samples = {r["id"]: np.load(r["cache"], allow_pickle=False)["log_probs"] for r in dev}
    calibration = [r for r in dev if split_group(r["text"], protocol["seed"], protocol["calibration_fraction"]) == "calibration"]
    confirmation = [r for r in dev if r not in calibration]

    def evaluate(rows: list[dict], decoder: PhoneDecoder) -> list[dict]:
        result = []
        for row in rows:
            predicted = decoder(samples[row["id"]])
            counts = align_errors(row["reference"], predicted)
            counts.pop("operations")
            result.append({"id": row["id"], "predicted": predicted, **counts})
        return result

    baseline_decoder = PhoneDecoder(tokens)
    baseline_calibration = evaluate(calibration, baseline_decoder)
    trials = []
    for mode in protocol["decoder_modes"]:
        for penalty in protocol["blank_penalties"]:
            decoder = PhoneDecoder(tokens, mode, penalty, protocol["beam_size"])
            result = evaluate(calibration, decoder)
            row = {"mode": mode, "blank_penalty": penalty, "calibration": summarize(result)}
            trials.append(row)
            print(json.dumps(row), flush=True)
    selected = min(trials, key=lambda r: (r["calibration"]["per"], r["blank_penalty"], r["mode"]))
    decoder = PhoneDecoder(tokens, selected["mode"], selected["blank_penalty"], protocol["beam_size"])
    baseline_confirm = evaluate(confirmation, baseline_decoder)
    candidate_confirm = evaluate(confirmation, decoder)
    candidate_all = evaluate(dev, decoder)
    baseline_all = evaluate(dev, baseline_decoder)
    interval = paired_interval(baseline_confirm, candidate_confirm, protocol["seed"], protocol["bootstrap_replicates"])
    baseline_cal = summarize(baseline_calibration)
    baseline_confirmation = summarize(baseline_confirm)
    candidate_confirmation = summarize(candidate_confirm)
    gates = {"calibration_improvement": baseline_cal["per"] - selected["calibration"]["per"] >= protocol["minimum_calibration_per_improvement"],
             "confirmation_improvement": baseline_confirmation["per"] - candidate_confirmation["per"] >= protocol["minimum_confirmation_per_improvement"],
             "confirmation_paired_interval": interval["candidate_minus_baseline_95_interval"][1] < 0,
             "confirmation_nonempty": candidate_confirmation["empty"] == 0,
             "confirmation_diverse": candidate_confirmation["unique_predictions"] >= .9 * len(confirmation)}
    report = {"passed": all(gates.values()), "gates": gates, "selected": selected,
        "source_sha256": {str(path): sha256(path) for path in (Path(__file__),
            Path("mona_runtime/phone_decoder.py"), Path("mona_runtime/error_analysis.py"))},
        "protocol_sha256": sha256(args.protocol), "index_sha256": sha256(args.index),
        "calibration_ids": [r["id"] for r in calibration], "confirmation_ids": [r["id"] for r in confirmation],
        "trials_calibration_only": trials, "baseline_calibration": baseline_cal,
        "baseline_confirmation": baseline_confirmation, "candidate_confirmation": candidate_confirmation,
        "baseline_all": summarize(baseline_all), "candidate_all": summarize(candidate_all),
        "confirmation_interval": interval, "confirmation_rows": candidate_confirm,
        "test_access": False, "full_training_launched": False,
        "scope": protocol["confirmation_warning"], "model_unchanged": True}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "selected": selected,
                      "baseline_confirmation": baseline_confirmation,
                      "candidate_confirmation": candidate_confirmation, "interval": interval}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
