"""Evidence-gated future live activation; never fabricate hardware acceptance."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from mona_runtime.assets import sha256
from mona_runtime.stream import InputContract


def verify_live_evidence(bundle: dict, directory: Path) -> None:
    evidence = bundle.get("live_evidence", {})
    if (bundle.get("preprocessing") != "causal-v1" or evidence.get("schema") != 1
            or evidence.get("type") != "mona-live-qualification" or evidence.get("passed") is not True
            or evidence.get("checkpoint_sha256") != bundle["assets"]["checkpoint"]["sha256"]
            or evidence.get("mode") != "live" or len(set(evidence.get("independent_sessions", []))) < 2):
        raise ValueError("Independent real-device qualification evidence is required")
    contract = InputContract(**evidence["input_contract"])
    if contract.mode != "live" or not contract.device_qualified:
        raise ValueError("Device contract is not qualified")
    metrics = evidence["metrics"]
    if not (0 <= metrics["silent_wer"] <= .30 and metrics["utterances"] >= 100
            and 0 <= metrics["partial_p95_ms"] <= 500 and 0 <= metrics["final_p95_ms"] <= 1500
            and 0 <= metrics["audible_start_p95_ms"] <= 2500 and metrics["sustained_minutes"] >= 30
            and evidence.get("audible_onset_measurement") in {"loopback", "external-recording"}):
        raise ValueError("Live acceptance thresholds not met")
    if not evidence.get("artifacts"):
        raise ValueError("Qualification needs raw evaluation/capture/timing artifact references")
    for asset in evidence["artifacts"]:
        path = Path(asset["path"])
        if not path.is_absolute():
            path = directory / path
        if not path.is_file() or sha256(path) != asset["sha256"]:
            raise ValueError("Qualification artifact missing or changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.parent.resolve() != args.bundle.parent.resolve():
        parser.error("Use a new manifest filename within the existing immutable asset bundle")
    bundle = deepcopy(json.loads(args.bundle.read_text()))
    bundle["live_evidence"] = json.loads(args.evidence.read_text())
    bundle["live_qualified"] = True
    verify_live_evidence(bundle, args.bundle.parent)
    bundle["qualification"] = "evidence-gated-personal-device-qualified"
    args.output.write_text(json.dumps(bundle, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
