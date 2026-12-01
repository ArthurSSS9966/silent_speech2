"""Freeze an isolated continuous run using only the existing development fixtures."""

import argparse
import json
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256


def prepare(output: Path, seconds: int, speech_policy: str = "ordered") -> dict:
    source = Path("prepared/browser-e2e-20261026-v2")
    previous = json.loads((source / "manifest.json").read_text())
    passed = json.loads((source / "result-v2.json").read_text())
    if not passed["passed"] or not all(passed["gates"].values()):
        raise ValueError("Prior development browser gate must pass")
    if seconds not in (120, 1800):
        raise ValueError("Only a 120s integration pilot or fixed 1800s qualification")
    if speech_policy not in {"ordered", "latest"}:
        raise ValueError("Unknown speech policy")
    protocol = {"duration_seconds": seconds, "speech_policy": speech_policy,
                "gap_seconds": 0.5, "packet_samples": 50,
                "maximum_records": 1000, "max_pending_packets": 8,
                "producer_lateness_seconds": 0.25, "partial_p95_seconds": 0.5,
                "final_p95_seconds": 1.5, "audio_output_p95_seconds": 2.5,
                "max_playback_queue": 8, "drain_seconds": 45,
                "input_policy": "fixed clock, no per-packet ACK or playback wait",
                "test_access": False, "training_allowed": False,
                "automatic_replacement": False}
    protected = {}
    paths = [source / "manifest.json", source / "result-v2.json", Path(previous["candidate"]),
             Path("prepared/review-w07-20261108/submission.json")]
    paths += [Path(p) for p in ("mona_runtime/service.py", "mona_runtime/tts.py",
        "mona_runtime/persistent_tts.py", "mona_runtime/sapi_worker.ps1",
        "mona_runtime/continuous_service.py", "mona_runtime/web/index.html",
        "mona_runtime/web/latest-speech.js",
        "mona_runtime/web/continuous-client.js", "mona_runtime/web/e2e-audio-worklet.js",
        "scripts/prepare_continuous_e2e.py", "scripts/score_continuous_e2e.py",
        "scripts/run_continuous_e2e.py")]
    records = []
    for i, record in enumerate(previous["records"]):
        fixture = (source / "fixtures" / f"{i:02d}.json").resolve()
        if sha256(fixture) != record["fixture_sha256"]:
            raise ValueError("Original fixture changed")
        observation = json.loads((source / "observations" / f"{i:02d}.json").read_text())
        final = [e for e in observation["events"] if e["type"] == "final"]
        records.append({**record, "fixture": str(fixture), "expected_text": final[0]["text"]})
        paths.extend([fixture, source / "observations" / f"{i:02d}.json"])
    for path in paths:
        protected[str(path.resolve())] = sha256(path)
    output.mkdir(parents=True, exist_ok=False)
    (output / "observations").mkdir()
    manifest = {"candidate": previous["candidate"], "protected": protected, "records": records,
                "token": secrets.token_hex(24), "protocol": protocol,
                "scope": "Repeated frozen development cohort, not independent accuracy or live capture"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"output": str(output), "seconds": seconds, "records": len(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, choices=(120, 1800), default=1800)
    parser.add_argument("--speech-policy", choices=("ordered", "latest"), default="ordered")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.seconds, args.speech_policy)))
