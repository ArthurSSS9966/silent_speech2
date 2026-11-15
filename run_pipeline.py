"""Replay a raw NPY recording through the same local text-and-speech service."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

import numpy as np

from mona_runtime.replay import run
from mona_runtime.stream import InputContract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npy", type=Path, required=True)
    parser.add_argument("--sample-rate", type=float, default=1000.0)
    parser.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    if args.report.exists() or args.npy.stat().st_size > 128 * 1024 * 1024:
        parser.error("Choose a new report path and a bounded raw NPY recording")
    if args.play and sys.platform != "win32":
        parser.error("Use the browser audio player on non-Windows hosts")
    x = np.load(args.npy, allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        parser.error("Expected finite eight-channel raw EMG; object arrays are prohibited")
    fixture = {"contract": InputContract(sample_rate=args.sample_rate).to_dict(), "samples": x.tolist()}
    report = asyncio.run(run(args.url, fixture, 128, True, 1, 0, args.play))
    report["source_recording"] = str(args.npy.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"text": report["results"][-1]["final_text"], "live": False,
                      "stage_timings": report["stage_p50_p95_seconds"]}))


if __name__ == "__main__":
    main()
