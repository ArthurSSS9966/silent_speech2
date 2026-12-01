"""Read-only development signal audit without model inference or audio access."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256
from mona_runtime.frontend import BufferedFrontendConfig, BufferedOfflinePreprocessor, normalize, training_filters
from mona_runtime.stream import CausalPreprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("prepared/frontend-isolation-20261026-v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous evidence")
    index = json.loads((args.cache / "index.json").read_text())
    seal = json.loads((args.cache / "seal.json").read_text())
    if not index["complete"] or seal["index_sha256"] != sha256(args.cache / "index.json"):
        raise ValueError("Unsealed diagnostic cache")
    for name, digest in index["protected_artifacts"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Protected artifact changed: {name}")
    manifest = json.loads(Path("prepared/mona-data-v1/manifest.json").read_text())
    root = Path(os.environ.get("MONA_EMG_ROOT", manifest["emg_root"]))
    geometry = index["frontend"]
    config = BufferedFrontendConfig(**{k: geometry[k] for k in (
        "core_samples", "left_samples", "right_samples", "initial_crop")})
    packet_timings, flush_timings, rows = [], [], []
    for entry in index["records"]:
        if entry["role"] != "dev":
            raise ValueError("Only development EMG is allowed")
        relative = Path(entry["id"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe source path")
        path = root / relative.parent / (relative.stem.removesuffix("_info") + "_emg.npy")
        if sha256(path) != entry["source_emg_sha256"]:
            raise ValueError("Raw development EMG changed")
        x = np.load(path, allow_pickle=False)
        old = CausalPreprocessor()
        same_forward = signal.sosfilt(old.sos[:-3], x, axis=0)
        original_order = training_filters(x, zero_phase=False)
        normalized_sos, normalized_ba = normalize(same_forward), normalize(original_order)
        forward_difference = np.max(np.abs(normalized_sos - normalized_ba))
        one = BufferedOfflinePreprocessor(config=config)
        reference = np.concatenate([one.process(x), one.flush()])
        chunked = BufferedOfflinePreprocessor(config=config)
        pieces = []
        for start in range(0, len(x), 100):
            before = time.perf_counter()
            pieces.append(chunked.process(x[start:start + 100]))
            packet_timings.append(time.perf_counter() - before)
        before = time.perf_counter()
        pieces.append(chunked.flush())
        flush_timings.append(time.perf_counter() - before)
        got = np.concatenate(pieces)
        np.testing.assert_array_equal(got, reference)
        # A fixed absolute cap below one float32 ULP near the scale limit rejects
        # equivalent filters. Use the same magnitude-aware check as the unit test.
        np.testing.assert_allclose(normalized_sos, normalized_ba, rtol=1e-6, atol=1e-6)
        rows.append(dict(id=entry["id"], source_sha256=entry["source_emg_sha256"],
                         forward_sos_order_max_abs=float(forward_difference),
                         forward_sos_order_equivalent=True,
                         chunk_invariant=True, maximum_buffer_samples=chunked.maximum_buffer_samples))
    result = dict(passed=True, development_recordings=len(rows), rows=rows,
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  max_forward_sos_order_difference=max(r["forward_sos_order_max_abs"] for r in rows),
                  max_buffer_samples=max(r["maximum_buffer_samples"] for r in rows),
                  packet_size=100, packet_period_seconds=.1,
                  process_seconds_p50_p95=np.quantile(packet_timings, [.5, .95]).tolist(),
                  flush_seconds_p50_p95=np.quantile(flush_timings, [.5, .95]).tolist(),
                  frontend=config.to_dict(), index_sha256=seal["index_sha256"],
                  source_sha256={p: sha256(Path(p)) for p in (
                      "mona_runtime/frontend.py", "scripts/audit_frontend_signals.py")},
                  limitations="CPU processing timings exclude declared lookahead, model, decoder, transport and TTS.",
                  test_access=False, training_launched=False, live_qualified=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
