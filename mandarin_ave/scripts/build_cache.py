"""Build the raw and cleaned EMG caches from the downloaded archives.

Usage (run with ``python -I`` because the archives are third-party files):
    python -I scripts/build_cache.py --root ../Dataset/AVE-Speech --out ../Dataset/AVE-Speech-cache
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mandarin_ave.data import build_raw_cache, clean, clean_filter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = build_raw_cache(args.root, args.out)
    raw = np.load(args.out / "emg_raw.npy", mmap_mode="r")
    cleaned = np.lib.format.open_memmap(args.out / "emg_clean_v1.npy", mode="w+",
                                        dtype=np.float32, shape=raw.shape)
    sos = clean_filter()
    for start in range(0, len(raw), 2048):
        cleaned[start:start + 2048] = clean(raw[start:start + 2048], sos)
    cleaned.flush()
    manifest["clean_v1"] = {"highpass_hz": 20.0, "notch_hz": "50 and harmonics to 450, Q=30",
                            "zero_phase": True, "standardised": "per recording, per channel",
                            "clip": 20}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "skipped"}, indent=2))
    print("skipped:", len(manifest["skipped"]), manifest["skipped"][:5])


if __name__ == "__main__":
    main()
