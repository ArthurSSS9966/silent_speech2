"""Prepare the identical paced cohort as reference-free browser input."""

import argparse
import json
from pathlib import Path
import secrets
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256
from mona_runtime.engine import read_bundle
from mona_runtime.input_contract import InputContract


def main() -> None:
    protocol = json.loads(Path("configs/browser-e2e-v1.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(protocol["output"]))
    args = parser.parse_args()
    root = args.output
    if (root / "manifest.json").exists() or protocol["test_access"] or protocol["training_allowed"]:
        raise ValueError("Use a new reference-free diagnostic output")
    candidate = Path(protocol["candidate"])
    read_bundle(candidate)
    paced = json.loads(Path(protocol["paced_result"]).read_text())
    if not paced["complete"] or not paced["passed"] or not all(paced["gates"].values()):
        raise ValueError("Direct runtime qualification must already pass")
    index = json.loads(Path("prepared/paper-diagnostics-20261026-v2/index.json").read_text())
    source = Path(json.loads(Path("prepared/mona-data-v1/manifest.json").read_text())["emg_root"])
    by_id = {r["id"]: r for r in index["records"]}
    (root / "fixtures").mkdir(parents=True, exist_ok=False)
    (root / "observations").mkdir(exist_ok=False)
    records = []
    for i, ident in enumerate(paced["cohort"]):
        entry = by_id[ident]
        rel = Path(ident)
        if entry["role"] != "dev" or entry["split"] not in {"calibration", "confirmation"} or rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Only the existing development cohort is allowed")
        raw_path = source / rel.parent / (rel.stem.removesuffix("_info") + "_emg.npy")
        if sha256(raw_path) != entry["source_emg_sha256"]:
            raise ValueError("Source EMG changed")
        raw = np.load(raw_path, allow_pickle=False)
        fixture = dict(recording_id=ident, packet_samples=protocol["packet_samples"],
                       contract=InputContract(preprocessing="buffered-extrapolated-v1").to_dict(),
                       samples=raw.tolist(), scope="Reused development EMG replay, not hardware acquisition")
        target = root / "fixtures" / f"{i:02d}.json"
        with target.open("x", encoding="utf-8") as file:
            json.dump(fixture, file)
        records.append(dict(id=ident, split=entry["split"], raw_samples=len(raw), fixture_sha256=sha256(target)))
    manifest = dict(protocol=protocol, run_output=str(root), protocol_sha256=sha256(Path("configs/browser-e2e-v1.json")),
                    candidate=str(candidate.resolve()), candidate_sha256=sha256(candidate),
                    token=secrets.token_hex(24), records=records,
                    source_sha256={p: sha256(Path(p)) for p in ("mona_runtime/web/index.html", "mona_runtime/service.py",
                    "mona_runtime/tts.py", "mona_runtime/browser_e2e.py", "mona_runtime/web/e2e-client.js",
                    "mona_runtime/web/e2e-audio-worklet.js")}, test_access=False, training_launched=False)
    with (root / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    print(json.dumps(dict(prepared=len(records), root=str(root), model_sha256=sha256(candidate))))


if __name__ == "__main__":
    main()
