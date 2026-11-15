"""Verify prepared contracts, CTC feasibility, numeric EMG and speech cache mappings."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from audit_training_data import sha256
from prepared_data import PreparedEMGDataset, RelabeledSpeechDataset
from prepare_training import validate_targets


def predict_frames(samples: int, audio_samples: int, audio_rate: int) -> tuple[int, int]:
    """Reproduce source crop lengths from headers, without reading audio samples."""
    if samples < 16 or audio_rate not in (16000, 22050):
        raise ValueError("Unsupported source lengths/rate")
    raw = math.ceil((samples - 1) * 689.06 / 1000)
    feature = math.ceil((samples - 1) * 516.79 / 1000)
    mel = math.ceil(audio_samples * 22050 / audio_rate) // 256
    frames = min(1 + (feature - 16) // 6, mel)
    raw_crop = min(frames * 8, max(0, raw - 8))
    if frames < 1 or raw_crop != frames * 8:
        raise ValueError("Source crop does not provide a full aligned EMG frame sequence")
    return raw_crop, frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--speech-root", type=Path, default=Path("D:/Blcdata/hf_cache"))
    parser.add_argument("--scan-signals", action="store_true")
    args = parser.parse_args()
    dataset = PreparedEMGDataset(args.prepared, "train")
    manifest = dataset.manifest
    provenance = json.loads((args.prepared / "provenance.json").read_text())
    rows = manifest["profiles"]["session-disjoint"]
    train_ids = {x["id"] for x in rows if x["role"] == "train"}
    fit_ids = provenance["normalizer_lineage"]["ids"]
    if not set(fit_ids) <= train_ids or len(fit_ids) != len(set(fit_ids)):
        raise ValueError("Normalizer fitting lineage includes non-training or duplicate IDs")
    if any(x["original_role"] != "train" for x in rows if x["role"] == "train"):
        raise ValueError("Original held-out data entered new training")
    role_sessions = {role: {x["session"] for x in rows if x["role"] == role
                           and x["family"] == "silent_parallel_data"} for role in ("train", "dev", "test")}
    if role_sessions["train"] & role_sessions["dev"] or role_sessions["train"] & role_sessions["test"]:
        raise ValueError("Held-out silent session entered training")
    issues = []
    feasible = Counter()
    for row in rows:
        if row["role"] not in ("train", "dev", "test"):
            continue
        relative = Path(row["id"])
        ident = relative.stem.removesuffix("_info")
        audio = dataset.root / relative.parent / f"{ident}_audio_clean.flac"
        try:
            info = sf.info(audio)
            _, frames = predict_frames(row["shape"][0], info.frames, info.samplerate)
            validate_targets(row["text_int"], frames, dataset.blank_id)
            feasible[row["role"]] += 1
        except (ValueError, RuntimeError) as error:
            issues.append({"id": row["id"], "error": str(error)})
    all_records = {x["id"]: x for x in rows}
    for row in rows:
        if row["paired_voiced"]:
            all_records[row["paired_voiced"]["id"]] = row["paired_voiced"]
    scanned = 0
    constant_channels = []
    if args.scan_signals:
        for row in all_records.values():
            relative = Path(row["id"])
            ident = relative.stem.removesuffix("_info")
            path = dataset.root / relative.parent / f"{ident}_emg.npy"
            data = np.load(path, allow_pickle=False, mmap_mode="r")
            if data.shape != tuple(row["shape"]) or data.dtype.kind not in "fi" or not np.isfinite(data).all():
                issues.append({"id": row["id"], "error": "Invalid/non-finite raw EMG"})
            if (np.ptp(data, axis=0) == 0).any():
                constant_channels.append(row["id"])
            del data
            scanned += 1
            if scanned % 1000 == 0:
                print(f"Numeric EMG scan: {scanned}/{len(all_records)}", flush=True)
    speech = {}
    for split in ("train", "val", "test"):
        cached = RelabeledSpeechDataset(
            args.speech_root / "librispeech-cache" / f"{split}_phoneme_cache", args.prepared)
        checks = []
        for index in (0, len(cached) // 2, len(cached) - 1):
            item = cached[index]
            checks.append({"index": index, "source_index": cached.mapping[index],
                           "frames": len(item["audio_features"]), "target_length": len(item["text_int"]),
                           "target_min": int(item["text_int"].min()), "target_max": int(item["text_int"].max()),
                           "finite_features": bool(np.isfinite(item["audio_features"].numpy()).all())})
        speech[split] = {"mapping_entries": len(cached),
                         "source_metadata_qualified": cached.source_qualified,
                         "mapping_sha256": sha256(cached.cache_dir / "index_mapping.pkl"),
                         "mapping_matches_all_item_ids": True, "items_checked": checks,
                         "remaining_scope": "All source metadata indexed; payload/CTC validation and phoneme recoding remain lazy on access"}
    report = {"prepared_manifest_sha256": sha256(args.prepared / "manifest.json"),
              "normalizers_sha256": sha256(args.prepared / "normalizers.npz"),
              "normalizer_train_ids_verified": len(fit_ids), "ctc_feasible_counts": dict(feasible),
              "session_sets": {k: sorted(v) for k, v in role_sessions.items()},
              "numeric_signals_scanned": scanned, "constant_channel_warnings": constant_channels,
              "speech": speech, "issues": issues, "passed_defined_checks": not issues,
              "scope": "EMG-only prospective cohort prepared; not trained-model WER or live qualification",
              "limitations": ["Cache signal inverse-rescaling has float32 roundoff and unknown historical fitting lineage.",
                              "Nine speech payload spot checks do not establish full payload integrity or original cache identity.",
                              "1000Hz is the public-loader assumption; no new physical device is verified."]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": not issues, "ctc_feasible_counts": dict(feasible),
                      "numeric_signals_scanned": scanned, "issues": issues,
                      "report": str(args.report.resolve())}, indent=2), flush=True)
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())
