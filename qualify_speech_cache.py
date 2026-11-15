"""Qualify cache indices against local Arrow metadata and raw-audio spot checks."""

import argparse
import ast
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3

import librosa
import numpy as np
import pyarrow as pa
import soundfile as sf
import torch
from typing import Callable

from audit_training_data import sha256
from safe_assets import read_index_mapping, read_tensor_example, validate_stats
from source_components import REPO, signal_components, text_transform


def classify_omission(utterance: str, chapter: int, skipped: set[int],
                      alignment_roots: list[Path], audio_bytes: Callable[[], bytes]) -> dict:
    """Explain current source-loader failures without inventing historic causes."""
    if chapter in skipped:
        return {"reason": "configured_chapter_exclusion"}
    speaker, chapter_text, _ = utterance.split("-")
    matches = [root / speaker / chapter_text / f"{utterance}.TextGrid"
               for root in alignment_roots
               if (root / speaker / chapter_text / f"{utterance}.TextGrid").is_file()]
    if not matches:
        return {"reason": "missing_alignment"}
    if len(matches) != 1:
        raise ValueError(f"Ambiguous forced alignment: {utterance}")
    path = matches[0]
    result = {"alignment": str(path), "alignment_sha256": sha256(path)}
    info = sf.info(io.BytesIO(audio_bytes()))
    if info.samplerate != 16000 or info.channels != 1:
        raise ValueError(f"Unexpected omitted source audio: {utterance}")
    # Match resampling ceil and the source mel extractor's reflection padding.
    frames = math.ceil(info.frames * 22050 / 16000) // 256
    result["audio_feature_frames"] = frames
    try:
        signal_components()["read_phonemes"](str(path), max_len=frames)
    except (AssertionError, ValueError, KeyError, IndexError) as error:
        result.update(reason="alignment_loader_failure", error_type=type(error).__name__,
                      error=str(error))
    else:
        result["reason"] = "unexplained_legacy_cache_omission"
    return result


def chapter_exclusions() -> set[int]:
    tree = ast.parse((REPO / "cache_dataset_with_attrs_local_version.py").read_text())
    sets = [ast.literal_eval(n.value) for n in ast.walk(tree)
            if isinstance(n, ast.keyword) and n.arg == "skip_chapter_ids"]
    if len(sets) != 3 or any(x != sets[0] for x in sets):
        raise ValueError("Source chapter exclusion policy changed")
    return sets[0]


def feature_check(audio: bytes, cached: dict, old_norm: object) -> dict:
    wave, rate = sf.read(io.BytesIO(audio), dtype="float64")
    if wave.ndim != 1 or rate != 16000:
        raise ValueError("Unexpected LibriSpeech source audio")
    wave = np.clip(librosa.resample(wave, orig_sr=rate, target_sr=22050), -1, 1)
    mel = signal_components()["mel_spectrogram"](
        torch.tensor(wave, dtype=torch.float32).unsqueeze(0), 1024, 80, 22050,
        256, 1024, 0, 8000, center=False).squeeze(0).T.numpy()
    restored = old_norm.inverse(cached["audio_features"].numpy())
    if mel.shape != restored.shape:
        raise ValueError("Raw audio/cache feature shapes differ")
    difference = np.abs(mel - restored)
    result = {"max_absolute_error": float(difference.max()),
              "rms_error": float(np.sqrt(np.mean(difference ** 2))), "frames": len(mel)}
    if result["max_absolute_error"] > 0.001:
        raise ValueError(f"Cached features do not match recovered numeric statistics: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--speech-root", type=Path, default=Path("D:/Blcdata/hf_cache"))
    parser.add_argument("--arrow-root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Verify and resume an existing partial metadata database")
    args = parser.parse_args()
    candidates = list((args.speech_root / "librispeech_asr").rglob("dataset_info.json"))
    if args.arrow_root is None and len(candidates) != 1:
        parser.error("Select --arrow-root explicitly; source metadata is ambiguous")
    root = args.arrow_root or candidates[0].parent
    info = json.loads((root / "dataset_info.json").read_text())
    db_path = args.prepared / "speech-source.sqlite"
    temporary = db_path.with_suffix(".building.sqlite")
    if db_path.exists() or (temporary.exists() and not args.resume):
        parser.error("Source database exists; use --resume only for a partial database")
    torch.set_num_threads(4)
    codec = text_transform()
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    protected = {r["normalized_text"] for r in manifest["profiles"]["session-disjoint"]
                 if r["role"] in {"dev", "test", "reserved_original_holdout"}}
    old = json.loads((args.prepared / "legacy-normalizers.json").read_text())
    old_norm = validate_stats(old["audio_mean"], old["audio_std"], 80)
    skipped = chapter_exclusions()
    connection = sqlite3.connect(temporary)
    connection.execute("CREATE TABLE IF NOT EXISTS sources(split TEXT, idx INTEGER, utterance TEXT, chapter INTEGER, text TEXT, eligible INTEGER, PRIMARY KEY(split,idx))")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT)")
    connection.execute("INSERT OR IGNORE INTO metadata VALUES('contract',?)",
                       (sha256(args.prepared / "provenance.json"),))
    if connection.execute("SELECT value FROM metadata WHERE key='contract'").fetchone()[0] != sha256(args.prepared / "provenance.json"):
        raise ValueError("Partial database belongs to a different prepared contract")
    report = {"dataset_info_sha256": sha256(root / "dataset_info.json"),
              "pyarrow_version": pa.__version__,
              "prepared_contract_sha256": sha256(args.prepared / "provenance.json"),
              "excluded_chapters": sorted(skipped), "splits": {}, "source_files": []}
    split_parts = {"train": ["train.clean.100", "train.clean.360", "train.other.500"],
                   "val": ["validation.clean"], "test": ["test.clean"]}
    for split, parts in split_parts.items():
        cache_dir = args.speech_root / "librispeech-cache" / f"{split}_phoneme_cache"
        mapping = read_index_mapping(cache_dir / "index_mapping.pkl")
        cached_indices = set(mapping.values())
        selected = {mapping[0], mapping[len(mapping) // 2], mapping[len(mapping) - 1]}
        expected_missing = set()
        omissions = []
        alignment_group = {"train": "train", "val": "dev", "test": "test"}[split]
        alignment_roots = list((args.speech_root / "librispeech-alignments").glob(f"{alignment_group}*"))
        feature_checks = []
        counts = Counter()
        digest = hashlib.sha256()
        source_index = 0
        for part in parts:
            files = sorted(root.glob(f"librispeech_asr-{part}*.arrow"))
            if not files:
                raise ValueError(f"Missing local source split: {part}")
            part_rows = 0
            for file in files:
                stat = file.stat()
                report["source_files"].append({"path": str(file), "bytes": stat.st_size,
                                                "mtime_ns": stat.st_mtime_ns})
                with pa.memory_map(str(file), "r") as mapped:
                    reader = pa.ipc.open_stream(mapped)
                    for batch in reader:
                        texts = batch.column(batch.schema.get_field_index("text")).to_pylist()
                        chapters = batch.column(batch.schema.get_field_index("chapter_id")).to_pylist()
                        ids = batch.column(batch.schema.get_field_index("id")).to_pylist()
                        previous = dict((row[1], row) for row in connection.execute(
                            "SELECT * FROM sources WHERE split=? AND idx>=? AND idx<?",
                            (split, source_index, source_index + len(texts))))
                        records = []
                        for offset, (text, chapter, ident) in enumerate(zip(texts, chapters, ids)):
                            normalized = codec.clean_text(text).strip()
                            eligible = source_index in cached_indices
                            if chapter in skipped:
                                expected_missing.add(source_index)
                            if source_index not in cached_indices:
                                counts["legacy_excluded"] += 1
                                omission = classify_omission(
                                    ident, chapter, skipped, alignment_roots,
                                    lambda: batch.column(batch.schema.get_field_index("audio"))[offset].as_py()["bytes"])
                                omissions.append({"source_index": source_index, "utterance_id": ident, **omission})
                            elif not normalized:
                                eligible = False
                                counts["empty_text_excluded"] += 1
                            elif split == "train" and normalized in protected:
                                eligible = False
                                counts["protected_emg_prompt_excluded"] += 1
                            if eligible:
                                counts["qualified_mapping_items"] += 1
                            record = (split, source_index, ident, chapter, text, int(eligible))
                            if source_index in previous and previous[source_index] != record:
                                raise ValueError("Partial database metadata differs from current Arrow source")
                            records.append(record)
                            digest.update(json.dumps([source_index, ident, chapter, text], ensure_ascii=True).encode())
                            if source_index in selected:
                                cached = read_tensor_example(cache_dir / f"{source_index}.pkl")
                                if cached["text"] != text:
                                    raise ValueError("Cache source index/text lineage mismatch")
                                audio = batch.column(batch.schema.get_field_index("audio"))[offset].as_py()["bytes"]
                                checked = feature_check(audio, cached, old_norm)
                                checked.update(source_index=source_index, utterance_id=ident, text_exact=True)
                                feature_checks.append(checked)
                            source_index += 1
                            part_rows += 1
                        connection.executemany("INSERT OR IGNORE INTO sources VALUES(?,?,?,?,?,?)", records)
                connection.commit()
            if part_rows != info["splits"][part]["num_examples"]:
                raise ValueError(f"Local Arrow row count differs from dataset info: {part}")
            print(f"Source metadata: {split}/{part}, {part_rows} rows", flush=True)
        missing = set(range(source_index)) - cached_indices
        if expected_missing - missing or cached_indices - set(range(source_index)):
            raise ValueError(f"Excluded chapter leaked into cache or cache index outside source: {split}")
        if connection.execute("SELECT COUNT(*) FROM sources WHERE split=?", (split,)).fetchone()[0] != source_index:
            raise ValueError("Partial database contains unexpected extra rows")
        reasons = Counter(row["reason"] for row in omissions)
        report["splits"][split] = {"source_rows": source_index, "legacy_cache_items": len(mapping),
                                   "legacy_index_gaps": len(missing),
                                   "all_gaps_explained_by_chapters": missing == expected_missing,
                                   "omission_reasons": dict(reasons), "omissions": omissions,
                                   "counts": dict(counts), "metadata_sha256": digest.hexdigest(),
                                   "feature_spot_checks": feature_checks,
                                   "mapping_sha256": sha256(cache_dir / "index_mapping.pkl")}
    connection.commit()
    connection.close()
    temporary.replace(db_path)
    report["source_database_sha256"] = sha256(db_path)
    report["source_database"] = str(db_path.resolve())
    db_path.with_suffix(".json").write_text(json.dumps({
        "sha256": report["source_database_sha256"],
        "contract": report["prepared_contract_sha256"],
        "mapping_sha256": {k: v["mapping_sha256"] for k, v in report["splits"].items()}
    }, indent=2), encoding="utf-8")
    report["limitations"] = ["Nine raw-audio/feature spot checks, not a full waveform checksum scan.",
                             "Legacy statistics fitting lineage remains unknown, but inverse scaling is numerically verified.",
                             "Missing source indices remain excluded; current loader failures do not prove historical causes.",
                             "Any unexplained legacy omissions remain explicitly excluded, not silently repaired.",
                             "Every reused item must match source text and receive fresh phoneme targets on access."]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"source_database": str(db_path), "splits": {
        k: {"source_rows": v["source_rows"], "counts": v["counts"],
            "index_gaps_explained": v["all_gaps_explained_by_chapters"]}
        for k, v in report["splits"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
