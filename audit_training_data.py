"""Read-only lineage audit: reports only, no signal transforms or unpickling."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from cache_contract import inspect_cache_mode
from inference_preflight import inspect_recording
from runtime_paths import resolve_paths


FAMILIES = ("silent_parallel_data", "nonparallel_data", "voiced_parallel_data")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(
    path: Path, allow_duplicate_keys: bool = False
) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for name in ("dev", "test"):
        items = data[name]
        if any(not isinstance(x, list) or len(x) != 2 or
               not isinstance(x[0], str) or type(x[1]) is not int for x in items):
            raise ValueError(f"Invalid {name} split keys")
        keys = {tuple(x) for x in items}
        if len(keys) != len(items) and not allow_duplicate_keys:
            raise ValueError(f"Duplicate {name} split keys")
        result.append(keys)
    if result[0] & result[1]:
        raise ValueError("Development and test split keys overlap")
    return result[0], result[1]


def partition(key: tuple[str, int], dev: set, test: set) -> str:
    return "dev" if key in dev else "test" if key in test else "train"


def transcript_status(text: str) -> str:
    if not re.search(r"[A-Za-z0-9]", text):
        return "punctuation_or_placeholder_only"
    if "\ufffd" in text:
        return "replacement_character_requires_review"
    return "text_present_unverified"


def annotate_transcripts(report: dict[str, Any]) -> None:
    """Refresh label eligibility from hash-checked metadata, without fitting.

    This is a conservative English-transcript screen, not forced alignment or
    full TextTransform/G2P validation. It preserves official split membership.
    """
    emg = report["emg"]
    text_roles: dict[str, set[str]] = defaultdict(set)
    eligible_counts: Counter = Counter()
    emg["issues"] = [x for x in emg["issues"] if x["kind"] != "transcript_requires_review"]
    for row in emg["records"]:
        metadata = Path(emg["root"]) / "emg_data" / row["id"]
        if sha256(metadata) != row["files"]["metadata"]["sha256"]:
            raise ValueError(f"Metadata changed after inventory: {metadata}")
        text = json.loads(metadata.read_text(encoding="utf-8"))["text"]
        row["transcript_status"] = transcript_status(text)
        row["scoring_eligible_candidate"] = row["transcript_status"] == "text_present_unverified"
        if not row["scoring_eligible_candidate"]:
            emg["issues"].append({"kind": "transcript_requires_review", "id": row["id"],
                                  "reason": row["transcript_status"]})
        elif row["primary"]:
            eligible_counts[row["role"]] += 1
            text_roles[re.sub(r"\W+", " ", text.casefold()).strip()].add(row["role"])
    emg["primary_scoring_candidate_counts"] = dict(eligible_counts)
    emg["repeated_scorable_text_cross_partition_count"] = sum(len(x) > 1 for x in text_roles.values())
    emg["eligibility_policy"] = (
        "Flag punctuation-only and replacement-character transcripts; do not silently "
        "drop them from paper-protocol reporting. Validate G2P/CTC targets before training; "
        "declare an explicit scored cohort and handle rest data separately."
    )


def audit_emg(root: Path, split: Path, hash_payloads: bool) -> dict[str, Any]:
    """Reproduce primary/paired membership without loading signal values."""
    # Membership follows the source loader's list-containment semantics.
    # Report duplicate entries explicitly; never count them as independent data.
    dev, test = load_split(split, allow_duplicate_keys=True)
    source_split = json.loads(split.read_text(encoding="utf-8"))
    rows = []
    issues = []
    counts: Counter = Counter()
    voiced: dict[tuple, list[str]] = defaultdict(list)
    text_roles: dict[str, set[str]] = defaultdict(set)
    session_roles: dict[str, set[str]] = defaultdict(set)
    for family in FAMILIES:
        directory = root / "emg_data" / family
        if not directory.is_dir():
            issues.append({"kind": "missing_family", "path": str(directory)})
            continue
        for metadata in sorted(directory.glob("*/*_info.json")):
            if not re.fullmatch(r"\d+_info.json", metadata.name):
                continue
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if info["sentence_index"] < 0:
                counts[f"{family}/boundary"] += 1
                continue
            ident = metadata.name.removesuffix("_info.json")
            relative = metadata.relative_to(root / "emg_data").as_posix()
            key = (info["book"], info["sentence_index"])
            role = partition(key, dev, test)
            primary = family != "voiced_parallel_data" and (
                family == "silent_parallel_data" or role == "train")
            signal = metadata.with_name(f"{ident}_emg.npy")
            audio = metadata.with_name(f"{ident}_audio_clean.flac")
            alignment = (root / "text_alignments" / metadata.parent.name /
                         f"{metadata.parent.name}_{ident}_audio.TextGrid")
            inspection = inspect_recording(signal)
            shape = inspection.get("header", {}).get("shape")
            valid = inspection.get("payload_size_matches") is True and shape[1] == 8
            if not valid or inspection.get("recording_error"):
                issues.append({"kind": "invalid_recording", "id": relative,
                               "detail": inspection})
            if not audio.is_file() or audio.stat().st_size == 0:
                issues.append({"kind": "missing_audio", "id": relative})
            expected_length = sum(chunk[0] for chunk in info["chunks"])
            if shape and shape[0] != expected_length:
                issues.append({"kind": "chunk_length_mismatch", "id": relative,
                               "shape": shape, "metadata_samples": expected_length})
            if not str(info.get("text", "")).strip():
                issues.append({"kind": "empty_text", "id": relative})
            files = {"metadata": {"bytes": metadata.stat().st_size, "sha256": sha256(metadata)}}
            for name, path in (("emg", signal), ("audio", audio), ("alignment", alignment)):
                if path.is_file():
                    files[name] = {"bytes": path.stat().st_size}
                    if hash_payloads:
                        files[name]["sha256"] = sha256(path)
            row = {"id": relative, "family": family, "session": metadata.parent.name,
                   "speaker": "not_established_from_metadata", "key": list(key),
                   "role": role, "primary": primary, "shape": shape, "files": files,
                   "alignment_present": alignment.is_file(),
                   "inspected_diagnostic": relative == "silent_parallel_data/5-10_silent/100_info.json"}
            rows.append(row)
            counts[f"{family}/{role}/{'primary' if primary else 'paired_or_excluded'}"] += 1
            if family != "silent_parallel_data":
                voiced[key].append(relative)
                if not alignment.is_file():
                    issues.append({"kind": "missing_voiced_alignment", "id": relative})
            if primary:
                cleaned = re.sub(r"\W+", " ", info["text"].casefold()).strip()
                text_roles[cleaned].add(role)
                session_roles[metadata.parent.name].add(role)
    for row in rows:
        if row["family"] == "silent_parallel_data":
            row["voiced_candidates"] = voiced.get(tuple(row["key"]), [])
            # Match the loader's family precedence without relying on os.listdir
            # order to choose among duplicates within the preferred family.
            parallel = [x for x in row["voiced_candidates"] if x.startswith("voiced_parallel_data/")]
            preferred = parallel or row["voiced_candidates"]
            row["resolved_voiced_pair"] = preferred[0] if len(preferred) == 1 else None
            if len(preferred) != 1:
                issues.append({"kind": "missing_or_ambiguous_pair", "id": row["id"],
                               "candidates": preferred})
    present = {tuple(row["key"]) for row in rows if row["family"] == "silent_parallel_data"}
    return {"root": str(root), "split_sha256": sha256(split),
            "split_key_counts": {"dev": len(dev), "test": len(test)},
            "duplicate_split_entries": {
                name: len(source_split[name]) - len({tuple(x) for x in source_split[name]})
                for name in ("dev", "test")},
            "unresolved_split_keys": {"dev": sorted(dev - present), "test": sorted(test - present)},
            "counts": dict(sorted(counts.items())), "records": rows, "issues": issues,
            "repeated_text_cross_partition_count": sum(len(v) > 1 for v in text_roles.values()),
            "sessions_crossing_partitions": {k: sorted(v) for k, v in session_roles.items() if len(v) > 1},
            "payload_hashes": "all included EMG/audio/alignment files" if hash_payloads else "not computed",
            "normalization_fit": "not performed; existing normalizers have unverified fitting lineage",
            "protocol": "Existing sentence-key split, not session-disjoint or verified cross-speaker evaluation"}


def audit_speech_caches(root: Path) -> dict[str, Any]:
    report = {}
    for split in ("train", "val", "test"):
        directory = root / "librispeech-cache" / f"{split}_phoneme_cache"
        # Windows scandir retains size/type metadata from directory enumeration,
        # avoiding a separate file-system query for every one of ~280k items.
        if directory.is_dir():
            with os.scandir(directory) as entries:
                files = [entry for entry in entries
                         if entry.name.endswith(".pkl") and entry.is_file()]
        else:
            files = []
        indices = sorted(int(entry.name[:-4]) for entry in files if entry.name[:-4].isdecimal())
        evidence = inspect_cache_mode(directory / "instance.pkl")
        evidence.update({"files": len(files), "item_files": len(indices),
                         "bytes": sum(p.stat().st_size for p in files),
                         "index_mapping_present": (directory / "index_mapping.pkl").is_file(),
                         "min_index": min(indices) if indices else None,
                         "max_index": max(indices) if indices else None,
                         "gaps_before_max": indices[-1] + 1 - len(indices) if indices else None,
                         "instance_sha256": sha256(directory / "instance.pkl") if
                         (directory / "instance.pkl").is_file() else None,
                         "payload_integrity": "not deserialized or validated",
                         "compatible_with_current_phoneme_mode": evidence.get("togglePhones") is True})
        report[split] = evidence
    return report


def compare_roots(first: dict, second: dict) -> dict[str, Any]:
    left = {row["id"]: row["files"] for row in first["records"]}
    right = {row["id"]: row["files"] for row in second["records"]}
    shared = left.keys() & right.keys()
    return {"left_only": sorted(left.keys() - right.keys()),
            "right_only": sorted(right.keys() - left.keys()), "shared_records": len(shared),
            "differing_records": sorted(key for key in shared if left[key] != right[key]),
            "scope": "Included utterances only; excludes boundary/closed-vocabulary files"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    paths = resolve_paths()
    parser.add_argument("--emg-root", type=Path, default=paths.emg_root)
    parser.add_argument("--compare-root", type=Path)
    parser.add_argument("--speech-root", type=Path, default=paths.librispeech_root)
    parser.add_argument("--split", type=Path, default=paths.split)
    parser.add_argument("--hash-payloads", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("Auditing EMG headers, membership and requested payload hashes...", flush=True)
    report = {"schema_version": 1, "emg": audit_emg(args.emg_root, args.split, args.hash_payloads),
              "emg_caches": {name: inspect_cache_mode(
                  paths.cache_dir / f"2024-01-20a_emg_{name}.pkl")
                  for name in ("train", "val", "test")},
              "normalizers_sha256": sha256(paths.normalizers),
              "limitations": ["No preprocessing, fitting, training or test-set model selection.",
                              "File/header integrity does not establish signal quality or label correctness.",
                              "Adjacent-record filtering can cross split boundaries; causal live parity is unresolved."]}
    print(f"Primary-root inventory complete: {len(report['emg']['records'])} records.", flush=True)
    report["librispeech"] = audit_speech_caches(args.speech_root)
    print("LibriSpeech cache inventory complete.", flush=True)
    annotate_transcripts(report)
    if args.compare_root:
        other = audit_emg(args.compare_root, args.split, args.hash_payloads)
        report["comparison"] = compare_roots(report["emg"], other)
        report["comparison"]["other_issue_count"] = len(other["issues"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frozen_split = args.output.with_name(args.output.stem + "-split.json")
    dev, test = load_split(args.split, allow_duplicate_keys=True)
    frozen_split.write_text(json.dumps({"dev": sorted(dev), "test": sorted(test)}, indent=2),
                            encoding="utf-8")
    report["frozen_split"] = {"path": str(frozen_split.resolve()),
                              "sha256": sha256(frozen_split),
                              "policy": "Deduplicated keys only; original membership unchanged"}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "counts": report["emg"]["counts"],
                      "issues": dict(Counter(x["kind"] for x in report["emg"]["issues"])),
                      "comparison": report.get("comparison"),
                      "cache_modes": {k: v.get("togglePhones") for k, v in report["librispeech"].items()}}, indent=2))
    return 2 if report["emg"]["issues"] or any(not x["compatible_with_current_phoneme_mode"]
                                               for x in report["librispeech"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
