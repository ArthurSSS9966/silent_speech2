"""Build immutable phoneme manifests and train-only numeric normalization assets."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_training_data import sha256
from recover_mona_config import source_phone_tokens
from safe_assets import load_normalizers
from source_components import REPO, signal_components, text_transform


def ctc_min_frames(ids: list[int]) -> int:
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


def validate_targets(ids: list[int], frames: int, blank: int) -> None:
    if not ids or any(type(x) is not int or not 0 <= x < blank for x in ids):
        raise ValueError("CTC targets must be nonempty and exclude blank/out-of-vocabulary IDs")
    if ctc_min_frames(ids) > frames:
        raise ValueError(f"Infeasible CTC alignment: need {ctc_min_frames(ids)}, have {frames}")


def exclude_shared_prompts(rows: list[dict]) -> list[str]:
    roles: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["role"] in {"train", "dev", "test"}:
            roles[row["normalized_text"]].add(row["role"])
    shared = sorted(text for text, values in roles.items() if len(values) > 1)
    for row in rows:
        if row["normalized_text"] in shared and row["role"] in {"train", "dev", "test"}:
            row.update(role="quarantine", reason="repeated_prompt_cross_partition")
    return shared


def build_profiles(audit: dict, dev_sessions: set[str], test_sessions: set[str]) -> dict:
    codec = text_transform()
    tokens = codec.chars + ["_"]
    if tokens != source_phone_tokens(REPO / "data_utils.py"):
        raise ValueError("Source tokenizer and reconstructed vocabulary disagree")
    all_rows = audit["emg"]["records"]
    by_id = {x["id"]: x for x in all_rows}
    root = Path(audit["emg"]["root"]) / "emg_data"
    known_sessions = {x["session"] for x in all_rows if x["family"] == "silent_parallel_data"}
    if dev_sessions & test_sessions or not dev_sessions | test_sessions <= known_sessions:
        raise ValueError("Invalid or overlapping held-out session names")
    session_roles = {tuple(x["key"]): "test" if x["session"] in test_sessions else
                     "dev" if x["session"] in dev_sessions else "train"
                     for x in all_rows if x["family"] == "silent_parallel_data"}
    profiles: dict[str, list] = {"paper-clean": [], "session-disjoint": []}

    @lru_cache(maxsize=10000)
    def encode(text: str) -> list[int]:
        return [int(x) for x in codec.text_to_int(text)]

    primary = [row for row in all_rows if row["primary"]]
    for i, original in enumerate(primary):
        path = root / original["id"]
        if sha256(path) != original["files"]["metadata"]["sha256"]:
            raise ValueError(f"Metadata changed after audit: {path}")
        text = json.loads(path.read_text(encoding="utf-8"))["text"]
        normalized = codec.clean_text(text).strip()
        eligible = bool(normalized) and any(c.isalnum() for c in normalized)
        ids = encode(text) if eligible else []
        if eligible:
            validate_targets(ids, 10_000_000, len(tokens) - 1)
        pair_id = original.get("resolved_voiced_pair")
        pair = by_id[pair_id] if pair_id else None
        base = {key: original[key] for key in ("id", "family", "session", "key", "files", "shape")}
        base.update(text=text, normalized_text=normalized, text_int=ids,
                    original_role=original["role"], paired_voiced=pair,
                    alignment_present=original["alignment_present"],
                    frame_supervision_available=bool((pair or original)["alignment_present"]),
                    inspected_diagnostic=original["id"] in {
                        "silent_parallel_data/5-10_silent/100_info.json",
                        "silent_parallel_data/5-11_silent/102_info.json",
                        "silent_parallel_data/5-4_silent/108_info.json"})
        for name in profiles:
            row = dict(base)
            role = original["role"] if name == "paper-clean" else session_roles.get(tuple(row["key"]), "train")
            if name == "session-disjoint" and original["role"] != "train":
                role = "reserved_original_holdout"
            if not eligible:
                row.update(role="quarantine", reason="non_speech_transcript")
            elif role == "test" and row["inspected_diagnostic"]:
                row.update(role="quarantine", reason="previously_inspected_diagnostic")
            else:
                row["role"] = role
            profiles[name].append(row)
        if (i + 1) % 500 == 0:
            print(f"Phoneme labels: {i + 1}/{len(primary)} primary records", flush=True)
    summaries = {}
    for name, rows in profiles.items():
        shared = exclude_shared_prompts(rows)
        keys = {role: {tuple(r["key"]) for r in rows if r["role"] == role}
                for role in ("train", "dev", "test")}
        if keys["train"] & keys["dev"] or keys["train"] & keys["test"] or keys["dev"] & keys["test"]:
            raise ValueError("Paired/sentence lineage crosses effective partitions")
        summaries[name] = {"counts": dict(Counter(r["role"] for r in rows)),
                           "excluded_cross_partition_prompts": shared}
    return {"schema_version": 1, "tokens": tokens, "blank_id": len(tokens) - 1,
            "emg_root": str(root.resolve()), "profiles": profiles, "summaries": summaries,
            "preprocessing": {"neighbor_context": False, "missing_alignment": "mask",
                              "source_rate_assumption_hz": 1000, "audio_length_crop": True},
            "session_policy": {"dev": sorted(dev_sessions), "test": sorted(test_sessions),
                               "original_dev_test_keys": "reserved; never used for new training",
                               "initialization": "from scratch only; historical debug weights saw prospective holdout"},
            "speaker": "not_established; no cross-speaker claim"}


def fit_normalizers(manifest: dict, profile: str, count: int, seed: int) -> tuple[dict, dict]:
    rows = [x for x in manifest["profiles"][profile] if x["role"] == "train"]
    chosen = np.random.default_rng(seed).permutation(len(rows))[:count]
    if len(chosen) != count:
        raise ValueError("Insufficient training samples for normalization")
    source = signal_components()
    audio, emg = [], []
    for index in chosen:
        row = rows[int(index)]
        directory = Path(manifest["emg_root"]) / Path(row["id"]).parent
        ident = int(Path(row["id"]).stem.removesuffix("_info"))
        values = source["load_utterance"](
            str(directory), ident, text_align_directory=str(directory.parents[2] / "text_alignments"),
            use_neighbors=False, missing_alignment="mask")
        audio.append(values[0])
        emg.append(values[1])
    a = source["FeatureNormalizer"](audio, share_scale=True)
    e = source["FeatureNormalizer"](emg, share_scale=False)
    arrays = {"audio_mean": a.feature_means, "audio_std": a.feature_stddevs,
              "emg_mean": e.feature_means, "emg_std": e.feature_stddevs}
    if any(not np.isfinite(x).all() for x in arrays.values()) or any(
        not (np.asarray(arrays[name]) > 0).all() for name in ("audio_std", "emg_std")
    ):
        raise ValueError("Non-finite or degenerate training statistics")
    lineage = {"profile": profile, "seed": seed, "count": count,
               "ids": [rows[int(i)]["id"] for i in chosen],
               "metadata_sha256": [rows[int(i)]["files"]["metadata"]["sha256"] for i in chosen],
               "audio_frames": sum(len(x) for x in audio), "emg_frames": sum(len(x) for x in emg),
               "policy": "51 seeded training utterances, matching original sample-count policy, not historical identity",
               "neighbor_context": False}
    return arrays, lineage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=REPO / "reports/week1-data-audit-20261015.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("paper-clean", "session-disjoint"), default="session-disjoint")
    parser.add_argument("--dev-sessions", nargs="+", default=["5-6_silent"])
    parser.add_argument("--test-sessions", nargs="+", default=["5-4_silent", "5-5_silent"])
    parser.add_argument("--normalizer-count", type=int, default=51)
    parser.add_argument("--seed", type=int, default=20261016)
    args = parser.parse_args()
    if args.output.exists() or args.normalizer_count < 1:
        parser.error("Use a new output directory and a positive normalizer count")
    torch.set_num_threads(4)
    manifest = build_profiles(json.loads(args.audit.read_text()), set(args.dev_sessions), set(args.test_sessions))
    arrays, lineage = fit_normalizers(manifest, args.profile, args.normalizer_count, args.seed)
    args.output.mkdir(parents=True)
    manifest["normalizer_profile"] = args.profile
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    np.savez(args.output / "normalizers.npz", **arrays)
    old_a, old_e = load_normalizers(REPO / "normalizers.pkl")
    legacy = {"audio_mean": old_a.mean.tolist(), "audio_std": old_a.std.tolist(),
              "emg_mean": old_e.mean.tolist(), "emg_std": old_e.std.tolist(),
              "source_sha256": sha256(REPO / "normalizers.pkl"),
              "fit_lineage": "unknown; numeric values recovered only for inverse scaling of old speech caches"}
    (args.output / "legacy-normalizers.json").write_text(json.dumps(legacy, indent=2), encoding="utf-8")
    provenance = {"manifest_sha256": sha256(manifest_path),
                  "normalizers_sha256": sha256(args.output / "normalizers.npz"),
                  "legacy_normalizers_sha256": sha256(args.output / "legacy-normalizers.json"),
                  "audit_sha256": sha256(args.audit), "normalizer_lineage": lineage,
                  "source_sha256": {name: sha256(REPO / name) for name in (
                      "data_utils.py", "read_emg.py", "source_components.py", "prepare_training.py")},
                  "packages": {name: importlib.metadata.version(name) for name in (
                      "g2p_en", "nltk", "numpy", "torch", "librosa", "jiwer")},
                  "nltk_resources_sha256": {str(p.relative_to(REPO)): sha256(p) for p in
                      (REPO / ".cache/nltk_data").rglob("*.zip")},
                  "status": "data contract prepared; not benchmark model qualification"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "profiles": manifest["summaries"],
                      "normalizer_train_count": len(lineage["ids"])}, indent=2), flush=True)


if __name__ == "__main__":
    main()
