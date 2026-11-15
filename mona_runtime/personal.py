"""Prepare future personal EMG cohorts without requiring paired audio."""

import argparse
from collections import Counter, defaultdict
import json
import importlib.metadata
from pathlib import Path

import numpy as np
import torch

from audit_training_data import sha256
from mona_runtime.stream import CausalPreprocessor, InputContract
from prepare_training import validate_targets
from source_components import text_transform, REPO


def prepare_personal(metadata: Path, output: Path, train_sessions: set[str],
                     dev_sessions: set[str], test_sessions: set[str]) -> dict:
    if output.exists() or not train_sessions or not dev_sessions or not test_sessions:
        raise ValueError("Use a new directory and explicit nonempty train/development/test session sets")
    if train_sessions & dev_sessions or train_sessions & test_sessions or dev_sessions & test_sessions:
        raise ValueError("Session sets overlap")
    source = json.loads(metadata.read_text())
    contract = InputContract(**source["input_contract"])
    if contract.preprocessing != "causal-v1" or contract.units == "dataset_native":
        raise ValueError("Personal data requires a declared physical-unit causal input contract")
    codec = text_transform()
    rows = []
    seen = set()
    for item in source["recordings"]:
        ident = item["id"]
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("Recording IDs must be unique nonempty strings")
        seen.add(ident)
        if item["articulation"] not in {"silent", "voiced", "rest"} or item["label_source"] not in {"scripted_prompt", "manual_transcript"}:
            raise ValueError("Declare articulation and label provenance explicitly")
        session = item["session"]
        role = "train" if session in train_sessions else "dev" if session in dev_sessions else "test" if session in test_sessions else "reserved"
        path = (metadata.parent / item["emg_file"]).resolve()
        if path.stat().st_size > 128 * 1024 * 1024:
            raise ValueError("Recording exceeds the bounded capture-file size")
        raw = np.load(path, allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] != 8 or not np.isfinite(raw).all() or not 16 <= len(raw) <= contract.sample_rate * 120:
            raise ValueError(f"Invalid personal EMG: {ident}")
        # Roles are fixed before deterministic label processing; no learned fit sees holdout data.
        text = item["text"]
        normalized = codec.clean_text(text).strip()
        ids = [int(x) for x in codec.text_to_int(text)] if normalized else []
        frames = (int((len(raw) - 1) * 689.06 / contract.sample_rate) + 1) // 8
        if normalized:
            validate_targets(ids, frames, 40)
        rows.append({"id": ident, "session": session, "role": role if normalized else "quarantine",
                     "family": "personal_" + item["articulation"], "text": text,
                     "normalized_text": normalized, "text_int": ids, "path": str(path),
                     "sha256": sha256(path), "samples": len(raw), "label_source": item["label_source"]})
    prompts = defaultdict(set)
    payload_roles = defaultdict(set)
    for row in rows:
        if row["role"] in {"train", "dev", "test"}:
            prompts[row["normalized_text"]].add(row["role"])
            payload_roles[row["sha256"]].add(row["role"])
    if any(len(roles) > 1 for roles in payload_roles.values()):
        raise ValueError("The same raw signal payload crosses independent partitions")
    overlap = {p for p, roles in prompts.items() if len(roles) > 1}
    for row in rows:
        if row["normalized_text"] in overlap:
            row.update(role="quarantine", reason="cross_partition_prompt")
    counts = Counter(row["role"] for row in rows)
    if any(not counts[role] for role in ("train", "dev", "test")):
        raise ValueError("Every partition needs eligible recordings after repeated-prompt quarantine")
    manifest = {"schema_version": 2, "tokens": codec.chars + ["_"], "blank_id": 40,
                "input_contract": contract.to_dict(), "rows": rows, "counts": dict(counts),
                "normalization": "Fixed training-unit scale; no fitted holdout transforms",
                "audio_required": False, "live_qualified": False}
    output.mkdir(parents=True)
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "provenance.json").write_text(json.dumps({"manifest_sha256": sha256(path),
        "metadata_sha256": sha256(metadata), "tokenizer_source_sha256": sha256(REPO / "data_utils.py"),
        "g2p_version": importlib.metadata.version("g2p_en"),
        "scope": "Personal cohort preparation, not device/model qualification"}, indent=2))
    return manifest


class PersonalTrainingDataset(torch.utils.data.Dataset):
    def __init__(self, prepared: Path, role: str, config: dict, limit: int = 0) -> None:
        provenance = json.loads((prepared / "provenance.json").read_text())
        if sha256(prepared / "manifest.json") != provenance["manifest_sha256"]:
            raise ValueError("Personal cohort manifest changed")
        if sha256(REPO / "data_utils.py") != provenance["tokenizer_source_sha256"]:
            raise ValueError("Personal tokenizer source changed after preparation")
        manifest = json.loads((prepared / "manifest.json").read_text())
        if config["preprocessing"] != "causal-v1":
            raise ValueError("Personal EMG requires the causal frontend")
        if any(config.get("loss_weights", {}).get(k, 0) for k in ("audio_ctc", "crossCon", "supTcon")):
            raise ValueError("Personal CTC fine-tuning needs no audio; joint losses require an explicitly aligned multimodal cohort")
        self.contract = InputContract(**manifest["input_contract"])
        self.tokens = manifest["tokens"]
        self.blank_id = manifest["blank_id"]
        rows = [r for r in manifest["rows"] if r["role"] == role]
        self.excluded_long_ids = [r["id"] for r in rows if r["samples"] * 689.06 / self.contract.sample_rate > config["window_samples"]]
        excluded = set(self.excluded_long_ids)
        self.rows = [r for r in rows if r["id"] not in excluded]
        if limit:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError("No eligible personal recordings")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        if sha256(Path(row["path"])) != row["sha256"]:
            raise ValueError("Personal raw recording changed")
        raw = np.load(row["path"], allow_pickle=False) * self.contract.scale_to_training
        processed = CausalPreprocessor(self.contract.sample_rate).process(raw)
        processed = processed[:len(processed) // 8 * 8]
        return {"raw_emg": torch.from_numpy(processed), "text_int": torch.tensor(row["text_int"]),
                "text": row["text"], "id": row["id"], "silent": row["family"] == "personal_silent"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-sessions", nargs="+", required=True)
    parser.add_argument("--dev-sessions", nargs="+", required=True)
    parser.add_argument("--test-sessions", nargs="+", required=True)
    args = parser.parse_args()
    manifest = prepare_personal(args.metadata, args.output, set(args.train_sessions), set(args.dev_sessions), set(args.test_sessions))
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
