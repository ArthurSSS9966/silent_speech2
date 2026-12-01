"""Quantify target artifacts; do not replace historical labels or evaluation references."""

from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.phone_targets import canonical_phone_targets
from source_components import text_transform
from train_mona_smoke import edit_distance


def main() -> None:
    output = Path("reports/phone-target-audit-20261023.json")
    if output.exists():
        raise ValueError("Never overwrite a target audit")
    manifest_path = Path("prepared/mona-data-v1/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    codec = text_transform()
    counts = {role: Counter() for role in ("train", "dev")}
    examples = []
    cache = {}
    for row in manifest["profiles"]["session-disjoint"]:
        if row["role"] not in counts:
            continue
        role = row["role"]
        legacy = row["text_int"]
        if row["text"] not in cache:
            cache[row["text"]] = canonical_phone_targets(row["text"], codec.g2p, manifest["tokens"])
        canonical = cache[row["text"]]
        counter = counts[role]
        counter["utterances"] += 1
        counter["legacy_tokens"] += len(legacy)
        counter["canonical_tokens"] += len(canonical)
        counter["changed_utterances"] += legacy != canonical
        counter["target_edits"] += edit_distance(legacy, canonical)
        counter["duplicate_boundary_utterances"] += any(a == b == 39 for a, b in zip(legacy, legacy[1:]))
        counter["trailing_boundary_utterances"] += bool(legacy and legacy[-1] == 39)
        if role == "dev" and legacy != canonical and len(examples) < 12:
            examples.append({"id": row["id"], "text": row["text"], "legacy": legacy, "canonical": canonical})
    report = {"by_partition": {role: {**counter, "target_edit_fraction": counter["target_edits"] / counter["legacy_tokens"]}
                              for role, counter in counts.items()},
              "manifest_sha256": sha256(manifest_path), "examples": examples,
              "frozen_labels_modified": False, "test_access": False,
              "scope": "Target-noise audit only; do not report changed-reference PER as a model improvement. New convention requires a versioned preparation and separately labelled benchmark."}
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["by_partition"]), flush=True)


if __name__ == "__main__":
    main()
