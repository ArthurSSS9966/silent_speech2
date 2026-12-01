"""Freeze a small train/dev-only cohort before the guarded repaired pilot."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.training import TrainingDataset


def balanced_ids(rows: list[dict], count: int, seed: int) -> list[str]:
    groups = defaultdict(list)
    rng = random.Random(seed)
    for row in rows:
        if 12 <= len(row["text_int"]) <= 120:
            groups[row["session"]].append(row["id"])
    for values in groups.values():
        rng.shuffle(values)
    result = []
    while len(result) < count:
        before = len(result)
        for session in sorted(groups):
            if groups[session]:
                result.append(groups[session].pop())
                if len(result) == count:
                    break
        if len(result) == before:
            raise ValueError("Insufficient eligible examples for the prespecified cohort")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/causal-primary-repaired-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite a frozen pilot cohort")
    prepared = Path("prepared/mona-data-v1")
    config = json.loads(args.config.read_text())
    train = TrainingDataset(prepared, "train", config)
    dev = TrainingDataset(prepared, "dev", config)
    selected = []
    for family in ("silent_parallel_data", "nonparallel_data"):
        selected += balanced_ids([r for r in train.rows if r["family"] == family], 64, config["seed"])
    config["train_ids"] = selected
    config["dev_ids"] = balanced_ids(dev.rows, 32, config["seed"])
    if set(config["train_ids"]) & set(config["dev_ids"]):
        raise ValueError("Training/development overlap")
    config["epochs"] = 24
    args.output.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"config": str(args.output), "train": len(selected), "dev": len(config["dev_ids"]),
                      "sha256": sha256(args.output), "test_access": False,
                      "scope": "Balanced 64 silent/64 voiced train diagnostic; 32 development; not representative full-cohort scoring"}))


if __name__ == "__main__":
    main()
