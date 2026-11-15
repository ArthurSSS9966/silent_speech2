"""Protected cohort evaluation with explicit denominators and group uncertainty."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from mona_runtime.engine import InferenceEngine
from mona_runtime.training import TrainingDataset
from mona_runtime.personal import PersonalTrainingDataset
from source_components import text_transform
from train_mona_smoke import edit_distance


def aggregate(rows: list[dict]) -> dict:
    counts = {key: sum(r[key] for r in rows) for key in (
        "word_edits", "words", "char_edits", "characters", "phone_edits", "phones")}
    return {**counts, "utterances": len(rows),
            "wer": counts["word_edits"] / max(1, counts["words"]),
            "cer": counts["char_edits"] / max(1, counts["characters"]),
            "per": counts["phone_edits"] / max(1, counts["phones"]),
            "empty_rate": sum(not r["hypothesis"] for r in rows) / max(1, len(rows))}


def score(reference: str, hypothesis: str, target_phones: list[int], predicted_phones: list[int]) -> dict:
    return {"word_edits": edit_distance(reference.split(), hypothesis.split()), "words": len(reference.split()),
            "char_edits": edit_distance(list(reference), list(hypothesis)), "characters": len(reference),
            "phone_edits": edit_distance(target_phones, predicted_phones), "phones": len(target_phones)}


def session_bootstrap(rows: list[dict], seed: int = 20261016) -> dict | None:
    groups = defaultdict(list)
    for row in rows:
        groups[row["session"]].append(row)
    if len(groups) < 2:
        return None
    values = list(groups.values())
    generator = np.random.default_rng(seed)
    estimates = []
    for _ in range(1000):
        sample = [r for i in generator.integers(0, len(values), len(values)) for r in values[i]]
        estimates.append(aggregate(sample)["wer"])
    return {"method": "session-cluster bootstrap", "seed": seed, "replicates": 1000,
            "wer_95_interval": np.quantile(estimates, [0.025, 0.975]).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        parser.error("Final test is locked during tuning; explicitly freeze the bundle then pass --allow-test")
    if args.output.exists():
        parser.error("Preserve prior evaluation artifacts; choose a new output")
    engine = InferenceEngine(args.bundle)
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    dataset_class = PersonalTrainingDataset if manifest.get("schema_version") == 2 else TrainingDataset
    dataset = dataset_class(args.prepared, args.split, {"window_samples": engine.window,
                              "preprocessing": engine.bundle["preprocessing"]}, args.limit)
    codec = text_transform()
    rows = []
    for i, metadata in enumerate(dataset.rows):
        started = time.perf_counter()
        item = dataset[i]
        prepared_seconds = time.perf_counter() - started
        decoded = engine.decode(item["raw_emg"].numpy())
        reference = codec.clean_text(item["text"]).strip()
        hypothesis = codec.clean_text(decoded["text"]).strip()
        rows.append({"id": metadata["id"], "session": metadata["session"], "family": metadata["family"],
            "reference": reference, "hypothesis": hypothesis, "prepare_seconds": prepared_seconds,
            **decoded, **score(reference, hypothesis, item["text_int"].tolist(), decoded["phone_ids"])})
    report = {"bundle_identity": engine.identity, "split": args.split, "limited_diagnostic": bool(args.limit),
              "preprocessing": engine.bundle["preprocessing"], "aggregate": aggregate(rows),
              "by_family": {family: aggregate([r for r in rows if r["family"] == family])
                            for family in sorted({r["family"] for r in rows})},
              "by_session": {session: aggregate([r for r in rows if r["session"] == session])
                             for session in sorted({r["session"] for r in rows})},
              "uncertainty": session_bootstrap(rows), "excluded_long_ids": dataset.excluded_long_ids,
              "rows": rows, "blank_control_wer": 1.0, "live_qualified": False,
              "limitations": ["Missing cluster interval means fewer than two sessions, not zero uncertainty.",
                              "This new causal/windowed protocol is not the paper's published WER protocol."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"]))


if __name__ == "__main__":
    main()
