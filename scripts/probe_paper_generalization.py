"""Frozen, length-bounded training probes; no optimization or final-test access."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_cpu import MONACPU
from mona_runtime.error_analysis import align_errors, greedy_ids, summarize
from prepared_data import PreparedEMGDataset
from scripts.diagnose_paper_model import assert_unchanged, emit, load_cache, precision, read_json
from scripts.run_paper_reproduction import write_json


def select_rows(rows: list[dict], allowed: set[str], seed: int,
                silent_count: int = 16, voiced_count: int = 48) -> list[dict]:
    """Round-robin sessions within each modality; never truncate a recording."""
    if any(row["role"] != "train" for row in rows):
        raise ValueError("Training probe selection cannot include dev/test")
    rng = np.random.default_rng(seed)
    selected = []
    for family, count in (("silent_parallel_data", silent_count), ("nonparallel_data", voiced_count)):
        groups = defaultdict(list)
        for row in rows:
            if (row["family"] == family and row["id"] in allowed
                    and row["shape"][0] * .68906 <= 16384):
                groups[row["session"]].append(row)
        for values in groups.values():
            rng.shuffle(values)
        chosen = []
        while len(chosen) < count:
            available = [key for key in sorted(groups) if groups[key]]
            if not available:
                raise ValueError("Insufficient eligible train-only probes")
            for key in available:
                chosen.append(groups[key].pop())
                if len(chosen) == count:
                    break
        selected.extend(chosen)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/paper-diagnostics-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing probe evidence")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    protocol, index, _ = load_cache(args.cache, args.protocol)
    recipe = read_json(Path(protocol["recipe"]))
    prepared = PreparedEMGDataset(Path(recipe["prepared"]), "train", recipe["partition_profile"])
    eligible = read_json(Path(recipe["index"]) / "index.json")["items"]
    allowed = {r["id"] for r in eligible if r["class"] in (0, 1)
               and r["length"] <= recipe["max_raw_budget"] // 8}
    selected = select_rows(prepared.rows, allowed, protocol["seed"])
    positions = {r["id"]: i for i, r in enumerate(prepared.rows)}
    saved = torch.load(args.cache / "model.pt", map_location="cpu", weights_only=True)
    model = MONACPU(saved["config"]).cuda().eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    del saved
    results = {"clean": [], "zero_input": []}
    for i, row in enumerate(selected):
        signal = prepared[positions[row["id"]]]["raw_emg"].cuda()
        for label in results:
            x = signal if label == "clean" else torch.zeros_like(signal)
            with torch.inference_mode(), precision("cuda"):
                logits = model(x[None])[0].float().cpu().numpy()
            predicted = greedy_ids(logits, 40)
            errors = align_errors(row["text_int"], predicted)
            results[label].append(dict(id=row["id"], family=row["family"],
                                       session=row["session"], raw_samples=len(signal),
                                       predicted=predicted, **errors))
        if (i + 1) % 16 == 0:
            emit("training_probe_inference", completed=i + 1, total=len(selected))
    report = dict(
        aggregate={label: summarize(rows) for label, rows in results.items()},
        by_family={label: {family: summarize([r for r in rows if r["family"] == family])
                          for family in sorted({r["family"] for r in rows})}
                   for label, rows in results.items()},
        by_session={key: summarize([r for r in results["clean"] if r["session"] == key])
                    for key in sorted({r["session"] for r in results["clean"]})},
        rows=results, cache_index_sha256=sha256(args.cache / "index.json"),
        seed=protocol["seed"], selection="16silent/48voiced, round-robin train sessions, eligible original sampler pool, raw length cap16384; not whole-train performance",
        limitations=["Different train/dev prompts and sessions are confounded; this is not proof of electrode drift",
                     "Zero input is an input-dependence control, not measured real-rest false-positive behavior"],
        model_unchanged=True, optimization_steps=0, test_access=False, training_launched=False)
    assert_unchanged(index["protected_artifacts"])
    write_json(args.output / "report.json", report)
    emit("training_probe_complete", aggregate=report["aggregate"], by_family=report["by_family"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
