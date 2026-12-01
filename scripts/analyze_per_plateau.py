"""Cache fixed train/dev diagnostics without touching the final-test partition."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_cpu import MONACPU
from mona_runtime.error_analysis import align_errors, breakdown, greedy_ids
from mona_runtime.training import TrainingDataset
from scripts.diagnose_fullcohort import select_indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        parser.error("Never overwrite a diagnostic")
    torch.set_num_threads(4)
    config_path = Path("configs/causal-primary-stable-v2.json")
    config = json.loads(config_path.read_text())
    data = Path("prepared/mona-data-v1")
    train = TrainingDataset(data, "train", config)
    dev = TrainingDataset(data, "dev", config)
    records = [("train", train, i, None) for i in select_indices(train, 224, 20261023)]
    records += [("dev", dev, i, None) for i in range(len(dev))]
    records += [("dev_paired_voiced", dev, i, row["paired_voiced"]) for i, row in enumerate(dev.rows)
                if row["paired_voiced"]]
    args.output.mkdir(parents=True)
    index = []
    for offset, (role, dataset, i, paired) in enumerate(records):
        metadata = dataset.rows[i]
        source = paired or metadata
        raw = dataset._causal_raw(source).numpy()
        if len(raw) > config["window_samples"]:
            raise ValueError("No implicit target truncation")
        path = args.output / f"sample-{offset:04d}.npz"
        np.savez_compressed(path, raw=raw)
        index.append({"cache": str(path), "id": metadata["id"], "source_id": source["id"],
                      "role": role, "session": source["session"], "family": source["family"],
                      "reference": metadata["text_int"], "text": metadata["text"],
                      "length_bin": str(min(len(metadata["text_int"]) // 30, 5)),
                      "raw_samples": len(raw), "channel_rms": np.sqrt((raw ** 2).mean(0)).tolist(),
                      "channel_mean": raw.mean(0).tolist(),
                      "saturation_fraction": float((np.abs(raw) > 49).mean())})
        if role == "train" and offset < 3:
            assert torch.equal(torch.from_numpy(raw), dataset[i]["raw_emg"])
        if (offset + 1) % 100 == 0:
            print(json.dumps({"cached": offset + 1, "total": len(records)}), flush=True)
    index_path = args.output / "index.json"
    index_path.write_text(json.dumps({"data_sha256": sha256(data / "provenance.json"),
        "config_sha256": sha256(config_path), "records": index,
        "selection": "224 train-only session/length coverage probes; all175 dev plus matching paired voiced; no test",
        "fast_reader_exact_matches": 3, "test_access": False}, indent=2), encoding="utf-8")
    run = Path("prepared/causal-primary-stable-20261022-0300")
    results = {}
    for label, checkpoint in (("best", run / "model.pt"), ("last", run / "checkpoints/last.ckpt")):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = saved["state_dict"] if label == "best" else {
            name.removeprefix("network."): value for name, value in saved["state_dict"].items()
            if name.startswith("network.")}
        model = MONACPU(config["model"]).cuda().eval()
        model.load_state_dict(state, strict=True)
        del saved, state
        rows = []
        confusion = Counter()
        for start in range(0, len(index), 2):
            entries = index[start:start + 2]
            arrays = [np.load(row["cache"], allow_pickle=False)["raw"] for row in entries]
            x = torch.stack([F.pad(torch.from_numpy(raw), (0, 0, 0, config["window_samples"] - len(raw)))
                             for raw in arrays]).cuda()
            lengths = torch.tensor([len(raw) for raw in arrays], device="cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predictions = model(x, lengths).float().cpu().numpy()
            for entry, logits, raw in zip(entries, predictions, arrays):
                logits = logits[:len(raw) // 8]
                pred = greedy_ids(logits, 40)
                errors = align_errors(entry["reference"], pred)
                for op, target, emitted in errors.pop("operations"):
                    if op != "match":
                        confusion[(entry["role"], op, target, emitted)] += 1
                if label == "best":
                    np.savez_compressed(entry["cache"], raw=raw, log_probs=logits)
                rows.append({**entry, "predicted": pred, **errors,
                             "blank_probability": float(np.exp(logits[:, 40]).mean())})
            if (start + 2) % 100 == 0:
                print(json.dumps({"checkpoint": label, "evaluated": start + 2}), flush=True)
        results[label] = {"checkpoint_sha256": sha256(checkpoint), **breakdown(rows), "rows": rows,
                          "top_errors": [{"role": key[0], "operation": key[1], "reference": key[2],
                                          "predicted": key[3], "count": count}
                                         for key, count in confusion.most_common(100)]}
        args.report.write_text(json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(),
            "index": str(index_path), "index_sha256": sha256(index_path), "results": results,
            "test_access": False, "live_qualified": False}, indent=2), encoding="utf-8")
        print(json.dumps({"checkpoint": label, "by_role": results[label]["by_role"]}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
