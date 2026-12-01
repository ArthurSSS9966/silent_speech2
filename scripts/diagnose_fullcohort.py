"""Inspect preserved CTC checkpoints on fixed train/development diagnostics."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.training import MONATrainingModule, TrainingDataset
from train_fullwidth_probe import evaluate, representation_trace


def select_indices(dataset: TrainingDataset, count: int, seed: int) -> list[int]:
    if not 1 <= count <= len(dataset):
        raise ValueError("Probe count must fit its partition")
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(dataset.rows):
        groups[row["session"]][min(len(row["text_int"]) // 30, 5)].append(i)
    rng = random.Random(seed)
    sessions = sorted(groups)
    rng.shuffle(sessions)
    bins = {}
    for session in sessions:
        bins[session] = sorted(groups[session])
        rng.shuffle(bins[session])
        for rows in groups[session].values():
            rng.shuffle(rows)
    chosen = []
    while len(chosen) < count:
        for session in sessions:
            available = [b for b in bins[session] if groups[session][b]]
            if available:
                selected = available[0]
                chosen.append(groups[session][selected].pop())
                bins[session].remove(selected)
                bins[session].append(selected)
                if len(chosen) == count:
                    return chosen
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new diagnostic output")
    torch.set_num_threads(4)
    config = json.loads(Path("configs/causal-primary-repaired-v1.json").read_text())
    data = Path("prepared/mona-data-v1")
    datasets = {role: TrainingDataset(data, role, config) for role in ("train", "dev")}
    samples = {}
    statistics = {}
    for role, dataset in datasets.items():
        samples[role] = [{key: value.cuda() if isinstance(value, torch.Tensor) else value
                          for key, value in dataset[i].items()}
                         for i in select_indices(dataset, 32, 20261021)]
        print(f"Loaded {role} diagnostic: {len(samples[role])}", flush=True)
        sizes = np.asarray([len(r["text_int"]) for r in dataset.rows])
        statistics[role] = {"count": len(dataset), "families": dict(Counter(r["family"] for r in dataset.rows)),
                            "target_lengths": np.percentile(sizes, [0, 25, 50, 75, 95, 100]).tolist(),
                            "sessions": dict(Counter(r["session"] for r in dataset.rows))}
    result = {"data_sha256": sha256(data / "provenance.json"), "cohorts": statistics,
              "test_access": False, "checkpoints": []}
    for path in args.checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        module = MONATrainingModule(**saved["hyper_parameters"]).cuda()
        module.load_state_dict(saved["state_dict"], strict=True)
        row = {"path": str(path), "sha256": sha256(path), "step": saved["global_step"],
               "epoch": saved["epoch"], "config": module.config}
        for role, cohort in samples.items():
            row[role] = evaluate(module, cohort)
        row["representations"] = representation_trace(module, samples["train"][0])
        row["input_rms"] = [float(s["raw_emg"].square().mean().sqrt()) for s in samples["train"]]
        selected = samples["train"][:8]
        clean = evaluate(module, selected)
        zeroed = evaluate(module, [{**s, "raw_emg": torch.zeros_like(s["raw_emg"])} for s in selected])
        row["zero_input"] = {"clean_per": clean["per"], "zero_per": zeroed["per"],
                             "changed": sum(a["predicted"] != b["predicted"]
                                            for a, b in zip(clean["samples"], zeroed["samples"]))}
        module.train()
        module.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms, pred, lengths = module.objective(samples["train"][:2])
        terms["loss"].backward()
        row["gradients"] = {name: float(value.grad.float().norm()) for name, value in (
            ("first_conv", module.network.emg_conv_blocks[0].conv1.weight),
            ("latent", module.network.emg_latent_linear.weight),
            ("first_attention", module.network.transformer.layers[0].self_attn.w_q),
            ("last_attention", module.network.transformer.layers[-1].self_attn.w_q),
            ("head", module.network.w_out.weight))}
        row["training_objective"] = float(terms["loss"].detach())
        row["optimizer_lr"] = saved["optimizer_states"][0]["param_groups"][0]["lr"]
        result["checkpoints"].append(row)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"path": str(path), "step": row["step"],
                          "train_per": row["train"]["per"], "train_nonempty": row["train"]["nonempty"],
                          "dev_per": row["dev"]["per"], "dev_nonempty": row["dev"]["nonempty"],
                          "features": row["representations"], "gradients": row["gradients"]}), flush=True)
        del saved, module, pred, terms
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
