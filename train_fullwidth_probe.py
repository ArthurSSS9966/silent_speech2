"""Full-capacity, training-only CTC overfit gate using the primary runtime path."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import numpy as np
import torch

from audit_training_data import sha256
from mona_runtime.training import MONATrainingModule, TrainingDataset
from train_mona_smoke import edit_distance, greedy_phones, select_samples


def evaluate(module: MONATrainingModule, samples: list[dict]) -> dict[str, Any]:
    """Use fixed-window, batch-one serving semantics and FP32 CTC logits."""
    module.eval()
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for sample in samples:
            raw = sample["raw_emg"]
            x, lengths = module._pad([raw], module.config["window_samples"])
            logits = module.network(x, lengths)[0, :len(raw) // 8].float()
            predicted = greedy_phones(logits, len(module.tokens) - 1)
            target = sample["text_int"].tolist()
            rows.append({"id": sample["id"], "reference": target, "predicted": predicted,
                         "edits": edit_distance(target, predicted), "phones": len(target),
                         "blank_probability": float(logits[:, -1].exp().mean()),
                         "blank_fraction": float((logits.argmax(-1) == len(module.tokens) - 1).float().mean())})
    return {"per": sum(r["edits"] for r in rows) / sum(r["phones"] for r in rows),
            "nonempty": sum(bool(r["predicted"]) for r in rows),
            "unique_predictions": len({tuple(r["predicted"]) for r in rows}), "samples": rows}


def representation_trace(module: MONATrainingModule, sample: dict) -> dict:
    rows = {}
    handles = []
    valid = len(sample["raw_emg"]) // 8

    def capture(name: str):
        def hook(_module, _args, output):
            value = output[:valid, 0].detach().float()
            rows[name] = {"temporal_std": float(value.std(dim=0).mean()),
                          "rms": float(value.square().mean().sqrt())}
        return hook

    for i, layer in enumerate(module.network.transformer.layers):
        handles.append(layer.register_forward_hook(capture(f"transformer_{i}")))
    try:
        evaluate(module, [sample])
    finally:
        for handle in handles:
            handle.remove()
    return rows


def gate(result: dict, count: int) -> bool:
    return result["per"] <= 0.05 and result["nonempty"] == count and result["unique_predictions"] == count


def batch_statistics_probe(module: MONATrainingModule, samples: list[dict]) -> dict:
    """Isolate the current-batch/eval normalization gap without optimizer updates."""
    module.eval()
    buffers = {name: value.clone() for name, value in module.named_buffers()}
    for layer in module.modules():
        if isinstance(layer, torch.nn.BatchNorm1d):
            layer.train()
    rows = []
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for offset in range(0, len(samples), 2):
                batch = samples[offset:offset + 2]
                x, lengths = module._pad([r["raw_emg"] for r in batch], module.config["window_samples"])
                predictions = module.network(x, lengths)
                for sample, pred in zip(batch, predictions):
                    target = sample["text_int"].tolist()
                    phones = greedy_phones(pred[:len(sample["raw_emg"]) // 8], len(module.tokens) - 1)
                    rows.append({"id": sample["id"], "reference": target, "predicted": phones,
                                 "edits": edit_distance(target, phones)})
    finally:
        for name, buffer in module.named_buffers():
            buffer.copy_(buffers[name])
        module.eval()
    return {"per": sum(r["edits"] for r in rows) / sum(len(r["reference"]) for r in rows),
            "nonempty": sum(bool(r["predicted"]) for r in rows), "samples": rows,
            "scope": "Batch-two current normalization statistics; dropout disabled; buffers restored; not serving mode"}


def main() -> int:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/causal-primary.json"))
    parser.add_argument("--prepared", type=Path, default=Path("prepared/mona-data-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--norm", choices=["post", "pre"], required=True)
    parser.add_argument("--frontend-norm", choices=["batch", "layer"], default="batch")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--minimum-steps", type=int, default=1500)
    args = parser.parse_args()
    if args.output.exists() or min(args.steps, args.eval_every, args.minimum_steps) < 1 or args.minimum_steps > args.steps:
        parser.error("A fresh output and positive step/evaluation counts are required")
    config = json.loads(args.config.read_text())
    if config["model"]["d_model"] != 768 or config["model"]["attn_layers"] != 6 or config["batch_size"] != 2:
        parser.error("This gate requires full d768/6-layer capacity and batch size two")
    if not torch.cuda.is_available():
        parser.error("CUDA is required; never silently substitute CPU or a smaller model")
    free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    if min(int(x) for x in free.splitlines()) < 18000:
        parser.error("At least 18000 MiB free is required; other processes are never stopped")
    config["model"]["norm_first"] = args.norm == "pre"
    config["model"]["frontend_norm"] = args.frontend_norm
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.set_num_threads(config.get("threads", 4))
    torch.use_deterministic_algorithms(True)
    dataset = TrainingDataset(args.prepared, "train", config)
    samples = select_samples(dataset, 8, 450)
    lineage = {"config": config, "data_sha256": sha256(args.prepared / "provenance.json"),
               "manifest_sha256": sha256(args.prepared / "manifest.json"),
               "ids": [s["id"] for s in samples],
               "source_sha256": {name: sha256(Path(name)) for name in (
                   "train_fullwidth_probe.py", "mona_cpu.py", "transformer.py", "mona_runtime/training.py")},
               "scope": "Training-only full-width learnability; not development/generalization or live qualification"}
    args.output.mkdir(parents=True)
    (args.output / "lineage.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")
    samples = [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in s.items()} for s in samples]
    module = MONATrainingModule(config, dataset.tokens, lineage["data_sha256"]).cuda()
    setup = module.configure_optimizers()
    optimizer = setup["optimizer"]
    scheduler = setup["lr_scheduler"]["scheduler"]
    initial = evaluate(module, samples)
    initial_features = representation_trace(module, samples[0])
    started = time.perf_counter()
    trace = []
    first_pass = None
    stable_passes = 0
    result = initial
    for step in range(1, args.steps + 1):
        offset = ((step - 1) * 2) % len(samples)
        module.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            terms, _, _ = module.objective(samples[offset:offset + 2])
        loss = terms["loss"]
        loss.backward()
        conv_gradient = float(module.network.emg_conv_blocks[0].conv1.weight.grad.float().norm())
        gradient = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            result = evaluate(module, samples)
            stable_passes = stable_passes + 1 if step >= config["warmup_steps"] and gate(result, len(samples)) else 0
            event = {"step": step, "loss": float(loss.detach()), "gradient_norm": float(gradient),
                     "first_conv_gradient": conv_gradient, "lr": scheduler.get_last_lr()[0],
                     "per": result["per"], "nonempty": result["nonempty"],
                     "unique_predictions": result["unique_predictions"],
                     "consecutive_full_lr_passes": stable_passes,
                     "blank_probability": sum(r["blank_probability"] for r in result["samples"]) / len(samples),
                     "seconds": time.perf_counter() - started}
            trace.append(event)
            with (args.output / "trace.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
            print(json.dumps(event), flush=True)
            if gate(result, len(samples)) and first_pass is None:
                first_pass = step
            if gate(result, len(samples)) and step >= args.minimum_steps and stable_passes >= 3:
                break
    passed = gate(result, len(samples)) and step >= args.minimum_steps and stable_passes >= 3
    report = {**lineage, "passed": passed, "initial": initial, "final": result,
              "initial_features": initial_features, "final_features": representation_trace(module, samples[0]),
              "completed_steps": step, "trace": trace, "seconds": time.perf_counter() - started,
              "minimum_gate_step": args.minimum_steps, "first_pass_step": first_pass,
              "consecutive_full_lr_passes": stable_passes,
              "strict_reload_verified": False, "device": torch.cuda.get_device_name(),
              "precision": "bf16-mixed", "validation_or_test_access": False}
    report["current_batch_statistics"] = batch_statistics_probe(module, samples)
    checkpoint = args.output / "model.pt"
    torch.save({"state_dict": module.network.state_dict(), "config": config["model"],
                "tokens": dataset.tokens, "preprocessing": config["preprocessing"],
                "window_samples": config["window_samples"]}, checkpoint)
    # Loading into a fresh runtime network detects training/serving architecture drift.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    from mona_cpu import MONACPU
    restored = MONACPU(saved["config"]).cuda()
    restored.load_state_dict(saved["state_dict"], strict=True)
    module.network = restored
    reloaded = evaluate(module, samples)
    report["strict_reload_verified"] = reloaded == result
    report["checkpoint_sha256"] = sha256(checkpoint)
    report["passed"] = passed and report["strict_reload_verified"]
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "steps": step, "per": result["per"],
                      "reload": report["strict_reload_verified"]}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
