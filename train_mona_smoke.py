"""Bounded, from-scratch MONA-family CTC learnability test on training data only."""

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from audit_training_data import sha256
from mona_cpu import MONACPU
from prepared_data import PreparedEMGDataset
from prepare_training import ctc_min_frames, validate_targets


def edit_distance(reference: list[int], hypothesis: list[int]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, target in enumerate(reference, 1):
        current = [i]
        for j, predicted in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (target != predicted)))
        previous = current
    return previous[-1]


def greedy_phones(log_probs: torch.Tensor, blank: int) -> list[int]:
    return [x for x in torch.unique_consecutive(log_probs.argmax(-1)).tolist() if x != blank]


def evaluate(model: nn.Module, samples: list[dict], blank: int) -> dict[str, Any]:
    model.eval()
    rows = []
    window = max(len(s["raw_emg"]) for s in samples)
    with torch.inference_mode():
        for sample in samples:
            raw = sample["raw_emg"]
            padded = torch.nn.functional.pad(raw, (0, 0, 0, window - len(raw)))
            logits = model(padded.unsqueeze(0), torch.tensor([len(raw)]))[0, :len(raw) // 8]
            predicted = greedy_phones(logits, blank)
            target = sample["text_int"].tolist()
            rows.append({"id": sample["id"], "reference": target, "predicted": predicted,
                         "edits": edit_distance(target, predicted), "target_length": len(target),
                         "blank_fraction": float((logits.argmax(-1) == blank).float().mean())})
    denominator = sum(r["target_length"] for r in rows)
    return {"training_phone_error": sum(r["edits"] for r in rows) / denominator,
            "nonempty_count": sum(bool(r["predicted"]) for r in rows), "samples": rows}


def select_samples(dataset: PreparedEMGDataset, count: int, max_frames: int) -> list[dict]:
    selected = []
    sessions: dict[str, int] = {}
    used_targets = set()
    candidates = sorted(range(len(dataset)), key=lambda i: (
        len(dataset.rows[i]["text_int"]), dataset.rows[i]["id"]))
    for index in candidates:
        row = dataset.rows[index]
        if row["family"] != "silent_parallel_data" or not 12 <= len(row["text_int"]) <= 45:
            continue
        if sessions.get(row["session"], 0) >= max(2, count // 4):
            continue
        if tuple(row["text_int"]) in used_targets or row["shape"][0] * 0.087 > max_frames:
            continue
        sample = dataset[index]
        if len(sample["raw_emg"]) // 8 > max_frames:
            continue
        selected.append(sample)
        sessions[row["session"]] = sessions.get(row["session"], 0) + 1
        used_targets.add(tuple(row["text_int"]))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError("Insufficient eligible, short, training-only silent utterances")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--utterances", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=450)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--preprocessing", choices=["prepared-v1", "causal-v1"], default="prepared-v1")
    args = parser.parse_args()
    if args.output.exists() or not 8 <= args.utterances <= 16 or args.steps < 1:
        parser.error("Use a new output directory, 8-16 utterances and positive steps")
    if args.d_model < 16 or args.d_model % 4 or args.layers < 1 or args.lr <= 0:
        parser.error("Invalid model/optimizer configuration")
    args.output.mkdir(parents=True)
    source_hashes = {name: sha256(Path(__file__).parent / name) for name in (
        "train_mona_smoke.py", "mona_cpu.py", "transformer.py", "prepared_data.py", "safe_assets.py")}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.preprocessing == "causal-v1":
        from mona_runtime.training import TrainingDataset
        dataset = TrainingDataset(args.prepared, "train", {"window_samples": args.max_frames * 8,
                                  "preprocessing": "causal-v1"})
    else:
        dataset = PreparedEMGDataset(args.prepared, "train")
    samples = select_samples(dataset, args.utterances, args.max_frames)
    config = {"input_channels": 8, "d_model": args.d_model, "num_heads": 4,
              "attn_layers": args.layers, "d_inner": args.d_model * 4,
              "num_outs": len(dataset.tokens), "relative_positional_distance": 100,
              "latent_affine": True}
    model = MONACPU(config)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    criterion = nn.CTCLoss(blank=dataset.blank_id, zero_infinity=False)
    batch = nn.utils.rnn.pad_sequence([s["raw_emg"] for s in samples], batch_first=True)
    raw_lengths = torch.tensor([len(s["raw_emg"]) for s in samples])
    frame_lengths = raw_lengths // 8
    targets = torch.cat([s["text_int"] for s in samples])
    target_lengths = torch.tensor([len(s["text_int"]) for s in samples])
    trace = []
    initial = evaluate(model, samples, dataset.blank_id)
    result = initial
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch, raw_lengths)
        for sample, frames in zip(samples, frame_lengths.tolist()):
            validate_targets(sample["text_int"].tolist(), frames, dataset.blank_id)
        loss = criterion(logits.transpose(0, 1), targets, frame_lengths, target_lengths)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite CTC loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            result = evaluate(model, samples, dataset.blank_id)
            event = {"step": step, "loss": float(loss.detach()), "gradient_norm": float(norm),
                     "training_phone_error": result["training_phone_error"],
                     "nonempty_count": result["nonempty_count"]}
            trace.append(event)
            print(json.dumps(event), flush=True)
            if result["training_phone_error"] <= 0.05 and result["nonempty_count"] == len(samples):
                break
    passed = result["training_phone_error"] <= 0.05 and result["nonempty_count"] == len(samples)
    report = {"passed": passed, "scope": "Reduced MONA-family, from-scratch training-only learnability; not WER/generalization",
              "seed": args.seed, "config": config, "source_sha256": source_hashes,
              "preprocessing": args.preprocessing,
              "optimizer": {"lr": args.lr, "weight_decay": 0.0},
              "dropout": 0.0, "device": "cpu", "padding": "fixed-window right padding; attention key mask and true CTC lengths; matching eval window",
              "initial": initial, "final": result, "trace": trace, "completed_steps": step,
              "wall_seconds": time.perf_counter() - started,
              "prepared_manifest_sha256": sha256(args.prepared / "manifest.json"),
              "normalizers_sha256": sha256(args.prepared / "normalizers.npz"),
              "target_checks": [{"id": s["id"], "input_frames": len(s["raw_emg"]) // 8,
                                 "minimum_ctc_frames": ctc_min_frames(s["text_int"].tolist()),
                                 "target_length": len(s["text_int"])} for s in samples],
              "limitations": ["No development/test inference, published-model reproduction or live-device qualification.",
                              "Full model width, joint speech/contrastive losses and CUDA training are not tested."]}
    if passed:
        checkpoint = args.output / "model.pt"
        torch.save({"state_dict": model.state_dict(), "config": config, "tokens": dataset.tokens,
                    "seed": args.seed, "manifest_sha256": report["prepared_manifest_sha256"],
                    "preprocessing": args.preprocessing}, checkpoint)
        restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
        replay = MONACPU(restored["config"])
        replay.load_state_dict(restored["state_dict"], strict=True)
        reloaded = evaluate(replay, samples, dataset.blank_id)
        if reloaded != result:
            raise ValueError("Saved/reloaded model predictions differ")
        report["checkpoint_sha256"] = sha256(checkpoint)
        report["reload_predictions_identical"] = True
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "steps": step, "training_phone_error": result["training_phone_error"],
                      "report": str((args.output / "report.json").resolve())}), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
