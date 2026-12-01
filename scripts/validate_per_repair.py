"""Matched bounded adaptation controls; select on calibration, then confirm once."""

import argparse
from copy import copy, deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.emg_augmentation import augment_raw_emg
from mona_runtime.error_analysis import align_errors, summarize, greedy_ids
from mona_runtime.training import MONATrainingModule, TrainingDataset
from scripts.calibrate_phone_decoder import split_group, paired_interval
from scripts.diagnose_fullcohort import select_indices


def evaluate(module: MONATrainingModule, samples: list[dict]) -> list[dict]:
    module.eval()
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for offset in range(0, len(samples), 2):
            batch = samples[offset:offset + 2]
            x, lengths = module._pad([s["raw_emg"] for s in batch], module.config["window_samples"])
            pred = module.network(x, lengths).float().cpu().numpy()
            for sample, logits in zip(batch, pred):
                hypothesis = greedy_ids(logits[:len(sample["raw_emg"]) // 8], 40)
                errors = align_errors(sample["text_int"].tolist(), hypothesis)
                errors.pop("operations")
                rows.append({"id": sample["id"], "predicted": hypothesis, **errors})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/per-improvement-protocol-v1.json"))
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        parser.error("Never overwrite or implicitly resume an ablation")
    if not torch.cuda.is_available():
        parser.error("CUDA required for the declared full-width controls")
    free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    if min(int(value) for value in free.splitlines()) < 18000:
        parser.error("Insufficient GPU memory; other processes are never stopped")
    torch.set_num_threads(4)
    protocol = json.loads(args.protocol.read_text())
    config = json.loads(Path("configs/causal-primary-stable-v2.json").read_text())
    config.update(learning_rate=protocol["finetune_learning_rate"], warmup_steps=protocol["finetune_warmup_steps"],
                  lr_schedule="constant", optimization_diagnostics=False)
    seed = protocol["seed"]
    prepared = Path("prepared/mona-data-v1")
    train = TrainingDataset(prepared, "train", config)
    dev = TrainingDataset(prepared, "dev", config)
    chosen = []
    for family, name in (("silent_parallel_data", "silent"), ("nonparallel_data", "voiced")):
        subset = copy(train)
        subset.rows = [r for r in train.rows if r["family"] == family]
        chosen.extend(subset.rows[i]["id"] for i in select_indices(subset, protocol["training_cohort"][name], seed))
    by_id = {r["id"]: r for r in train.rows}
    cal_metadata = [r for r in dev.rows if split_group(r["text"], seed, protocol["calibration_fraction"]) == "calibration"]
    confirm_metadata = [r for r in dev.rows if r not in cal_metadata]
    if set(chosen) & {r["id"] for r in dev.rows}:
        raise ValueError("Training/development leakage")
    args.output.mkdir(parents=True)
    initial_path = Path("prepared/causal-primary-stable-20261022-0300/model.pt")
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    data_hash = sha256(prepared / "provenance.json")
    lineage = {"protocol": protocol, "protocol_sha256": sha256(args.protocol),
        "initial_sha256": sha256(initial_path), "data_sha256": data_hash,
        "train_ids": chosen, "calibration_ids": [r["id"] for r in cal_metadata],
        "confirmation_ids": [r["id"] for r in confirm_metadata],
        "config": config, "test_access": False, "full_training": False,
        "optimizer_policy": "Fresh matched AdamW and50-update warmup in every arm; not resume of the200epoch run",
        "source_sha256": {str(p): sha256(p) for p in (Path(__file__), Path("mona_runtime/training.py"),
            Path("mona_runtime/emg_augmentation.py"), Path("mona_cpu.py"), Path("transformer.py"))}}
    (args.output / "lineage.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")

    def load_sample(dataset: TrainingDataset, row: dict) -> dict:
        return {"id": row["id"], "raw_emg": dataset._causal_raw(row).cuda(),
                "text_int": torch.tensor(row["text_int"], dtype=torch.long, device="cuda")}

    samples = [load_sample(train, by_id[ident]) for ident in chosen]
    calibration = [load_sample(dev, row) for row in cal_metadata]
    # One fixed batch schedule for all arms; augmentation has a separate RNG.
    rng = random.Random(seed)
    batches = []
    while len(batches) < protocol["finetune_steps"]:
        order = list(range(len(samples)))
        rng.shuffle(order)
        batches.extend([order[i:i + 2] for i in range(0, len(order), 2)])
    batches = batches[:protocol["finetune_steps"]]
    report = {"lineage": lineage, "arms": {}, "confirmation_accessed": False}
    baseline_calibration = None
    for arm in protocol["finetune_arms"]:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        module = MONATrainingModule(config, initial["tokens"], data_hash).cuda()
        module.network.load_state_dict(initial["state_dict"], strict=True)
        setup = module.configure_optimizers()
        optimizer, scheduler = setup["optimizer"], setup["lr_scheduler"]["scheduler"]
        initial_rows = evaluate(module, calibration)
        baseline_calibration = baseline_calibration or initial_rows
        best_per = summarize(initial_rows)["per"]
        best_step = 0
        model_path = args.output / f"{arm}.pt"

        def save_model() -> None:
            torch.save({"state_dict": module.network.state_dict(), "config": config["model"],
                        "tokens": initial["tokens"], "window_samples": config["window_samples"],
                        "preprocessing": config["preprocessing"], "data_sha256": data_hash,
                        "ablation_arm": arm, "step": best_step, "live_qualified": False}, model_path)

        save_model()
        trace = []
        aug_rng = torch.Generator().manual_seed(seed + 731)
        started = time.perf_counter()
        for step, batch_ids in enumerate(batches, 1):
            batch = [samples[i] for i in batch_ids]
            if arm != "no_augmentation":
                gain = tuple(protocol["channel_gain_range"]) if arm == "time_shift_channel_gain" else (1.0, 1.0)
                batch = [{**row, "raw_emg": augment_raw_emg(row["raw_emg"], aug_rng,
                    protocol["maximum_raw_shift_samples"], gain)} for row in batch]
            module.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                terms, _, _ = module.objective(batch)
            terms["loss"].backward()
            gradient = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if step % 250 == 0 or step == len(batches):
                rows = evaluate(module, calibration)
                metrics = summarize(rows)
                event = {"arm": arm, "step": step, "loss": float(terms["loss"].detach()),
                         "gradient_norm": float(gradient), "calibration": metrics,
                         "seconds": time.perf_counter() - started}
                trace.append(event)
                if metrics["per"] < best_per:
                    best_per, best_step = metrics["per"], step
                    save_model()
                print(json.dumps(event), flush=True)
                with (args.output / "trace.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
                if metrics["empty"] > len(calibration) / 2:
                    raise RuntimeError("Fine-tuning degraded to predominantly empty calibration outputs")
        report["arms"][arm] = {"best_calibration_per": best_per, "best_step": best_step,
            "model_path": str(model_path), "model_sha256": sha256(model_path), "trace": trace,
            "completed_steps": len(batches)}
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        del module, optimizer, scheduler, setup, terms
        torch.cuda.empty_cache()

    selected_arm = min(report["arms"], key=lambda arm: report["arms"][arm]["best_calibration_per"])
    confirmation = [load_sample(dev, row) for row in confirm_metadata]
    module = MONATrainingModule(config, initial["tokens"], data_hash).cuda()
    module.network.load_state_dict(initial["state_dict"], strict=True)
    baseline_confirm = evaluate(module, confirmation)
    comparisons = {}
    # Access confirmation only after arm selection; do not choose another arm on its result.
    for arm in dict.fromkeys([selected_arm, "no_augmentation"]):
        saved = torch.load(report["arms"][arm]["model_path"], map_location="cpu", weights_only=True)
        module.network.load_state_dict(saved["state_dict"], strict=True)
        rows = evaluate(module, confirmation)
        comparisons[arm] = {"metrics": summarize(rows), "rows": rows,
            "interval_vs_original": paired_interval(baseline_confirm, rows, seed, protocol["bootstrap_replicates"])}
    candidate = comparisons[selected_arm]
    baseline_metrics = summarize(baseline_confirm)
    gates = {"calibration_improvement": summarize(baseline_calibration)["per"] - report["arms"][selected_arm]["best_calibration_per"] >= protocol["minimum_calibration_per_improvement"],
             "confirmation_improvement": baseline_metrics["per"] - candidate["metrics"]["per"] >= protocol["minimum_confirmation_per_improvement"],
             "confirmation_interval": candidate["interval_vs_original"]["candidate_minus_baseline_95_interval"][1] < 0,
             "confirmation_nonempty": candidate["metrics"]["empty"] == 0,
             "confirmation_diverse": candidate["metrics"]["unique_predictions"] >= .9 * len(confirmation)}
    report.update(passed=all(gates.values()), gates=gates, selected_arm=selected_arm,
        confirmation_accessed=True, baseline_calibration=summarize(baseline_calibration),
        baseline_confirmation=baseline_metrics, confirmation=comparisons,
        test_access=False, full_training_launched=False, live_qualified=False,
        scope=protocol["confirmation_warning"], completed_utc=datetime.now(timezone.utc).isoformat())
    if selected_arm != "no_augmentation":
        report["augmentation_interval_vs_matched_control"] = paired_interval(
            comparisons["no_augmentation"]["rows"], candidate["rows"], seed, protocol["bootstrap_replicates"])
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "selected_arm": selected_arm,
                      "baseline_confirmation": baseline_metrics, "candidate_confirmation": candidate["metrics"],
                      "gates": gates}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    main()
