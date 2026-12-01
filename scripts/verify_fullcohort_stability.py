"""Authorize only continuation of a stable last checkpoint, never a cherry-picked best."""

import argparse
import csv
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.training import MONATrainingModule, TrainingDataset, config_contract, learning_rate_multiplier
from scripts.diagnose_fullcohort import select_indices
from train_fullwidth_probe import evaluate, representation_trace


def stability_gates(history: list[dict], protocol: dict) -> dict[str, bool]:
    tail = history[-protocol["recent_validations"]:]
    enough = len(tail) == protocol["recent_validations"]
    return {
        "completed_fullcohort_budget": bool(history) and history[-1]["epoch"] + 1 >= protocol["validation_epochs"],
        "beyond_previous_failure": bool(history) and history[-1]["step"] + 1 >= protocol["minimum_optimizer_steps"]
                                   and history[-1]["step"] + 1 > protocol["previous_failure_step"],
        "recent_development_per": enough and all(x["val_per"] < protocol["maximum_recent_dev_per"] for x in tail),
        "recent_development_nonempty": enough and all(x["val_empty_fraction"] <= protocol["maximum_recent_empty_fraction"] for x in tail),
        "no_late_development_regression": enough and tail[-1]["val_per"] <= min(x["val_per"] for x in tail) + protocol["maximum_recent_per_regression"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/causal-primary-stable-v2.json"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/fullcohort-stability-v2.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/fullcohort-stability-gate-v2.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite an acceptance report")
    torch.set_num_threads(4)
    config = json.loads(args.config.read_text())
    protocol = json.loads(args.protocol.read_text())
    probe_path = Path("reports/fullcohort-stability-probes-v2.json")
    frozen_probe = json.loads(probe_path.read_text())
    lineage_path = args.run / f"provenance-epochs-{protocol['validation_epochs']}.json"
    lineage = json.loads(lineage_path.read_text())
    result = json.loads((args.run / "result.json").read_text())
    checkpoint_path = args.run / "checkpoints/last.ckpt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    with (args.run / "metrics/version_0/metrics.csv").open(newline="", encoding="utf-8") as stream:
        history = [{"epoch": int(row["epoch"]), "step": int(row["step"]),
                    **{key: float(row[key]) for key in ("val_per", "val_empty_fraction", "val_blank_probability")}}
                   for row in csv.DictReader(stream) if row.get("val_per")]
    gates = stability_gates(history, protocol)
    prepared = Path("prepared/mona-data-v1")
    data_hash = sha256(prepared / "provenance.json")
    train = TrainingDataset(prepared, "train", config)
    dev = TrainingDataset(prepared, "dev", config)
    gates["uncapped_frozen_full_cohort"] = (
        result["full_training"] is True and len(train) == protocol["expected_train_examples"]
        and len(dev) == protocol["expected_dev_examples"]
        and lineage["train_ids"] == [r["id"] for r in train.rows]
        and lineage["dev_ids"] == [r["id"] for r in dev.rows]
        and not config.get("train_ids") and not config.get("dev_ids")
        and not config.get("train_limit") and not config.get("dev_limit"))
    source_hashes = {key.replace("\\", "/"): value for key, value in lineage["source_sha256"].items()}
    gates["source_config_data_unchanged"] = (
        all(sha256(Path(name)) == value for name, value in source_hashes.items())
        and lineage["data_sha256"] == data_hash
        and config_contract(lineage["config"]) == config_contract(config))
    module = MONATrainingModule(config, train.tokens, data_hash).cuda()
    module.on_load_checkpoint(checkpoint)
    module.load_state_dict(checkpoint["state_dict"], strict=True)
    steps = int(checkpoint["global_step"])
    optimizer = module.configure_optimizers()
    optimizer["optimizer"].load_state_dict(checkpoint["optimizer_states"][0])
    optimizer["lr_scheduler"]["scheduler"].load_state_dict(checkpoint["lr_schedulers"][0])
    expected_lr = config["learning_rate"] * learning_rate_multiplier(steps, config["warmup_steps"], config["lr_schedule"])
    gates["strict_last_checkpoint_resume"] = (
        checkpoint["epoch"] + 1 == protocol["validation_epochs"]
        and checkpoint["lr_schedulers"][0]["last_epoch"] == steps
        and {int(s["step"]) for s in checkpoint["optimizer_states"][0]["state"].values()} == {steps}
        and abs(optimizer["optimizer"].param_groups[0]["lr"] - expected_lr) < 1e-12
        and checkpoint.get("collapse_streak", 0) == 0)

    def materialize(dataset: TrainingDataset, indices: list[int]) -> list[dict]:
        return [{key: value.cuda() if isinstance(value, torch.Tensor) else value
                 for key, value in dataset[index].items()} for index in indices]

    index = {row["id"]: i for i, row in enumerate(train.rows)}
    if (frozen_probe["protocol_sha256"] != sha256(args.protocol)
            or frozen_probe["data_sha256"] != data_hash
            or len(frozen_probe["train_ids"]) != protocol["probe_examples"]
            or len(set(frozen_probe["train_ids"])) != protocol["probe_examples"]
            or not set(frozen_probe["train_ids"]) <= set(index)):
        raise ValueError("Frozen training probe lineage changed")
    training_samples = materialize(train, [index[ident] for ident in frozen_probe["train_ids"]])
    training = evaluate(module, training_samples)
    development = evaluate(module, materialize(dev, list(range(len(dev)))))
    clean = evaluate(module, training_samples[:8])
    zero = evaluate(module, [{**s, "raw_emg": torch.zeros_like(s["raw_emg"])} for s in training_samples[:8]])
    changed = sum(a["predicted"] != b["predicted"] for a, b in zip(clean["samples"], zero["samples"]))
    gates["training_probe_learned"] = (training["per"] < protocol["maximum_probe_training_per"]
                                        and training["nonempty"] >= protocol["minimum_probe_nonempty"]
                                        and training["unique_predictions"] >= protocol["minimum_probe_unique"])
    gates["last_checkpoint_full_development_matches"] = (abs(development["per"] - history[-1]["val_per"]) < .005
        and development["nonempty"] >= len(dev) * (1 - protocol["maximum_recent_empty_fraction"]))
    gates["input_dependence"] = (changed >= protocol["minimum_zero_input_changed"]
                                  and zero["per"] >= clean["per"] + protocol["minimum_zero_input_per_gap"])
    gates["no_persistent_collapse"] = not (args.run / "collapse.json").exists()
    from mona_cpu import MONACPU
    serving = MONACPU(config["model"]).cuda().eval()
    serving.load_state_dict(module.network.state_dict(), strict=True)
    raw, lengths = module._pad([training_samples[0]["raw_emg"]], config["window_samples"])
    module.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = module.network(raw, lengths)
        actual = serving(raw, lengths)
    gates["strict_serving_roundtrip"] = torch.equal(expected, actual)
    gates["primary_recipe_capacity"] = (config["epochs"] == 200 and config["batch_size"] == 2
        and config["precision"] == "bf16-mixed" and config["model"]["d_model"] == 768
        and config["model"]["attn_layers"] == 6)
    source_hashes.update({name: sha256(Path(name)) for name in (
        "scripts/diagnose_fullcohort.py", "scripts/verify_fullcohort_stability.py",
        "scripts/run_fullcohort_stability.ps1", "scripts/launch_stable_training.ps1")})
    report = {"passed": all(gates.values()), "gates": gates, "config": config,
        "config_path": str(args.config), "config_sha256": sha256(args.config),
        "protocol": protocol, "protocol_path": str(args.protocol), "protocol_sha256": sha256(args.protocol),
        "probe_path": str(probe_path), "probe_sha256": sha256(probe_path),
        "source_sha256": source_hashes, "data_sha256": data_hash, "trial": str(args.run),
        "trial_lineage_sha256": sha256(lineage_path), "validation_history": history,
        "resume_checkpoint": str(checkpoint_path.resolve()), "resume_checkpoint_sha256": sha256(checkpoint_path),
        "resume_global_step": steps, "resume_epoch": checkpoint["epoch"],
        "restart_policy": "Explicitly resume the verified last full-cohort checkpoint, optimizer/scheduler/RNG; 200 total epochs, not 200 additional. Never fresh-initialize.",
        "training_probe": training, "development": development,
        "input_probe": {"clean": clean, "zero": zero, "changed": changed},
        "representation_trace": representation_trace(module, training_samples[0]),
        "test_access": False, "model_quality_qualified": False,
        "scope": "Full-cohort optimization stability, not independent final-test WER or live qualification"}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "gates": gates, "step": steps,
                      "train_probe_per": training["per"], "dev_per": development["per"]}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
