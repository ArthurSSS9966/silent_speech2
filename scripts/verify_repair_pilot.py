"""Fail closed before a new primary run; no final-test access or deployment claim."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.training import MONATrainingModule, TrainingDataset
from train_fullwidth_probe import evaluate, gate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tiny", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path(
        "prepared/causal-primary-20261021-0300/diagnostics/pause-20261021/last-preserved.ckpt"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh gate report")
    config = json.loads(args.config.read_text())
    tiny = json.loads(args.tiny.read_text())
    cpu_report = json.loads(Path("reports/fullwidth-cpu-serving-20261021.json").read_text())
    lineages = [(path, json.loads(path.read_text())) for path in args.pilot.glob("provenance-epochs-*.json")]
    lineage_path, lineage = max(lineages, key=lambda row: row[1]["config"]["epochs"])
    pilot_config = lineage["config"]
    pilot_sources = {name.replace("\\", "/"): value for name, value in lineage["source_sha256"].items()}
    expected = {k: v for k, v in pilot_config.items() if k not in {"train_ids", "dev_ids", "epochs"}}
    if expected != {k: v for k, v in config.items() if k != "epochs"}:
        raise ValueError("Pilot and proposed primary recipe differ beyond cohort/epoch budget")
    for key in ("model", "window_samples", "preprocessing", "batch_size", "learning_rate",
                "weight_decay", "warmup_steps", "dropout", "precision"):
        if tiny["config"][key] != config[key]:
            raise ValueError(f"Tiny gate and primary differ: {key}")
    for name in ("mona_cpu.py", "transformer.py", "mona_runtime/training.py"):
        if tiny["source_sha256"][name] != sha256(Path(name)) or pilot_sources[name] != sha256(Path(name)):
            raise ValueError(f"Model/runtime source changed after validation: {name}")
    data_hash = sha256(Path("prepared/mona-data-v1/provenance.json"))
    if lineage["data_sha256"] != data_hash or tiny["data_sha256"] != data_hash:
        raise ValueError("Frozen data lineage differs")
    saved = torch.load(args.pilot / "model.pt", map_location="cpu", weights_only=True)
    module = MONATrainingModule(pilot_config, saved["tokens"], data_hash).cuda()
    module.network.load_state_dict(saved["state_dict"], strict=True)
    train = TrainingDataset(Path("prepared/mona-data-v1"), "train", pilot_config)
    dev = TrainingDataset(Path("prepared/mona-data-v1"), "dev", pilot_config)
    torch.set_num_threads(config.get("threads", 4))

    def materialize(dataset: TrainingDataset) -> list[dict]:
        return [{k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in row.items()}
                for row in dataset]

    training_samples = materialize(train)
    development_samples = materialize(dev)
    training = evaluate(module, training_samples)
    development = evaluate(module, development_samples)
    old = torch.load(args.baseline, map_location="cpu", weights_only=True)
    if old["hyper_parameters"]["data_hash"] != data_hash or old["hyper_parameters"]["tokens"] != saved["tokens"]:
        raise ValueError("Before/after baseline has different data or token lineage")
    baseline_module = MONATrainingModule(**old["hyper_parameters"]).cuda()
    baseline_module.load_state_dict(old["state_dict"], strict=True)
    baseline = evaluate(baseline_module, development_samples)
    del baseline_module, old
    selected = training_samples[:8]
    clean = evaluate(module, selected)
    zeroed = evaluate(module, [{**s, "raw_emg": torch.zeros_like(s["raw_emg"])} for s in selected])
    changed = sum(a["predicted"] != b["predicted"] for a, b in zip(clean["samples"], zeroed["samples"]))
    result = json.loads((args.pilot / "result.json").read_text())
    checkpoint = torch.load(result["best_checkpoint"], map_location="cpu", weights_only=True)
    module.on_load_checkpoint(checkpoint)
    optimizer_steps = {int(v["step"]) for v in checkpoint["optimizer_states"][0]["state"].values()}
    export_identical = all(torch.equal(v.cpu(), checkpoint["state_dict"]["network." + k])
                           for k, v in saved["state_dict"].items())
    optimizer_valid = (optimizer_steps == {checkpoint["global_step"]}
                       and checkpoint["lr_schedulers"][0]["last_epoch"] == checkpoint["global_step"])
    gates = {
        "fullwidth_tiny_overfit": tiny["passed"] and gate(tiny["final"], 8) and tiny["strict_reload_verified"],
        "tiny_full_learning_rate": tiny["completed_steps"] >= config["warmup_steps"] + 500
                                   and tiny.get("consecutive_full_lr_passes", 0) >= 3,
        "cpu_serving_compatibility": cpu_report["passed"]
                                     and cpu_report["checkpoint_sha256"] == tiny["checkpoint_sha256"],
        "pilot_training_learned": training["per"] < 0.5 and training["nonempty"] >= .95 * len(train),
        "pilot_development_noncollapsed": development["per"] < 1.0 and development["nonempty"] >= .9 * len(dev)
                                          and development["unique_predictions"] >= 8,
        "matched_development_improvement": development["per"] < baseline["per"],
        "input_dependence": changed >= 6 and zeroed["per"] > clean["per"] + .2,
        "strict_export_matches_best_checkpoint": export_identical,
        "optimizer_scheduler_resume_contract": optimizer_valid,
        "no_persistent_collapse": not (args.pilot / "collapse.json").exists(),
        "pilot_scope_is_subset": result.get("full_training") is False
                                 and result.get("train_examples") == len(train)
                                 and result.get("dev_examples") == len(dev),
    }
    report = {"passed": all(gates.values()), "gates": gates, "config": config,
              "config_sha256": sha256(args.config), "tiny_report": str(args.tiny),
              "tiny_report_sha256": sha256(args.tiny), "pilot": str(args.pilot),
              "cpu_report": "reports/fullwidth-cpu-serving-20261021.json",
              "cpu_report_sha256": sha256(Path("reports/fullwidth-cpu-serving-20261021.json")),
              "pilot_lineage": str(lineage_path), "pilot_epochs": pilot_config["epochs"],
              "pilot_model_sha256": sha256(args.pilot / "model.pt"), "data_sha256": data_hash,
              "source_sha256": {name: sha256(Path(name)) for name in (
                  *tiny["source_sha256"], "scripts/verify_repair_pilot.py",
                  "scripts/prepare_repair_pilot.py", "scripts/launch_repaired_training.ps1")},
              "training": training, "development": development,
              "baseline_development": baseline, "baseline_checkpoint": str(args.baseline),
              "baseline_checkpoint_sha256": sha256(args.baseline),
              "input_probe": {"clean": clean, "zeroed": zeroed, "changed_count": changed},
              "checkpoint_global_step": checkpoint["global_step"], "test_access": False,
              "scope": "Engineering restart gate; small development cohort reused for diagnostics, not independent WER or live qualification"}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "gates": gates,
                      "train_per": training["per"], "dev_per": development["per"],
                      "dev_nonempty": development["nonempty"], "report": str(args.output)}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
