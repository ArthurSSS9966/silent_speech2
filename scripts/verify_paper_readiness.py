"""Seal CPU parity/regressions and a real train-only multimodal smoke test."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_runtime.paper_data import SpeechWithoutSideEffects
from mona_runtime.paper_recipe import build_original_model, original_definitions, source_hashes
from prepared_data import PreparedEMGDataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Do not overwrite verification evidence")
    recipe_path = Path("configs/paper-reproduction-v1.json")
    recipe = json.loads(recipe_path.read_text())
    torch.set_num_threads(2)
    log_path = args.output.with_suffix(".tests.log")
    with log_path.open("w", encoding="utf-8") as handle:
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                                stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise ValueError(f"Regression suite failed: {log_path}")
    train = PreparedEMGDataset(Path(recipe["prepared"]), "train", recipe["partition_profile"])
    positions = [min((i for i, r in enumerate(train.rows) if r["family"] == family),
                     key=lambda i: train.rows[i]["shape"][0])
                 for family in ("silent_parallel_data", "nonparallel_data")]
    speech = SpeechWithoutSideEffects(cache_dir=Path(recipe["speech_cache"]),
                                     prepared=Path(recipe["prepared"]), require_source=True)
    items = [train[i] for i in positions] + [speech[0]]
    model = build_original_model(recipe, model_overrides=dict(d_model=16, num_heads=2,
                                                              attn_layers=1, d_inner=32))
    batch = original_definitions()["collate_gaddy_or_speech"](items)
    values = model(batch)
    terms = model.calc_loss(**values)
    terms["loss"].backward()
    branch_gradients = {key: float(getattr(model, key).weight.grad.abs().sum()) for key in
                        ("emg_latent_linear", "audio_latent_linear", "w_out")}
    if not all(v > 0 for v in branch_gradients.values()) or not torch.isfinite(terms["loss"]):
        raise ValueError("Real train-only multimodal CPU smoke failed")
    files = source_hashes()
    for name in ("scripts/verify_paper_readiness.py", "scripts/launch_paper_reproduction.ps1",
                 "tests/test_paper_recipe.py", "configs/paper-reproduction-v1.json"):
        files[name] = sha256(Path(name))
    report = dict(cpu_verified=True, efficacy_verified=False, full_training_authorized=False,
        regression_exit_code=result.returncode, regression_log=str(log_path),
        regression_log_sha256=sha256(log_path), source_sha256=files,
        recipe_sha256=sha256(recipe_path), data_sha256=sha256(Path(recipe["prepared"]) / "provenance.json"),
        baseline_model_sha256=sha256(Path(recipe["baseline_model"])),
        baseline_diagnostic_index_sha256=sha256(Path(recipe["baseline_diagnostic_index"])),
        smoke=dict(capacity="16-wide one-layer CPU infrastructure check, NOT the efficacy gate",
                   training_emg_ids=[train.rows[i]["id"] for i in positions], speech_source_index=speech.mapping[0],
                   losses={k: float(torch.as_tensor(terms[k]).detach()) for k in
                           ("loss", "emg_ctc_loss", "audio_ctc_loss", "cross_contrastive_loss")},
                   branch_gradients=branch_gradients),
        full_width_cuda_validation_pending=True, data_index_pending=not (Path(recipe["index"]) / "index.json").is_file(),
        final_test_access=False)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
