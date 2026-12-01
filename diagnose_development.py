"""Trace a few development utterances; never select or score final-test data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_training_data import load_split, sha256
from kenlm_adapter import make_decoder
from mona_cpu import MONACPU, prepare_emg
from recover_mona_config import recover_dimensions, source_phone_tokens, recover_training_state
from runtime_paths import resolve_paths


def select_development(root: Path, split: Path, limit: int) -> list[Path]:
    dev, _ = load_split(split, allow_duplicate_keys=True)
    selected = []
    for session in sorted((root / "emg_data/silent_parallel_data").iterdir()):
        for metadata in sorted(session.glob("*_info.json")):
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if (info["book"], info["sentence_index"]) in dev:
                selected.append(metadata.with_name(metadata.name.replace("_info.json", "_emg.npy")))
                break
        if len(selected) == limit:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    paths = resolve_paths()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.limit < 1 or args.threads < 1:
        parser.error("limit and threads must be positive")
    torch.set_num_threads(args.threads)
    registry = []
    for candidate in sorted(paths.cache_dir.rglob("*.ckpt")):
        checkpoint = torch.load(candidate, map_location="cpu", weights_only=True)
        registry.append({"path": str(candidate), "sha256": sha256(candidate),
                         "dimensions": recover_dimensions(checkpoint["state_dict"]),
                         "saved": recover_training_state(checkpoint, candidate.parent.parent / "metrics.csv"),
                         "historical_config_verified": False, "quality_qualified": False})
        del checkpoint
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = recover_dimensions(checkpoint["state_dict"])
    model = MONACPU(config).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    tokens = source_phone_tokens(paths.repo / "data_utils.py")
    if len(tokens) != config["num_outs"]:
        raise ValueError("Checkpoint and source token dimensions differ")
    decoder, lm = make_decoder(paths.lm_dir / "cmudict.txt", paths.lm_dir / "lm.binary", tokens,
                               paths.repo / "kenlm/build/lib.win-amd64-cpython-310", "lower")
    samples = []
    for path in select_development(paths.emg_root, paths.split, args.limit):
        x, preprocessing = prepare_emg(path)
        if len(x) // 8 > 2000 or not np.isfinite(x).all():
            raise ValueError(f"Development recording exceeds CPU bounds or is non-finite: {path}")
        with torch.inference_mode():
            emissions = model(torch.from_numpy(x).unsqueeze(0)).contiguous()
        if not torch.isfinite(emissions).all():
            raise ValueError(f"Non-finite emissions: {path}")
        hypotheses = decoder(emissions)
        greedy = torch.unique_consecutive(emissions[0].argmax(-1)).tolist()
        metadata = json.loads(path.with_name(path.name.replace("_emg.npy", "_info.json")).read_text())
        samples.append({"path": str(path), "key": [metadata["book"], metadata["sentence_index"]],
                        "role": "dev_inspected_diagnostic", "reference": metadata["text"],
                        "preprocessing": preprocessing, "emissions_shape": list(emissions.shape),
                        "input_min": float(x.min()), "input_max": float(x.max()), "input_std": float(x.std()),
                        "blank_argmax_fraction": float((emissions.argmax(-1) == len(tokens) - 1).float().mean()),
                        "greedy_phones": [tokens[i] for i in greedy if i != len(tokens) - 1],
                        "transcript": " ".join(hypotheses[0][0].words) if hypotheses[0] else ""})
    report = {"checkpoint_registry": registry, "diagnosed_checkpoint": str(args.checkpoint.resolve()),
              "split_sha256": sha256(paths.split), "samples": samples, "strict_load": True,
              "lm_coverage": lm.coverage(), "decision": "Unqualified debug candidates; repair labels then controlled retraining",
              "limitations": ["No final-test evaluation or benchmark WER.",
                              "Cache label mismatch is confirmed; its historical causal contribution is not isolated.",
                              "Current-source reconstruction does not prove exact historical training config."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "candidates": len(registry),
                      "samples": [{k: s[k] for k in ("path", "blank_argmax_fraction", "transcript")}
                                  for s in samples]}, indent=2))


if __name__ == "__main__":
    main()
