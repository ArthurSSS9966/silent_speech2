"""Frozen development-only filter/grid/crop isolation; no optimization or test access."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from mona_cpu import MONACPU
from mona_runtime.error_analysis import align_errors, greedy_ids, summarize
from mona_runtime.frontend import (BufferedFrontendConfig, BufferedOfflinePreprocessor,
                                   TrainingGridResampler, normalize, training_filters)
from mona_runtime.paper_diagnostics import bounded_forward, cohort_summaries, score_row, summary, word_interval
from mona_runtime.stream import CausalPreprocessor
from prepared_data import PreparedEMGDataset
from scripts.diagnose_paper_model import (assert_unchanged, decoder_context, emit, load_cache,
                                          precision, read_json)
from scripts.run_paper_reproduction import write_json


def original_grid(filtered: np.ndarray) -> np.ndarray:
    times = np.arange(len(filtered)) / 1000
    target = np.arange(0, times[-1], 1 / 689.06)
    return normalize(np.stack([np.interp(target, times, c) for c in filtered.T], axis=1))


def stride(x: np.ndarray) -> np.ndarray:
    if len(x) < 8:
        raise ValueError("Recording cannot produce a complete model frame")
    return np.ascontiguousarray(x[:len(x) // 8 * 8])


def signals(raw: np.ndarray, offline: np.ndarray,
            config: BufferedFrontendConfig) -> tuple[dict[str, np.ndarray], dict]:
    full = training_filters(raw)
    orig = original_grid(full)
    n = len(offline)
    rebuilt = orig[8:8 + n]
    np.testing.assert_allclose(rebuilt, offline, rtol=2e-6, atol=2e-6)
    resampled = TrainingGridResampler().process(full)
    causal = original_grid(training_filters(raw, zero_phase=False))
    old = CausalPreprocessor().process(raw)
    frontend = BufferedOfflinePreprocessor(config=config)
    pieces = [frontend.process(raw[i:i + 100]) for i in range(0, len(raw), 100)]
    pieces.append(frontend.flush())
    buffered = np.concatenate(pieces)
    if min(len(resampled), len(buffered), len(old) - 8, len(causal) - 8) < n:
        raise ValueError("Oracle diagnostic crop exceeds a source recording")
    result = dict(offline_rebuilt=rebuilt, resampler_only=resampled[:n],
                  offset_only=orig[:n], end_only=stride(orig[8:]),
                  causal_matched=causal[8:8 + n], causal_v1_matched=old[8:8 + n],
                  causal_v1_raw=stride(old), buffered_oracle=buffered[:n],
                  buffered_raw=stride(buffered), buffered_bounded=stride(buffered))
    error = buffered - orig[8:]
    return result, dict(offline_rebuild_max_abs=float(np.max(np.abs(rebuilt - offline))),
                        resampler_max_abs=float(np.max(np.abs(resampled - orig[8:]))),
                        buffered_rmse=float(np.sqrt(np.mean(error ** 2))),
                        buffered_max_abs=float(np.max(np.abs(error))),
                        raw_samples=len(raw), training_samples=n,
                        emg_only_samples=len(result["end_only"]),
                        maximum_buffer_samples=frontend.maximum_buffer_samples)


def phone_cohorts(rows: list[dict]) -> dict:
    return {"all_development": summarize(rows),
            "comparable175": summarize([r for r in rows if r["comparable"]]),
            "additional30": summarize([r for r in rows if not r["comparable"]]),
            "calibration70": summarize([r for r in rows if r["split"] == "calibration"]),
            "confirmation105": summarize([r for r in rows if r["split"] == "confirmation"])}


def cache(protocol_path: Path, output: Path, device: str) -> None:
    protocol = read_json(protocol_path)
    if protocol["test_access"] or protocol["training_allowed"] or protocol["live_qualified"]:
        raise ValueError("Development diagnostics only")
    old_protocol, index, old_arrays = load_cache(Path(protocol["cache"]), Path(protocol["diagnostics_protocol"]))
    recipe = read_json(Path(old_protocol["recipe"]))
    dataset = PreparedEMGDataset(Path(recipe["prepared"]), "dev", recipe["partition_profile"])
    saved = torch.load(Path(protocol["cache"]) / "model.pt", weights_only=True, map_location="cpu")
    model = MONACPU(saved["config"]).eval().to(device)
    model.load_state_dict(saved["state_dict"], strict=True)
    config = BufferedFrontendConfig(**protocol["frontend"])
    results = {name: [] for name in protocol["variants"]}
    records, numeric = [], []
    code_paths = ["mona_runtime/frontend.py", "scripts/diagnose_frontend.py",
                  "mona_runtime/paper_diagnostics.py", "mona_cpu.py", "mona_runtime/stream.py"]
    code_hashes = {p: sha256(Path(p)) for p in code_paths}
    for i, entry in enumerate(index["records"]):
        relative = Path(entry["id"])
        path = dataset.root / relative.parent / (relative.stem.removesuffix("_info") + "_emg.npy")
        if sha256(path) != entry["source_emg_sha256"]:
            raise ValueError("Raw input changed")
        raw = np.load(path, allow_pickle=False)
        with np.load(Path(protocol["cache"]) / entry["cache"], allow_pickle=False) as previous:
            variants, details = signals(raw, previous["raw"], config)
        numeric.append(dict(id=entry["id"], **details))
        emissions = {}
        for name in protocol["variants"]:
            if name == "offline_rebuilt":
                logits = old_arrays[entry["id"]]
            else:
                tensor = torch.from_numpy(variants[name]).to(device)
                with torch.inference_mode(), precision(device):
                    value = (bounded_forward(model, tensor, protocol["core_frames"], protocol["left_frames"],
                                             protocol["right_frames"]) if name == "buffered_bounded"
                             else model(tensor[None])[0])
                logits = value.float().cpu().numpy()
            predicted = greedy_ids(logits, index["tokens"].index("_"))
            counts = align_errors(entry["reference"], predicted)
            counts.pop("operations")
            results[name].append(dict(id=entry["id"], comparable=entry["comparable"], split=entry["split"],
                                      predicted=predicted, **counts))
            emissions[name] = logits
        filename = f"sample-{i:04d}.npz"
        np.savez_compressed(output / filename, **emissions)
        records.append({**entry, "cache": filename, "cache_sha256": sha256(output / filename)})
        if i % 10 == 0 or i + 1 == len(index["records"]):
            write_json(output / "progress.json", dict(completed=i + 1, total=len(index["records"]),
                       phone_cohorts={name: phone_cohorts(rows) for name, rows in results.items()}))
            emit("frontend_cache", completed=i + 1, total=len(index["records"]))
    assert_unchanged({**index["protected_artifacts"], **code_hashes})
    report = dict(complete=True, protocol_sha256=sha256(protocol_path), records=records,
                  tokens=index["tokens"], frontend=config.to_dict(), source_sha256=code_hashes,
                  protected_artifacts=index["protected_artifacts"],
                  baseline_index_sha256=sha256(Path(protocol["cache"]) / "index.json"),
                  standalone_sha256=index["standalone_sha256"],
                  phone_cohorts={name: phone_cohorts(rows) for name, rows in results.items()},
                  numeric=numeric, test_access=False, training_launched=False, live_qualified=False)
    write_json(output / "phone-rows.json", results)
    write_json(output / "index.json", report)
    write_json(output / "seal.json", dict(index_sha256=sha256(output / "index.json")))
    emit("frontend_cache_complete", per={name: phone_cohorts(rows)["all_development"]["per"]
                                        for name, rows in results.items()})


def decode(protocol_path: Path, cache_path: Path, output: Path) -> None:
    protocol, index = read_json(protocol_path), read_json(cache_path / "index.json")
    if (not index["complete"] or index["protocol_sha256"] != sha256(protocol_path)
            or read_json(cache_path / "seal.json")["index_sha256"] != sha256(cache_path / "index.json")):
        raise ValueError("Unsealed frontend emissions")
    assert_unchanged({**index["protected_artifacts"], **index["source_sha256"]})
    baseline = read_json(Path(protocol["baseline_rows"]))["rows"]
    old = read_json(Path(protocol["old_portability_rows"]))["causal_whole"]
    ids = [r["id"] for r in index["records"]]
    if ids != [r["id"] for r in baseline] or ids != [r["id"] for r in old]:
        raise ValueError("Comparison cohorts differ")
    codec, decoder, lm, words = decoder_context(index["tokens"], protocol["beam_size"])
    results = {name: [] for name in protocol["decode_variants"]}
    for name in results:
        started = time.perf_counter()
        for i, entry in enumerate(index["records"]):
            target = cache_path / entry["cache"]
            if sha256(target) != entry["cache_sha256"]:
                raise ValueError("Frontend emissions changed")
            with np.load(target, allow_pickle=False) as data:
                logits = data[name]
            hypotheses = decoder(torch.from_numpy(logits)[None].contiguous())[0]
            transcript = " ".join(hypotheses[0].words) if hypotheses else ""
            results[name].append(score_row(entry, logits, transcript, codec, index["tokens"], words, lm.model))
            if (i + 1) % 25 == 0 or i + 1 == len(ids):
                write_json(output / "progress.json", dict(variant=name, completed=i + 1, total=len(ids),
                                                          elapsed_seconds=time.perf_counter() - started))
                emit("frontend_decode", variant=name, completed=i + 1, total=len(ids))
        write_json(output / (name + "-rows.json"), {"rows": results[name]})
        emit("frontend_variant_complete", variant=name, cohorts=cohort_summaries(results[name]))
    selected = results[protocol["candidate"]]
    comparisons, gates = {}, {}
    for split in ("calibration", "confirmation", "additional"):
        b = [r for r in baseline if r["split"] == split]
        c = [r for r in selected if r["split"] == split]
        o = [r for r in old if r["split"] == split]
        bs, cs, os_ = summary(b), summary(c), summary(o)
        comparisons[split] = dict(offline=bs, candidate=cs, causal_v1=os_,
                                 versus_offline=word_interval(b, c, protocol["seed"]),
                                 versus_causal=word_interval(o, c, protocol["seed"]))
        if split != "additional":
            gates[split + "_wer_close_to_offline"] = cs["wer"] - bs["wer"] <= protocol["maximum_candidate_wer_degradation_vs_offline"]
            gates[split + "_per_close_to_offline"] = cs["per"] - bs["per"] <= protocol["maximum_candidate_per_degradation_vs_offline"]
            gates[split + "_improves_causal"] = os_["wer"] - cs["wer"] >= protocol["minimum_candidate_wer_improvement_vs_causal"]
            gates[split + "_nonempty"] = cs["empty_transcripts"] == 0
    report = dict(complete=True, passed=all(gates.values()), gates=gates, comparisons=comparisons,
                  cohorts={name: cohort_summaries(rows) for name, rows in results.items()},
                  protocol_sha256=sha256(protocol_path), index_sha256=sha256(cache_path / "index.json"),
                  decoder=dict(lm_weight=2, word_score=0, beam_size=protocol["beam_size"]),
                  frontend=index["frontend"], test_access=False, training_launched=False, live_qualified=False,
                  limitations=["Reused development only, not final-test or hardware qualification",
                               "Oracle-length controls are diagnostic only; buffered_raw does not read audio",
                               "Full-utterance and bounded model inference are reported separately",
                               "BF16/TF32, beam150; FP32/defaultbeam50 service not qualified by these metrics",
                               "Frontend delay excludes model context, compute, decoder, transport and TTS"])
    assert_unchanged({**index["protected_artifacts"], **index["source_sha256"]})
    write_json(output / "report.json", report)
    emit("frontend_decode_complete", passed=report["passed"], gates=gates)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "decode"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/frontend-isolation-v1.json"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.output.exists() or (args.stage == "decode" and args.cache is None):
        parser.error("Use a new evidence directory and a sealed cache for decoding")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=False)
    emit("frontend_start", operation=args.stage, pid=os.getpid(),
         utc=datetime.now(timezone.utc).isoformat(), command=" ".join(sys.argv))
    try:
        if args.stage == "cache":
            cache(args.protocol, args.output, args.device)
        else:
            decode(args.protocol, args.cache, args.output)
    except Exception as error:
        write_json(args.output / "failure.json", dict(error=type(error).__name__, message=str(error)))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
