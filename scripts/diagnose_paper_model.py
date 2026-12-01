"""Frozen development caching, decoder controls and portability probes; never train."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from kenlm_adapter import make_decoder
from mona_cpu import MONACPU
from mona_runtime.paper_diagnostics import (bounded_forward, cohort_summaries, score_row,
                                          same_lineage, standalone_config, summary, taxonomy,
                                          validate_cohort, word_interval)
from mona_runtime.paper_recipe import build_original_model, source_hashes
from mona_runtime.stream import CausalPreprocessor
from prepared_data import PreparedEMGDataset
from scripts.run_paper_reproduction import write_json
from source_components import REPO, text_transform


def emit(stage: str, **values: object) -> None:
    print(json.dumps(dict(stage=stage, **values)), flush=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_protocol(path: Path) -> dict:
    protocol = read_json(path)
    if protocol["test_access"] or protocol["training_allowed"]:
        raise ValueError("This script authorizes development diagnostics only")
    return protocol


def protected_identities(protocol: dict) -> dict[str, str]:
    run = Path(protocol["run"])
    lineage = read_json(run / "lineage.json")
    if source_hashes() != lineage["source_sha256"]:
        raise ValueError("Sealed training source changed")
    expected = {**lineage["protected_artifacts"], protocol["recipe"]: lineage["recipe_sha256"]}
    recipe = read_json(Path(protocol["recipe"]))
    expected[str(Path(recipe["index"]) / "index.json")] = lineage["index_sha256"]
    for name, digest in expected.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Protected input changed: {name}")
    expected.update({str(run / "paper_crosscon_dtw" / name):
                     sha256(run / "paper_crosscon_dtw" / name) for name in ("best.pt", "last.pt")})
    return expected


def assert_unchanged(identities: dict[str, str]) -> None:
    for name, digest in identities.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Artifact changed during diagnostics: {name}")


def precision(device: str) -> Any:
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def cache(protocol_path: Path, output: Path, device: str) -> None:
    protocol = check_protocol(protocol_path)
    emit("initializing", output=str(output), device=device)
    identities = protected_identities(protocol)
    run = Path(protocol["run"])
    recipe = read_json(Path(protocol["recipe"]))
    lineage = read_json(run / "lineage.json")
    dataset = PreparedEMGDataset(Path(recipe["prepared"]), "dev", recipe["partition_profile"])
    comparable = validate_cohort(dataset.rows, lineage)
    if (len(dataset) != protocol["expected_development"]
            or len(comparable) != protocol["expected_comparable"]
            or len(dataset) - len(comparable) != protocol["expected_additional"]):
        raise ValueError("Development cohort counts changed")
    selected = min((read_json_line for read_json_line in (
        json.loads(line) for line in (run / "continuation.jsonl").read_text().splitlines())),
        key=lambda row: row["metrics"]["wer"])
    saved = torch.load(run / "paper_crosscon_dtw/best.pt", map_location="cpu", weights_only=True)
    if not same_lineage(saved["lineage"], lineage) or saved["epoch"] != selected["epoch"]:
        raise ValueError("Checkpoint is not the frozen WER-selected state")
    model = build_original_model(recipe).eval()
    model.load_state_dict(saved["model"], strict=True)
    config = standalone_config(recipe)
    standalone = MONACPU(config).eval()
    standalone.load_state_dict(saved["model"], strict=True)
    export = dict(state_dict=saved["model"], config=config, tokens=dataset.tokens,
                  preprocessing="prepared-v1", source_checkpoint_sha256=identities[
                      str(run / "paper_crosscon_dtw/best.pt")],
                  epoch=saved["epoch"], step=saved["step"], live_qualified=False,
                  note="Offline-only weights; exact unpadded evaluator parity is tested separately")
    torch.save(export, output / "model.pt")
    del saved, export
    gc.collect()
    model.to(device)
    standalone.to(device)
    records, parity = [], []
    for position, row in enumerate(dataset.rows):
        item = dataset[position]
        raw = item["raw_emg"].numpy()
        signal = item["raw_emg"].to(device)[None]
        started = time.perf_counter()
        with torch.inference_mode(), precision(device):
            original = model.emg_forward(signal)[0][0].float()
            exported = standalone(signal)[0].float()
        difference = float((original - exported).abs().max())
        torch.testing.assert_close(exported, original, atol=protocol["parity_atol"],
                                   rtol=protocol["parity_rtol"])
        logits = original.cpu().numpy()
        filename = f"sample-{position:04d}.npz"
        np.savez_compressed(output / filename, raw=raw, log_probs=logits)
        entry = dict(id=row["id"], role="dev", session=row["session"], family=row["family"],
                     reference=row["text_int"], text=row["text"], raw_samples=len(raw),
                     cache=filename, cache_sha256=sha256(output / filename),
                     comparable=row["id"] in comparable,
                     split="calibration" if row["id"] in lineage["calibration_ids"] else
                           "confirmation" if row["id"] in lineage["confirmation_ids"] else "additional",
                     source_emg_sha256=row["files"]["emg"]["sha256"])
        records.append(entry)
        parity.append(dict(id=row["id"], max_abs_logprob_difference=difference))
        if position % 10 == 0 or position + 1 == len(dataset):
            emit("cache", completed=position + 1, total=len(dataset),
                 raw_samples=len(raw), parity_max=difference, elapsed_seconds=time.perf_counter() - started)
    assert_unchanged(identities)
    index = dict(complete=True, created_utc=datetime.now(timezone.utc).isoformat(),
                 protocol_sha256=sha256(protocol_path), protocol=protocol,
                 protected_artifacts=identities, tokens=dataset.tokens, records=records,
                 original_selected_metrics=selected["metrics"], checkpoint_epoch=saved_epoch(selected),
                 standalone_sha256=sha256(output / "model.pt"),
                 parity=dict(passed=True, utterances=len(parity),
                             max_abs_logprob_difference=max(p["max_abs_logprob_difference"] for p in parity)),
                 source_sha256={name: sha256(REPO / name) for name in (
                     "scripts/diagnose_paper_model.py", "mona_runtime/paper_diagnostics.py", "mona_cpu.py")},
                 precision="bf16+TF32" if device == "cuda" else "float32 CPU",
                 test_access=False, live_qualified=False)
    write_json(output / "index.json", index)
    write_json(output / "seal.json", {"index_sha256": sha256(output / "index.json")})
    emit("cache_complete", records=len(records), parity=index["parity"])


def saved_epoch(selected: dict) -> int:
    return selected["epoch"] + 1


def load_cache(path: Path, protocol_path: Path) -> tuple[dict, dict, dict]:
    protocol = check_protocol(protocol_path)
    if read_json(path / "seal.json")["index_sha256"] != sha256(path / "index.json"):
        raise ValueError("Diagnostic index changed after sealing")
    index = read_json(path / "index.json")
    if (not index["complete"] or index["test_access"]
            or index["protocol_sha256"] != sha256(protocol_path)):
        raise ValueError("Missing, incomplete or stale cache")
    if any(row["role"] != "dev" for row in index["records"]):
        raise ValueError("Cache contains non-development data")
    assert_unchanged(index["protected_artifacts"])
    recipe = read_json(Path(protocol["recipe"]))
    dataset = PreparedEMGDataset(Path(recipe["prepared"]), "dev", recipe["partition_profile"])
    originals = {row["id"]: row for row in dataset.rows}
    lineage = read_json(Path(protocol["run"]) / "lineage.json")
    comparable = validate_cohort(index["records"], lineage)
    if len(index["records"]) != len(originals):
        raise ValueError("Incomplete development cache")
    for row in index["records"]:
        original = originals.get(row["id"])
        split = "calibration" if row["id"] in lineage["calibration_ids"] else (
            "confirmation" if row["id"] in lineage["confirmation_ids"] else "additional")
        if (original is None or row["reference"] != original["text_int"]
                or row["text"] != original["text"] or row["split"] != split
                or row["comparable"] != (row["id"] in comparable)):
            raise ValueError("Cached references or cohort membership changed")
    if sha256(path / "model.pt") != index["standalone_sha256"]:
        raise ValueError("Standalone export changed")
    arrays = {}
    for row in index["records"]:
        target = path / row["cache"]
        if Path(row["cache"]).name != row["cache"] or sha256(target) != row["cache_sha256"]:
            raise ValueError("Unsafe or modified emission cache")
        with np.load(target, allow_pickle=False) as data:
            arrays[row["id"]] = data["log_probs"].copy()
    return protocol, index, arrays


def decoder_context(tokens: list[str], beam: int) -> tuple[Any, Any, Any, set[str]]:
    codec = text_transform()
    decoder, lm = make_decoder(REPO / "cmudict.txt", REPO / "lm.binary", tokens,
                              REPO / "kenlm/build/lib.win-amd64-cpython-310", "lower", beam)
    words = set()
    for word in lm.original_words:
        words.update(codec.clean_text(word).split())
    return codec, decoder, lm, words


def decode(protocol_path: Path, cache_path: Path, output: Path) -> None:
    from torchaudio.models.decoder import ctc_decoder

    protocol, index, arrays = load_cache(cache_path, protocol_path)
    tokens = index["tokens"]
    codec, default, lm, words = decoder_context(tokens, protocol["beam_size"])
    records = index["records"]
    tensors = {key: torch.from_numpy(value)[None].contiguous() for key, value in arrays.items()}

    def evaluate(entries: list[dict], decoder: Any, label: str) -> list[dict]:
        rows = []
        for i, entry in enumerate(entries):
            hypotheses = decoder(tensors[entry["id"]])[0]
            transcript = " ".join(hypotheses[0].words) if hypotheses else ""
            rows.append(score_row(entry, arrays[entry["id"]], transcript, codec, tokens, words, lm.model))
            if (i + 1) % 50 == 0:
                emit("decode_progress", label=label, completed=i + 1, total=len(entries))
        return rows

    baseline = evaluate(records, default, "baseline")
    base_summary = cohort_summaries(baseline)
    write_json(output / "baseline-rows.json", {"rows": baseline, "cohorts": base_summary,
                                               "taxonomy": taxonomy(baseline, tokens)})
    expected = index["original_selected_metrics"]
    reproduced = all(base_summary["comparable175"][key] == expected[key]
                     for key in ("edits", "reference_phones", "word_edits", "words"))
    if not reproduced:
        write_json(output / "reproduction-failure.json", dict(expected=expected, actual=base_summary))
        raise ValueError("Frozen 175-example metrics do not reproduce; stop before calibration")
    emit("baseline_reproduced", cohorts=base_summary)
    no_lm = ctc_decoder(lexicon=str(REPO / "cmudict.txt"), tokens=tokens, lm=None,
                        blank_token="_", sil_token="|", nbest=1, lm_weight=0,
                        word_score=0, beam_size=protocol["beam_size"])
    no_lm_rows = evaluate(records, no_lm, "no_lm")
    write_json(output / "no-lm-rows.json", {"rows": no_lm_rows})
    calibration = [r for r in records if r["split"] == "calibration"]
    confirmation = [r for r in records if r["split"] == "confirmation"]
    trials = []
    for weight in protocol["lm_weights"]:
        for word_score in protocol["word_scores"]:
            candidate = ctc_decoder(lexicon=str(REPO / "cmudict.txt"), tokens=tokens, lm=lm,
                                    blank_token="_", sil_token="|", nbest=1,
                                    lm_weight=weight, word_score=word_score, beam_size=protocol["beam_size"])
            scores = summary(evaluate(calibration, candidate, "calibration"))
            trial = dict(lm_weight=weight, word_score=word_score, calibration=scores)
            trials.append(trial)
            write_json(output / "calibration-progress.json", {"trials": trials})
            emit("decoder_trial", **trial)
    trials.append(dict(lm_weight=0.0, word_score=0.0,
                       calibration=summary([r for r in no_lm_rows if r["split"] == "calibration"])))
    selected = min(trials, key=lambda row: (row["calibration"]["wer"],
                   abs(row["lm_weight"] - protocol["default_lm_weight"]) + abs(row["word_score"])))
    chosen = ctc_decoder(lexicon=str(REPO / "cmudict.txt"), tokens=tokens,
                        lm=lm if selected["lm_weight"] else None,
                        blank_token="_", sil_token="|", nbest=1, lm_weight=selected["lm_weight"],
                        word_score=selected["word_score"], beam_size=protocol["beam_size"])
    confirmed = evaluate(confirmation, chosen, "confirmation_once")
    original_confirm = [r for r in baseline if r["split"] == "confirmation"]
    original_cal = [r for r in baseline if r["split"] == "calibration"]
    interval = word_interval(original_confirm, confirmed, protocol["seed"], protocol["bootstrap_replicates"])
    margin = protocol["minimum_wer_improvement"]
    gates = dict(calibration_gain=summary(original_cal)["wer"] - selected["calibration"]["wer"] >= margin,
                 confirmation_gain=summary(original_confirm)["wer"] - summary(confirmed)["wer"] >= margin,
                 paired_interval_negative=interval["candidate_minus_baseline_wer_95_interval"][1] < 0,
                 confirmation_nonempty=summary(confirmed)["empty_transcripts"] == 0)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  frozen175_reproduced=True, baseline=base_summary,
                  taxonomy=taxonomy(baseline, tokens), no_lm=cohort_summaries(no_lm_rows),
                  calibration_trials=trials, selected=selected,
                  baseline_confirmation=summary(original_confirm), selected_confirmation=summary(confirmed),
                  interval=interval, gates=gates, passed=all(gates.values()),
                  lm_coverage=lm.coverage(), cache_index_sha256=sha256(cache_path / "index.json"),
                  protocol_sha256=sha256(protocol_path),
                  warning=protocol["scope"], configuration_promoted=False,
                  test_access=False, full_training_launched=False)
    write_json(output / "selected-confirmation-rows.json", {"rows": confirmed})
    assert_unchanged(index["protected_artifacts"])
    write_json(output / "report.json", report)
    emit("decoder_complete", passed=report["passed"], baseline=base_summary,
         selected=selected, selected_confirmation=report["selected_confirmation"], gates=gates)


def portability(protocol_path: Path, cache_path: Path, output: Path, device: str) -> None:
    protocol, index, arrays = load_cache(cache_path, protocol_path)
    saved = torch.load(cache_path / "model.pt", map_location="cpu", weights_only=True)
    model = MONACPU(saved["config"]).to(device).eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    del saved
    codec, decoder, lm, words = decoder_context(index["tokens"], protocol["beam_size"])
    recipe = read_json(Path(protocol["recipe"]))
    dataset = PreparedEMGDataset(Path(recipe["prepared"]), "dev", recipe["partition_profile"])
    source_rows = {row["id"]: row for row in dataset.rows}
    results = {name: [] for name in ("offline_padded", "causal_whole", "causal_bounded")}
    timings = {name: [] for name in results}
    unsupported = []
    for i, entry in enumerate(index["records"]):
        source = source_rows[entry["id"]]
        relative = Path(entry["id"])
        raw_path = dataset.root / relative.parent / (relative.stem.removesuffix("_info") + "_emg.npy")
        if sha256(raw_path) != entry["source_emg_sha256"]:
            raise ValueError("Raw development input changed")
        raw = np.load(raw_path, allow_pickle=False)
        frontend = CausalPreprocessor(1000.0)
        causal = np.concatenate([frontend.process(raw[start:start + 100])
                                 for start in range(0, len(raw), 100)])
        causal = causal[:len(causal) // 8 * 8]
        with np.load(cache_path / entry["cache"], allow_pickle=False) as data:
            offline = data["raw"].copy()
        for mode in results:
            signal = torch.from_numpy(offline if mode == "offline_padded" else causal).to(device)
            if mode == "offline_padded" and len(signal) > 16384:
                unsupported.append(entry["id"])
                continue
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode(), precision(device):
                if mode == "offline_padded":
                    padded = torch.nn.functional.pad(signal, (0, 0, 0, 16384 - len(signal)))
                    logits = model(padded[None], torch.tensor([len(signal)], device=device))[0, :len(signal) // 8]
                elif mode == "causal_whole":
                    logits = model(signal[None])[0]
                else:
                    logits = bounded_forward(model, signal, protocol["core_frames"],
                                             protocol["left_frames"], protocol["right_frames"])
            logits = logits.float().cpu().numpy()
            timings[mode].append(time.perf_counter() - started)
            hypotheses = decoder(torch.from_numpy(logits)[None].contiguous())[0]
            transcript = " ".join(hypotheses[0].words) if hypotheses else ""
            results[mode].append(score_row(entry, logits, transcript, codec, index["tokens"], words, lm.model))
        if i % 10 == 0 or i + 1 == len(index["records"]):
            emit("portability", completed=i + 1, total=len(index["records"]))
    report = dict(cohorts={mode: cohort_summaries(rows) for mode, rows in results.items()},
                  unsupported_by_service_window=unsupported,
                  timing_seconds={mode: dict(p50=float(np.median(values)), p95=float(np.quantile(values, .95)))
                                  for mode, values in timings.items()},
                  context={key: protocol[key] for key in ("core_frames", "left_frames", "right_frames")},
                  maximum_block_future_seconds=(protocol["core_frames"] + protocol["right_frames"]) * 8 / 689.06,
                  limitations=["Recomputed block probe, not a trained streaming model or hardware demonstration",
                               "Causal input uses recording endpoints, not calibrated live endpoint detection",
                               "Model timing excludes lexical decoding, transport, device and TTS latency",
                               "All probes use BF16 on CUDA; deployed service currently uses FP32",
                               "Offline padded probe uses a 16384-sample window and beam150, not the old defaultbeam50"],
                  test_access=False, live_qualified=False, training_launched=False)
    write_json(output / "rows.json", results)
    assert_unchanged(index["protected_artifacts"])
    write_json(output / "report.json", report)
    emit("portability_complete", **report)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "decode", "portability"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/paper-diagnostics-v1.json"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite, resume or silently replace diagnostic evidence")
    if args.stage != "cache" and args.cache is None:
        parser.error("A completed immutable cache is required")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    # Atomic ownership: never write a failure marker into another run's folder.
    args.output.mkdir(parents=True, exist_ok=False)
    emit("diagnostic_start", operation=args.stage, pid=os.getpid(),
         utc=datetime.now(timezone.utc).isoformat(), command=" ".join(sys.argv))
    try:
        if args.stage == "cache":
            cache(args.protocol, args.output, args.device)
        elif args.stage == "decode":
            decode(args.protocol, args.cache, args.output)
        else:
            portability(args.protocol, args.cache, args.output, args.device)
    except Exception as error:
        if args.output.is_dir():
            write_json(args.output / "failure.json", dict(error=type(error).__name__, message=str(error)))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
