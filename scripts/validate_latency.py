"""Fixed development-only short-buffer/decoder selection and confirmation."""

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
from mona_cpu import MONACPU
from mona_runtime.assets import sha256
from mona_runtime.error_analysis import align_errors, greedy_ids, summarize
from mona_runtime.low_latency import ShortBufferConfig, acoustic, fast_decoder, preprocess
from mona_runtime.paper_diagnostics import score_row, summary, word_interval
from scripts.diagnose_paper_model import assert_unchanged, decoder_context, emit, load_cache, read_json
from scripts.run_paper_reproduction import write_json


def source_hashes() -> dict:
    return {p: sha256(Path(p)) for p in ("mona_runtime/low_latency.py", "scripts/validate_latency.py",
                                        "mona_runtime/frontend.py", "mona_cpu.py", "kenlm_adapter.py")}


def raw_signal(entry: dict, root: Path) -> np.ndarray:
    rel = Path(entry["id"])
    if entry["role"] != "dev" or rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Development only")
    path = root / rel.parent / (rel.stem.removesuffix("_info") + "_emg.npy")
    if sha256(path) != entry["source_emg_sha256"]:
        raise ValueError("Raw input changed")
    return np.load(path, allow_pickle=False)


def initialize(protocol_path: Path) -> tuple[dict, dict, dict, Path, MONACPU]:
    p = read_json(protocol_path)
    if p["test_access"] or p["training_allowed"]:
        raise ValueError("No training or final-test access")
    _, index, arrays = load_cache(Path(p["baseline_cache"]), Path(p["diagnostics_protocol"]))
    if not read_json(Path(p["buffered_report"]))["passed"]:
        raise ValueError("Preserved buffered baseline was not validated")
    saved = torch.load(Path(p["baseline_cache"]) / "model.pt", weights_only=True, map_location="cpu")
    model = MONACPU(saved["config"]).cuda().eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    manifest = read_json(Path("prepared/mona-data-v1/manifest.json"))
    root = Path(os.environ.get("MONA_EMG_ROOT", manifest["emg_root"]))
    # Kernel startup is paid before requests are accepted, not hidden in timing.
    before = time.perf_counter()
    for length in (256, 1024, 4096, 16384):
        acoustic(model, np.zeros((length, 8), np.float32))
    emit("warmup", seconds=time.perf_counter() - before)
    return p, index, arrays, root, model


def select(protocol_path: Path, output: Path) -> None:
    p, index, baseline_arrays, root, model = initialize(protocol_path)
    identities = {**index["protected_artifacts"], **source_hashes()}
    rows = [r for r in index["records"] if r["split"] == "calibration"]
    baseline_rows = [r for r in read_json(Path(p["buffered_baseline"]))["rows"] if r["split"] == "calibration"]
    baseline = summary(baseline_rows)
    codec, old_decoder, old_lm, words = decoder_context(index["tokens"], 50)
    cached, memo = fast_decoder(index["tokens"], 50)
    parity = []
    for entry in rows[:10]:
        value = torch.from_numpy(baseline_arrays[entry["id"]])[None].contiguous()
        before = time.perf_counter()
        original = old_decoder(value)[0]
        original_seconds = time.perf_counter() - before
        before = time.perf_counter()
        changed = cached(value)[0]
        cached_seconds = time.perf_counter() - before
        if original[0].words != changed[0].words or original[0].tokens.tolist() != changed[0].tokens.tolist():
            raise ValueError("Memoized KenLM altered an acoustic decode")
        if float(original[0].score) != float(changed[0].score):
            raise ValueError("Memoized KenLM changed score")
        parity.append(dict(id=entry["id"], original_seconds=original_seconds,
                           cached_seconds=cached_seconds, hits=memo.hits, misses=memo.misses))
    write_json(output / "decoder-parity.json", dict(passed=True, records=parity))
    trials = []
    selected = None
    for f_index, geometry in enumerate(p["frontends"]):
        config = ShortBufferConfig(**geometry)
        emissions, phone_rows, timings = {}, [], []
        for i, entry in enumerate(rows):
            x = preprocess(raw_signal(entry, root), config)
            logits, elapsed = acoustic(model, x)
            predicted = greedy_ids(logits, index["tokens"].index("_"))
            counts = align_errors(entry["reference"], predicted)
            counts.pop("operations")
            phone_rows.append(dict(id=entry["id"], predicted=predicted, **counts))
            emissions[entry["id"]] = logits
            timings.append(elapsed)
            if (i + 1) % 10 == 0:
                emit("short_frontend", right=geometry["right_samples"], completed=i + 1, total=len(rows))
        phone = summarize(phone_rows)
        trial = dict(frontend=config.to_dict(), phone=phone,
                     acoustic_seconds_p50_p95=np.quantile(timings, [.5, .95]).tolist(), beams=[])
        trials.append(trial)
        write_json(output / f"frontend-{f_index}-phones.json", dict(rows=phone_rows, **trial))
        if phone["per"] - baseline["per"] > p["maximum_per_degradation"]:
            emit("frontend_rejected_per", right=geometry["right_samples"], per=phone["per"])
            continue
        eligible = []
        for beam in p["beams"]:
            decoder, lm = fast_decoder(index["tokens"], beam)
            scored, seconds = [], []
            for entry in rows:
                logits = emissions[entry["id"]]
                before = time.perf_counter()
                hypotheses = decoder(torch.from_numpy(logits)[None].contiguous())[0]
                seconds.append(time.perf_counter() - before)
                transcript = " ".join(hypotheses[0].words) if hypotheses else ""
                scored.append(score_row(entry, logits, transcript, codec, index["tokens"], words, lm.model))
            aggregate = summary(scored)
            passed = (aggregate["wer"] - baseline["wer"] <= p["maximum_wer_degradation"]
                      and aggregate["empty_transcripts"] == 0)
            trial["beams"].append(dict(beam=beam, metrics=aggregate, passed=passed,
                                      seconds_p50_p95=np.quantile(seconds, [.5, .95]).tolist()))
            write_json(output / f"frontend-{f_index}-beam-{beam}.json", dict(rows=scored, metrics=aggregate))
            emit("beam_complete", right=geometry["right_samples"], beam=beam, wer=aggregate["wer"], passed=passed)
            if passed:
                eligible.append(beam)
        if eligible:
            selected = dict(frontend=geometry, beam=min(eligible), precision="bf16+TF32", padding="stride-floor-unpadded")
            break
    assert_unchanged(identities)
    report = dict(complete=True, passed=selected is not None, selected=selected, trials=trials,
                  baseline=baseline, protocol_sha256=sha256(protocol_path), source_sha256=source_hashes(),
                  protected_artifacts=index["protected_artifacts"], checkpoint_sha256=index["standalone_sha256"],
                  test_access=False, training_launched=False, live_qualified=False)
    write_json(output / "report.json", report)
    emit("selection_complete", passed=report["passed"], selected=selected)


def confirm(protocol_path: Path, selection_path: Path, output: Path) -> None:
    selection = read_json(selection_path / "report.json")
    if not selection["complete"] or not selection["passed"] or selection["protocol_sha256"] != sha256(protocol_path):
        raise ValueError("A sealed passed selection is required")
    assert_unchanged({**selection["protected_artifacts"], **selection["source_sha256"]})
    p, index, _, root, model = initialize(protocol_path)
    selected = selection["selected"]
    config = ShortBufferConfig(**selected["frontend"])
    codec, _, _, words = decoder_context(index["tokens"], selected["beam"])
    decoder, lm = fast_decoder(index["tokens"], selected["beam"])
    entries = [r for r in index["records"] if r["split"] == "confirmation"]
    baseline = [r for r in read_json(Path(p["buffered_baseline"]))["rows"] if r["split"] == "confirmation"]
    scored, timing = [], []
    for i, entry in enumerate(entries):
        x = preprocess(raw_signal(entry, root), config)
        logits, model_seconds = acoustic(model, x)
        before = time.perf_counter()
        hypotheses = decoder(torch.from_numpy(logits)[None].contiguous())[0]
        beam_seconds = time.perf_counter() - before
        transcript = " ".join(hypotheses[0].words) if hypotheses else ""
        scored.append(score_row(entry, logits, transcript, codec, index["tokens"], words, lm.model))
        timing.append(dict(model_seconds=model_seconds, beam_seconds=beam_seconds))
        if (i + 1) % 10 == 0:
            emit("confirmation", completed=i + 1, total=len(entries))
    aggregate, base = summary(scored), summary(baseline)
    interval = word_interval(baseline, scored, p["seed"])
    gates = dict(per=aggregate["per"] - base["per"] <= p["maximum_per_degradation"],
                 wer=aggregate["wer"] - base["wer"] <= p["maximum_wer_degradation"],
                 paired_wer_upper=interval["candidate_minus_baseline_wer_95_interval"][1] <= p["confirmation_wer_interval_upper"],
                 nonempty=aggregate["empty_transcripts"] == 0)
    assert_unchanged({**selection["protected_artifacts"], **selection["source_sha256"]})
    write_json(output / "rows.json", dict(rows=scored, timing=timing))
    report = dict(complete=True, passed=all(gates.values()), gates=gates, metrics=aggregate, baseline=base,
                  interval=interval, selected=selected, selection_sha256=sha256(selection_path / "report.json"),
                  protocol_sha256=sha256(protocol_path), source_sha256=source_hashes(),
                  test_access=False, training_launched=False, live_qualified=False,
                  limitations="Reused development confirmation, not final test; no latency or hardware qualification inferred")
    write_json(output / "report.json", report)
    emit("confirmation_complete", passed=report["passed"], metrics=aggregate, gates=gates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "confirm"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/latency-validation-v1.json"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite diagnostic evidence")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12 * 1024 ** 3:
        parser.error("Require12GiBfreeVRAM; do not stop other jobs")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=False)
    emit("latency_start", stage_name=args.stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat())
    try:
        if args.stage == "select":
            select(args.protocol, args.output)
        else:
            confirm(args.protocol, args.selection, args.output)
    except Exception as error:
        write_json(args.output / "failure.json", dict(error=type(error).__name__, message=str(error)))
        raise


if __name__ == "__main__":
    main()
