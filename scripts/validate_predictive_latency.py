"""One fixed boundary-condition correction, evaluated on existing development slices."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.assets import sha256
from mona_runtime.low_latency import acoustic
from mona_runtime.native_lm import native_decoder
from mona_runtime.paper_diagnostics import score_row, summary, word_interval
from mona_runtime.predictive_frontend import PredictiveConfig, preprocess_predictive
from scripts.diagnose_paper_model import assert_unchanged, decoder_context, emit, read_json
from scripts.run_paper_reproduction import write_json
from scripts.validate_latency import initialize, raw_signal
from scripts.validate_native_latency import identities


def run(args: argparse.Namespace) -> None:
    p, index, _, root, model = initialize(args.protocol)
    protected = {**identities(p, index, args.protocol), **{name: sha256(Path(name)) for name in (
        "mona_runtime/predictive_frontend.py", "scripts/validate_predictive_latency.py")}}
    if args.stage == "confirm":
        selection = read_json(args.selection / "report.json")
        if not selection["passed"] or selection["protocol_sha256"] != sha256(args.protocol):
            raise ValueError("No passed fixed calibration")
        assert_unchanged(selection["protected_artifacts"])
    config = PredictiveConfig(**p["frontend"])
    codec, _, lm, words = decoder_context(index["tokens"], p["beam"])
    decoder, native, pinned = native_decoder(Path("cmudict.txt"), Path("lm.binary"), index["tokens"],
                                            Path("kenlm/build/lib.win-amd64-cpython-310"), p["beam"])
    split = "calibration" if args.stage == "select" else "confirmation"
    entries = [r for r in index["records"] if r["split"] == split]
    baseline = [r for r in read_json(Path(p["buffered_baseline"]))["rows"] if r["split"] == split]
    results, timing = [], []
    for i, entry in enumerate(entries):
        raw = raw_signal(entry, root)
        x = preprocess_predictive(raw, config)
        logits, model_seconds = acoustic(model, x)
        before = time.perf_counter()
        hypotheses = decoder(torch.from_numpy(logits)[None].contiguous())[0]
        decoder_seconds = time.perf_counter() - before
        text = " ".join(hypotheses[0].words) if hypotheses else ""
        results.append(score_row(entry, logits, text, codec, index["tokens"], words, lm.model))
        timing.append(dict(model_seconds=model_seconds, decoder_seconds=decoder_seconds))
        if (i + 1) % 10 == 0:
            emit("boundary_validation", split=split, completed=i + 1, total=len(entries))
    metrics, base = summary(results), summary(baseline)
    interval = word_interval(baseline, results, p["seed"])
    gates = dict(per=metrics["per"] - base["per"] <= p["maximum_per_degradation"],
                 wer=metrics["wer"] - base["wer"] <= p["maximum_wer_degradation"],
                 nonempty=metrics["empty_transcripts"] == 0)
    if args.stage == "confirm":
        gates["paired_wer_upper"] = interval["candidate_minus_baseline_wer_95_interval"][1] <= p["confirmation_wer_interval_upper"]
    assert_unchanged(protected)
    write_json(args.output / "rows.json", dict(rows=results, timing=timing))
    report = dict(complete=True, passed=all(gates.values()), gates=gates, metrics=metrics, baseline=base,
                  interval=interval, selected=dict(frontend=p["frontend"], frontend_kind="buffered-extrapolated-v1",
                  beam=p["beam"], precision="bf16+TF32", padding="stride-floor-unpadded", decoder="native-kenlm"),
                  protected_artifacts=protected, checkpoint_sha256=index["standalone_sha256"],
                  protocol_sha256=sha256(args.protocol), test_access=False, training_launched=False, live_qualified=False)
    if args.stage == "confirm":
        report["selection_sha256"] = sha256(args.selection / "report.json")
    write_json(args.output / "report.json", report)
    emit("boundary_complete", split=split, passed=report["passed"], gates=gates, metrics=metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "confirm"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/latency-validation-v3.json"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.stage == "confirm" and args.selection is None):
        parser.error("Use new output and a passed calibration for confirmation")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    emit("boundary_start", pid=os.getpid(), operation=args.stage, utc=datetime.now(timezone.utc).isoformat())
    try:
        run(args)
    except Exception as error:
        write_json(args.output / "failure.json", dict(error=type(error).__name__, message=str(error)))
        raise


if __name__ == "__main__":
    main()
