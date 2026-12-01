"""Same-LM native beam150 control, short frontend selection, fixed confirmation."""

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
from mona_runtime.low_latency import ShortBufferConfig, acoustic, preprocess
from mona_runtime.native_lm import native_decoder
from mona_runtime.paper_diagnostics import score_row, summary, word_interval
from scripts.diagnose_paper_model import assert_unchanged, decoder_context, emit, read_json
from scripts.run_paper_reproduction import write_json
from scripts.validate_latency import initialize, raw_signal, source_hashes


def identities(p: dict, index: dict, protocol: Path) -> dict:
    result = {**index["protected_artifacts"], **source_hashes(),
              **{name: sha256(Path(name)) for name in ("mona_runtime/native_lm.py", "scripts/validate_native_latency.py")},
              str(protocol): sha256(protocol), p["buffered_baseline"]: sha256(Path(p["buffered_baseline"])),
              str(Path(p["buffered_cache"]) / "index.json"): sha256(Path(p["buffered_cache"]) / "index.json")}
    for name in ("kenlm/build/lib.win-amd64-cpython-310/kenlm.dll",
                 ".conda/mona_train/Lib/site-packages/flashlight/lib/text/flashlight_lib_text_decoder_kenlm.cp310-win_amd64.pyd",
                 ".conda/mona_train/Lib/site-packages/flashlight/lib/text/flashlight-text-kenlm.dll"):
        result[name] = sha256(Path(name))
    return result


def run(stage: str, protocol: Path, selected_path: Path | None, output: Path) -> None:
    p, index, _, root, model = initialize(protocol)
    protected = identities(p, index, protocol)
    codec, _, python_lm, words = decoder_context(index["tokens"], p["beam"])
    decoder, native_lm, dictionaries = native_decoder(Path("cmudict.txt"), Path("lm.binary"), index["tokens"],
                                                      Path("kenlm/build/lib.win-amd64-cpython-310"), p["beam"])
    # Verify unchanged BOS/word/EOS log10 scoring independently of beam merging.
    differences = []
    for empty in (False, True):
        state = native_lm.start(empty)
        context = python_lm.kenlm.State()
        (python_lm.model.NullContextWrite if empty else python_lm.model.BeginSentenceWrite)(context)
        for word in ("THE", "QUICK", "BROWN", "FOX", "<unk>"):
            state, actual = native_lm.score(state, dictionaries[0].get_index(word))
            following = python_lm.kenlm.State()
            expected = python_lm.model.BaseScore(context, word.lower(), following)
            differences.append(abs(float(actual) - expected))
            context = following
        _, actual = native_lm.finish(state)
        expected = python_lm.model.BaseScore(context, "</s>", python_lm.kenlm.State())
        differences.append(abs(float(actual) - expected))
    if max(differences) > 1e-5:
        raise ValueError("Native LM changes word/EOS score units or context")
    write_json(output / "native-score-parity.json", dict(passed=True, max_abs=max(differences), differences=differences))
    split = "calibration" if stage == "select" else "confirmation"
    entries = [r for r in index["records"] if r["split"] == split]
    baseline = [r for r in read_json(Path(p["buffered_baseline"]))["rows"] if r["split"] == split]

    def evaluate(config: ShortBufferConfig | None, label: str) -> tuple[list, list]:
        result, timings = [], []
        cached_index = read_json(Path(p["buffered_cache"]) / "index.json")
        cached = {r["id"]: r for r in cached_index["records"]}
        for i, entry in enumerate(entries):
            if config is None:
                row = cached[entry["id"]]
                path = Path(p["buffered_cache"]) / row["cache"]
                if sha256(path) != row["cache_sha256"]:
                    raise ValueError("Buffered control emission changed")
                with np.load(path, allow_pickle=False) as data:
                    logits = data["buffered_raw"]
                model_seconds = 0.0
            else:
                logits, model_seconds = acoustic(model, preprocess(raw_signal(entry, root), config))
            before = time.perf_counter()
            hypotheses = decoder(torch.from_numpy(logits)[None].contiguous())[0]
            beam_seconds = time.perf_counter() - before
            transcript = " ".join(hypotheses[0].words) if hypotheses else ""
            result.append(score_row(entry, logits, transcript, codec, index["tokens"], words, python_lm.model))
            timings.append(dict(model_seconds=model_seconds, beam_seconds=beam_seconds))
            if (i + 1) % 10 == 0:
                emit("native_validation", label=label, completed=i + 1, total=len(entries))
        write_json(output / (label + "-rows.json"), dict(rows=result, timing=timings))
        emit("native_variant_complete", label=label, metrics=summary(result),
             beam_seconds_p50_p95=np.quantile([t["beam_seconds"] for t in timings], [.5, .95]).tolist())
        return result, timings

    if stage == "select":
        control, control_times = evaluate(None, "native-two-second-control")
        trials, selected = [], None
        base = summary(baseline)
        for geometry in p["frontends"]:
            config = ShortBufferConfig(**geometry)
            rows, times = evaluate(config, f"native-short-{config.right_samples}")
            metrics = summary(rows)
            gates = dict(per=metrics["per"] - base["per"] <= p["maximum_per_degradation"],
                         wer=metrics["wer"] - base["wer"] <= p["maximum_wer_degradation"],
                         nonempty=metrics["empty_transcripts"] == 0)
            trials.append(dict(frontend=geometry, metrics=metrics, gates=gates))
            if all(gates.values()):
                selected = dict(frontend=geometry, beam=p["beam"], precision="bf16+TF32",
                                padding="stride-floor-unpadded", decoder="native-kenlm")
                break
        report = dict(complete=True, passed=selected is not None, selected=selected, trials=trials,
                      native_control=summary(control), baseline=base,
                      protected_artifacts=protected, checkpoint_sha256=index["standalone_sha256"],
                      protocol_sha256=sha256(protocol))
    else:
        selection = read_json(selected_path / "report.json")
        if not selection["passed"] or selection["protocol_sha256"] != sha256(protocol):
            raise ValueError("Missing native accuracy selection")
        assert_unchanged(selection["protected_artifacts"])
        selected = selection["selected"]
        rows, times = evaluate(ShortBufferConfig(**selected["frontend"]), "native-confirmation")
        metrics, base = summary(rows), summary(baseline)
        interval = word_interval(baseline, rows, p["seed"])
        gates = dict(per=metrics["per"] - base["per"] <= p["maximum_per_degradation"],
                     wer=metrics["wer"] - base["wer"] <= p["maximum_wer_degradation"],
                     paired_wer_upper=interval["candidate_minus_baseline_wer_95_interval"][1] <= p["confirmation_wer_interval_upper"],
                     nonempty=metrics["empty_transcripts"] == 0)
        report = dict(complete=True, passed=all(gates.values()), selected=selected, metrics=metrics,
                      baseline=base, interval=interval, gates=gates,
                      selection_sha256=sha256(selected_path / "report.json"), protocol_sha256=sha256(protocol))
    assert_unchanged(protected)
    report.update(test_access=False, training_launched=False, live_qualified=False)
    write_json(output / "report.json", report)
    emit("native_stage_complete", operation=stage, passed=report["passed"], selected=report["selected"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "confirm"))
    parser.add_argument("--protocol", type=Path, default=Path("configs/latency-validation-v2.json"))
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.stage == "confirm" and args.selection is None):
        parser.error("Use new output and a passed selection for confirmation")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12 * 1024 ** 3:
        parser.error("Need12GiBfreeVRAM; do not stop other processes")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    emit("native_start", operation=args.stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat())
    try:
        run(args.stage, args.protocol, args.selection, args.output)
    except Exception as error:
        write_json(args.output / "failure.json", dict(error=type(error).__name__, message=str(error)))
        raise


if __name__ == "__main__":
    main()
