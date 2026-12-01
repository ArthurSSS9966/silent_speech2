"""Offline CPU-only candidate rescoring; no EMG training or generated rewrites."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key, value in {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                   "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "2",
                   "MKL_NUM_THREADS": "2"}.items():
    os.environ[key] = value
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from mona_runtime.error_analysis import align_errors
from mona_runtime.local_lm_scoring import score_sentences
from mona_runtime.paper_diagnostics import word_interval


def read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def emit(stage: str, **values: object) -> None:
    print(json.dumps(dict(stage=stage, **values), allow_nan=False), flush=True)


def metrics(rows: list[dict]) -> dict:
    words = sum(r["words"] for r in rows)
    if not rows or not words:
        raise ValueError("Empty cohort")
    edits = sum(r["word_edits"] for r in rows)
    return dict(utterances=len(rows), words=words, word_edits=edits, wer=edits / words,
                exact_sentences=sum(r["word_edits"] == 0 for r in rows),
                empty_transcripts=sum(not r["hypothesis_text"] for r in rows))


def run(protocol_path: Path, output: Path) -> None:
    p = read(protocol_path)
    if any(p[k] for k in ("test_access", "training_allowed", "automatic_promotion")):
        raise ValueError("Diagnostic protocol required")
    torch.set_num_threads(p["threads"])
    torch.set_num_interop_threads(1)
    emit("preflight", pid=os.getpid(), device="cpu")
    baseline_rows = read(p["baseline"])["rows"]
    baseline = {r["id"]: r for r in baseline_rows}
    rows = [json.loads(line) for line in Path(p["nbest_input"]).read_text().splitlines()]
    if (len(baseline) != len(baseline_rows) or len({r["id"] for r in rows}) != len(rows)
            or set(baseline) != {r["id"] for r in rows}
            or Counter(r["split"] for r in rows) != p["expected_splits"]):
        raise ValueError("Missing or duplicate frozen cohort")
    for row in rows:
        old = baseline[row["id"]]
        if (old["role"] != "dev" or row["split"] != old["split"]
                or row["candidates"][0]["text"] != old["hypothesis_text"]
                or any(not np.isfinite(h["score"]) for h in row["candidates"])):
            raise ValueError("Baseline parity, score or cohort changed")
    protected = dict(read(p["nbest_manifest"])["protected_artifacts"])
    names = [str(protocol_path), p["nbest_input"], p["nbest_manifest"], p["baseline"],
             "scripts/validate_local_lm_wer.py", "mona_runtime/local_lm_scoring.py"]
    names += [str(path) for path in Path(p["model"]).iterdir() if path.is_file()]
    protected.update({name: digest(name) for name in names})
    for name, expected in protected.items():
        if digest(name) != expected:
            raise ValueError(f"Protected input changed: {name}")
    write(output / "manifest.json", dict(protocol=p, protected_artifacts=protected,
                                         pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat()))
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(p["model"], local_files_only=True, trust_remote_code=False)
    model = GPT2LMHeadModel.from_pretrained(p["model"], local_files_only=True,
                                          use_safetensors=False, weights_only=True,
                                          attn_implementation="eager").cpu().eval()
    parity_text = [h["text"] for h in rows[0]["candidates"][:3]]
    one = score_sentences(model, tokenizer, parity_text, 1, p["max_tokens"])
    batch = score_sentences(model, tokenizer, parity_text, p["batch_size"], p["max_tokens"])
    difference = float(np.max(np.abs(np.array(one) - batch)))
    if difference > 0.0002:
        raise ValueError("Batch/singleton likelihood parity failed")
    emit("model_ready", startup_seconds=time.perf_counter() - started, batch_max_difference=difference)
    scored = {}
    timings = []

    def score(entries: list[dict]) -> None:
        with (output / "scored.jsonl").open("a", encoding="utf-8") as stream:
            for i, row in enumerate(entries):
                before = time.perf_counter()
                values = score_sentences(model, tokenizer, [h["text"] for h in row["candidates"]],
                                         p["batch_size"], p["max_tokens"])
                seconds = time.perf_counter() - before
                hypotheses = [dict(h, local_lm_score=v) for h, v in zip(row["candidates"], values)]
                scored[row["id"]] = hypotheses
                timings.append(seconds)
                stream.write(json.dumps(dict(id=row["id"], split=row["split"],
                                             hypotheses=hypotheses, seconds=seconds), allow_nan=False) + "\n")
                stream.flush()
                if (i + 1) % 10 == 0 or i + 1 == len(entries):
                    emit("score", split=row["split"], completed=i + 1, total=len(entries), last_seconds=seconds)

    def evaluate(entries: list[dict], weight: float, bonus: float) -> list[dict]:
        result = []
        for row in entries:
            hypotheses = scored[row["id"]]
            choice = max(range(len(hypotheses)), key=lambda i: (
                hypotheses[i]["score"] + weight * hypotheses[i]["local_lm_score"]
                + bonus * len(hypotheses[i]["text"].split()), -i))
            text = hypotheses[choice]["text"]
            old = baseline[row["id"]]
            edits = align_errors(old["reference_text"].split(), text.split())["edits"]
            result.append(dict(id=row["id"], split=row["split"], words=old["words"],
                               word_edits=edits, hypothesis_text=text, rank=choice + 1))
        return result

    calibration = [r for r in rows if r["split"] == "calibration"]
    score(calibration)
    trials = []
    for weight, bonus in [(0.0, 0.0)] + [(w, b) for w in p["lm_weights"] for b in p["word_bonuses"]]:
        trial = dict(weight=weight, word_bonus=bonus, selection_split="calibration",
                     metrics=metrics(evaluate(calibration, weight, bonus)))
        trials.append(trial)
        emit("calibration_trial", **trial)
    selected = min(trials, key=lambda r: (r["metrics"]["wer"], r["weight"], r["word_bonus"]))
    write(output / "selection.json", dict(selected=selected, trials=trials))
    selection_hash = digest(output / "selection.json")
    remaining = [r for r in rows if r["split"] != "calibration"]
    score(remaining)
    candidate = evaluate(rows, selected["weight"], selected["word_bonus"])
    confirmed = [r for r in candidate if r["split"] == "confirmation"]
    original = [baseline[r["id"]] for r in rows if r["split"] == "confirmation"]
    interval = word_interval(original, confirmed, p["seed"], p["bootstrap_replicates"])
    base_cal = metrics([baseline[r["id"]] for r in calibration])
    gates = dict(baseline205_exact=True, batch_likelihood_parity=difference <= 0.0002,
                 calibration_gain=base_cal["wer"] - selected["metrics"]["wer"] >= p["minimum_wer_improvement"],
                 confirmation_gain=metrics(original)["wer"] - metrics(confirmed)["wer"] >= p["minimum_wer_improvement"],
                 paired_interval_negative=interval["candidate_minus_baseline_wer_95_interval"][1] < 0,
                 confirmation_nonempty=metrics(confirmed)["empty_transcripts"] == 0,
                 selection_unchanged=digest(output / "selection.json") == selection_hash)
    for name, expected in protected.items():
        if digest(name) != expected:
            raise ValueError(f"Protected artifact changed during scoring: {name}")
    gates["protected_artifacts_unchanged"] = True
    cohorts = {split: dict(baseline=metrics([baseline[r["id"]] for r in rows if split == "all" or r["split"] == split]),
                           candidate=metrics([r for r in candidate if split == "all" or r["split"] == split]))
               for split in ("calibration", "confirmation", "additional", "all")}
    write(output / "selected-rows.json", dict(rows=candidate))
    result = dict(complete=True, passed=all(gates.values()), gates=gates, selected=selected,
                  cohorts=cohorts, confirmation_interval=interval,
                  scorer_p50_p95_seconds=np.quantile(timings, [.5, .95]).tolist(),
                  batch_max_difference=difference, scope=p["scope"], selection_sha256=selection_hash,
                  utc=datetime.now(timezone.utc).isoformat(), device="cpu", training_launched=False,
                  test_access=False, configuration_promoted=False, latency_qualified=False)
    write(output / "report.json", result)
    emit("complete", passed=result["passed"], selected=selected, cohorts=cohorts, gates=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/wer-local-lm-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.protocol, args.output)
    except Exception as error:
        write(args.output / "failure.json", dict(complete=False, error=repr(error)))
        raise
