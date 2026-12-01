"""Measure search/ranking headroom with frozen development emissions on CPU."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torchaudio.models.decoder import ctc_decoder

from audit_training_data import sha256
from mona_runtime.native_lm import native_decoder
from mona_runtime.nbest_diagnostics import (oracle_row, score_words, select_candidate,
                                          select_trial, summarize_words,
                                          unique_candidates, word_distances)
from mona_runtime.paper_diagnostics import word_interval
from scripts.diagnose_paper_model import assert_unchanged, emit, load_cache, read_json
from source_components import text_transform


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(protocol_path: Path, output: Path) -> None:
    protocol = read_json(protocol_path)
    if any(protocol[key] for key in ("test_access", "training_allowed", "automatic_promotion")):
        raise ValueError("Development diagnostics only")
    if protocol["beams"][0] != 150 or protocol["lm_weight"] != 2 or protocol["word_score"] != 0:
        raise ValueError("Frozen control decoder changed")
    torch.set_num_threads(protocol["torch_threads"])
    torch.set_num_interop_threads(1)
    emit("preflight", device="cpu", output=str(output))
    _, index, arrays = load_cache(Path(protocol["cache"]), Path(protocol["cache_protocol"]))
    if Counter(row["split"] for row in index["records"]) != protocol["expected_splits"]:
        raise ValueError("Development slices changed")
    stored = read_json(Path(protocol["baseline"]))["rows"]
    baseline = {row["id"]: row for row in stored}
    if len(baseline) != len(stored) or set(baseline) != set(arrays):
        raise ValueError("Baseline/cache IDs differ")
    records = index["records"]
    codec = text_transform()
    for row in records:
        old = baseline[row["id"]]
        if (old["split"] != row["split"] or old["reference"] != row["reference"]
                or old["reference_text"] != codec.clean_text(row["text"])):
            raise ValueError("Baseline references or splits differ")
    protected = dict(index["protected_artifacts"])
    for name in (str(protocol_path), protocol["baseline"],
                 str(Path(protocol["cache"]) / "index.json"),
                 "scripts/diagnose_nbest_wer.py", "mona_runtime/nbest_diagnostics.py",
                 "mona_runtime/native_lm.py", "kenlm_adapter.py",
                 "mona_runtime/paper_diagnostics.py", "scripts/diagnose_paper_model.py"):
        protected[name] = sha256(Path(name))
    write(output / "manifest.json", dict(protocol=protocol, protected_artifacts=protected,
                                         started_utc=datetime.now(timezone.utc).isoformat(),
                                         pid=os.getpid(), device="cpu"))
    _, lm, dictionaries = native_decoder(Path("cmudict.txt"), Path("lm.binary"), index["tokens"],
                                         Path("kenlm/build/lib.win-amd64-cpython-310"), 150)
    decoded: dict[int, dict[str, dict]] = {}

    def decode(beam: int, entries: list[dict]) -> None:
        table = decoded.setdefault(beam, {})
        todo = [row for row in entries if row["id"] not in table]
        if not todo:
            return
        decoder = ctc_decoder(lexicon="cmudict.txt", tokens=index["tokens"], lm=lm,
                              blank_token="_", sil_token="|", nbest=protocol["nbest"],
                              lm_weight=protocol["lm_weight"], word_score=protocol["word_score"],
                              beam_size=beam)
        if any(decoder.word_dict.get_entry(i) != dictionaries[0].get_entry(i)
               for i in range(dictionaries[0].index_size())):
            raise ValueError("Native LM dictionary mismatch")
        with (output / f"beam-{beam}.jsonl").open("a", encoding="utf-8") as stream:
            for i, entry in enumerate(todo):
                started = time.perf_counter()
                hypotheses = decoder(torch.from_numpy(arrays[entry["id"]])[None].contiguous())[0]
                seconds = time.perf_counter() - started
                candidates = unique_candidates([dict(text=codec.clean_text(" ".join(h.words).lower()),
                                                      score=float(h.score)) for h in hypotheses])
                if beam == 150 and candidates[0]["text"] != baseline[entry["id"]]["hypothesis_text"]:
                    raise ValueError(f"N-best top1 parity failed: {entry['id']}")
                value = dict(id=entry["id"], split=entry["split"], candidates=candidates,
                             raw_hypotheses=len(hypotheses), unique_hypotheses=len(candidates),
                             beam_seconds=seconds)
                table[entry["id"]] = value
                stream.write(json.dumps(value, allow_nan=False) + "\n")
                stream.flush()
                if (i + 1) % 10 == 0 or i + 1 == len(todo):
                    emit("decode", beam=beam, completed=i + 1, total=len(todo),
                         last_seconds=seconds, unique=len(candidates))

    # Exact full-cohort baseline reproduction is mandatory before parameter selection.
    decode(150, records)
    control_rows = [score_words(baseline[r["id"]], decoded[150][r["id"]]["candidates"][0]["text"])
                    for r in records]
    if any(r["word_edits"] != baseline[r["id"]]["word_edits"] for r in control_rows):
        raise ValueError("Frozen word-count reproduction failed")
    emit("baseline_reproduced", metrics=summarize_words(control_rows))
    calibration = [row for row in records if row["split"] == "calibration"]
    confirmation = [row for row in records if row["split"] == "confirmation"]

    def evaluate(entries: list[dict], setting: dict) -> list[dict]:
        result = []
        for row in entries:
            hypotheses = decoded[setting["beam"]][row["id"]]["candidates"]
            choice = select_candidate(hypotheses, setting["method"], setting["temperature"])
            result.append(dict(score_words(baseline[row["id"]], hypotheses[choice]["text"]),
                               chosen_rank=choice + 1))
        return result

    trials, oracle_calibration = [], {}
    for beam in protocol["beams"]:
        decode(beam, calibration)
        oracle_calibration[str(beam)] = summarize_words([
            oracle_row(baseline[r["id"]], decoded[beam][r["id"]]["candidates"]) for r in calibration])
        for method, temperature in [("top1", 1.0)] + [("mbr", t) for t in protocol["mbr_temperatures"]]:
            setting = dict(beam=beam, method=method, temperature=temperature)
            metrics = summarize_words(evaluate(calibration, setting))
            trial = dict(setting, selection_split="calibration", metrics=metrics)
            trials.append(trial)
            emit("calibration_trial", **trial)
    selected = select_trial(trials)
    write(output / "selection.json", dict(selected=selected, trials=trials,
                                         oracle_calibration_diagnostic_only=oracle_calibration))
    selection_hash = sha256(output / "selection.json")
    # No confirmation labels have been used by select_trial or select_candidate.
    decode(selected["beam"], [r for r in records if r["split"] != "calibration"])
    candidate_rows = evaluate(records, selected)
    confirmed = [r for r in candidate_rows if r["split"] == "confirmation"]
    original_confirm = [baseline[r["id"]] for r in confirmation]
    original_cal = [baseline[r["id"]] for r in calibration]
    interval = word_interval(original_confirm, confirmed, protocol["seed"], protocol["bootstrap_replicates"])
    margin = protocol["minimum_wer_improvement"]
    gates = dict(baseline205_exact=True,
                 calibration_gain=summarize_words(original_cal)["wer"] - selected["metrics"]["wer"] >= margin,
                 confirmation_gain=summarize_words(original_confirm)["wer"] - summarize_words(confirmed)["wer"] >= margin,
                 paired_interval_negative=interval["candidate_minus_baseline_wer_95_interval"][1] < 0,
                 confirmation_nonempty=summarize_words(confirmed)["empty_transcripts"] == 0,
                 selection_unchanged=sha256(output / "selection.json") == selection_hash)
    assert_unchanged(protected)
    gates["protected_artifacts_unchanged"] = True
    cohorts = {}
    for split in ("calibration", "confirmation", "additional", "all"):
        ids = [r["id"] for r in records if split == "all" or r["split"] == split]
        cohorts[split] = dict(baseline=summarize_words([baseline[i] for i in ids]),
                             candidate=summarize_words([r for r in candidate_rows if r["id"] in ids]),
                             oracle_diagnostic_only=summarize_words([
                                 oracle_row(baseline[i], decoded[selected["beam"]][i]["candidates"]) for i in ids]))
    timing = {str(beam): dict(utterances=len(rows),
                              p50_p95_seconds=np.quantile([r["beam_seconds"] for r in rows.values()], [.5, .95]).tolist(),
                              mean_unique_hypotheses=float(np.mean([r["unique_hypotheses"] for r in rows.values()])))
              for beam, rows in decoded.items()}
    write(output / "selected-rows.json", dict(rows=candidate_rows))
    report = dict(complete=True, passed=all(gates.values()), gates=gates, selected=selected,
                  cohorts=cohorts, confirmation_interval=interval, timing=timing,
                  selection_sha256=selection_hash, scope=protocol["scope"],
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  test_access=False, training_launched=False, configuration_promoted=False,
                  neural_model_changed=False, latency_qualified=False)
    write(output / "report.json", report)
    emit("complete", passed=report["passed"], selected=selected, cohorts=cohorts, gates=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/wer-nbest-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.protocol, args.output)
    except Exception as error:
        write(args.output / "failure.json", dict(complete=False, error=repr(error),
                                                utc=datetime.now(timezone.utc).isoformat()))
        raise
