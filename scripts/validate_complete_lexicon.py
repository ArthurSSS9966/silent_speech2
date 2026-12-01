"""Frozen-emission CPU control for the six-label homophone-trie limitation."""

import argparse
from collections import Counter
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

from mona_runtime.assets import sha256
from mona_runtime.complete_lexicon import complete_decoder
from mona_runtime.native_lm import native_decoder
from mona_runtime.nbest_diagnostics import score_words, summarize_words
from mona_runtime.paper_diagnostics import word_interval
from scripts.diagnose_nbest_wer import write
from scripts.diagnose_paper_model import assert_unchanged, emit, load_cache, read_json
from source_components import text_transform


def run(protocol_path: Path, output: Path) -> None:
    p = read_json(protocol_path)
    if any(p[key] for key in ("test_access", "training_allowed", "automatic_promotion")):
        raise ValueError("Development diagnostics only")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    emit("preflight", device="cpu", pid=os.getpid())
    _, index, arrays = load_cache(Path(p["cache"]), Path(p["cache_protocol"]))
    if Counter(r["split"] for r in index["records"]) != dict(calibration=70, confirmation=105, additional=30):
        raise ValueError("Frozen slices changed")
    old_rows = read_json(Path(p["baseline"]))["rows"]
    baseline = {r["id"]: r for r in old_rows}
    if len(baseline) != len(old_rows) or set(baseline) != set(arrays):
        raise ValueError("Baseline IDs changed")
    protected = dict(index["protected_artifacts"])
    for name in (str(protocol_path), p["baseline"], str(Path(p["cache"]) / "index.json"),
                 "mona_runtime/complete_lexicon.py", "scripts/validate_complete_lexicon.py",
                 "mona_runtime/native_lm.py", "mona_runtime/nbest_diagnostics.py",
                 "scripts/diagnose_nbest_wer.py", "scripts/diagnose_paper_model.py"):
        protected[name] = sha256(Path(name))
    write(output / "manifest.json", dict(protocol=p, protected_artifacts=protected, pid=os.getpid()))
    codec = text_transform()
    control, lm, dictionaries = native_decoder(Path("cmudict.txt"), Path("lm.binary"), index["tokens"],
                                               Path("kenlm/build/lib.win-amd64-cpython-310"), 150)
    candidate, audit = complete_decoder(control, Path("cmudict.txt"), 150)
    lost = {word for name in audit["unreachable_words_under_cap"] for word in codec.clean_text(name).split()}
    references = Counter(word for r in old_rows for word in r["reference_text"].split())
    audit["development_tokens_previously_unreachable"] = sum(references[w] for w in lost)
    audit["development_unreachable_counts"] = {w: references[w] for w in sorted(lost) if references[w]}
    write(output / "lexicon-audit.json", audit)
    emit("lexicon_audit", over_capacity_groups=audit["over_capacity_groups"],
         unreachable_words=len(audit["unreachable_words_under_cap"]),
         development_tokens_previously_unreachable=audit["development_tokens_previously_unreachable"])
    result, times = [], []
    for i, entry in enumerate(index["records"]):
        original = baseline[entry["id"]]
        if (original["reference_text"] != codec.clean_text(entry["text"])
                or original["split"] != entry["split"]):
            raise ValueError("References or splits changed")
        tensor = torch.from_numpy(arrays[entry["id"]])[None].contiguous()
        started = time.perf_counter()
        base_hyp = control(tensor)[0]
        base_text = codec.clean_text(" ".join(base_hyp[0].words).lower()) if base_hyp else ""
        control_seconds = time.perf_counter() - started
        if base_text != original["hypothesis_text"]:
            raise ValueError("Control transcript parity failed")
        started = time.perf_counter()
        hypotheses = candidate(tensor)[0]
        candidate_seconds = time.perf_counter() - started
        text = codec.clean_text(" ".join(hypotheses[0].words).lower()) if hypotheses else ""
        result.append(score_words(original, text))
        times.append(dict(control_seconds=control_seconds, candidate_seconds=candidate_seconds))
        if (i + 1) % 20 == 0 or i + 1 == len(index["records"]):
            emit("decode", completed=i + 1, total=len(index["records"]))
    cohorts = {split: dict(baseline=summarize_words([r for r in old_rows if split == "all" or r["split"] == split]),
                           candidate=summarize_words([r for r in result if split == "all" or r["split"] == split]))
               for split in ("calibration", "confirmation", "additional", "all")}
    confirmation = [r for r in result if r["split"] == "confirmation"]
    interval = word_interval([baseline[r["id"]] for r in confirmation], confirmation,
                             p["seed"], p["bootstrap_replicates"])
    gates = dict(baseline205_exact=True,
                 calibration_gain=cohorts["calibration"]["baseline"]["wer"] - cohorts["calibration"]["candidate"]["wer"] >= p["minimum_wer_improvement"],
                 confirmation_gain=cohorts["confirmation"]["baseline"]["wer"] - cohorts["confirmation"]["candidate"]["wer"] >= p["minimum_wer_improvement"],
                 paired_interval_negative=interval["candidate_minus_baseline_wer_95_interval"][1] < 0,
                 confirmation_nonempty=cohorts["confirmation"]["candidate"]["empty_transcripts"] == 0)
    assert_unchanged(protected)
    gates["protected_artifacts_unchanged"] = True
    write(output / "rows.json", dict(rows=result, timings=times))
    report = dict(complete=True, passed=all(gates.values()), gates=gates, cohorts=cohorts,
                  confirmation_interval=interval, lexicon_audit=audit,
                  latency={k: np.quantile([r[k] for r in times], [.5, .95]).tolist()
                           for k in ("control_seconds", "candidate_seconds")},
                  scope=p["scope"], test_access=False, training_launched=False,
                  configuration_promoted=False, latency_qualified=False)
    write(output / "report.json", report)
    emit("complete", passed=report["passed"], cohorts=cohorts, gates=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/wer-complete-lexicon-v1.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args.protocol, args.output)
    except Exception as error:
        write(args.output / "failure.json", dict(complete=False, error=repr(error)))
        raise
