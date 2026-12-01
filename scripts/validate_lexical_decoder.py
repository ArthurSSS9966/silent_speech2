"""Measure acoustic versus lexical decoding and calibrate only on development prompts."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torchaudio.models.decoder import ctc_decoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_training_data import sha256
from kenlm_adapter import make_decoder
from mona_runtime.error_analysis import align_errors, summarize
from scripts.calibrate_phone_decoder import split_group, paired_interval
from source_components import text_transform
from train_mona_smoke import edit_distance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Never overwrite a lexical validation")
    torch.set_num_threads(4)
    protocol_path = Path("configs/lexical-improvement-protocol-v1.json")
    p = json.loads(protocol_path.read_text())
    index_path = Path("prepared/per-diagnostics-20261023-v1/index.json")
    index = json.loads(index_path.read_text())
    dev = [r for r in index["records"] if r["role"] == "dev"]
    cal = [r for r in dev if split_group(r["text"], p["seed"], p["calibration_fraction"]) == "calibration"]
    confirm = [r for r in dev if r not in cal]
    tokens = json.loads(Path("prepared/mona-data-v1/manifest.json").read_text())["tokens"]
    lexicon = Path("cmudict.txt")
    lm_path = Path("lm.binary")
    module_dir = Path("kenlm/build/lib.win-amd64-cpython-310")
    default, lm = make_decoder(lexicon, lm_path, tokens, module_dir, "lower", p["beam_size"])
    samples = {r["id"]: torch.from_numpy(np.load(r["cache"], allow_pickle=False)["log_probs"]).unsqueeze(0).contiguous() for r in dev}
    codec = text_transform()

    def evaluate(rows: list[dict], weight: float, word_score: float) -> list[dict]:
        decoder = ctc_decoder(lexicon=str(lexicon), tokens=tokens, lm=lm,
            blank_token="_", sil_token="|", nbest=1, lm_weight=weight,
            word_score=word_score, beam_size=p["beam_size"])
        result = []
        for row in rows:
            hypotheses = decoder(samples[row["id"]])[0]
            hypothesis = hypotheses[0]
            phones = hypothesis.tokens.tolist()
            reference_text = codec.clean_text(row["text"]).strip()
            text = codec.clean_text(" ".join(hypothesis.words)).strip()
            counts = align_errors(row["reference"], phones)
            counts.pop("operations")
            result.append({"id": row["id"], "predicted": phones, **counts,
                "reference_text": reference_text, "hypothesis_text": text,
                "word_edits": edit_distance(reference_text.split(), text.split()),
                "words": len(reference_text.split())})
        return result

    def summary(rows: list[dict]) -> dict:
        result = summarize(rows)
        result.update(word_edits=sum(r["word_edits"] for r in rows), words=sum(r["words"] for r in rows))
        result["wer"] = result["word_edits"] / max(1, result["words"])
        return result

    trials = []
    for weight in p["lm_weights"]:
        for word_score in p["word_scores"]:
            rows = evaluate(cal, weight, word_score)
            candidate = {"lm_weight": weight, "word_score": word_score, "calibration": summary(rows)}
            trials.append(candidate)
            print(json.dumps(candidate), flush=True)
    selected = min(trials, key=lambda x: (x["calibration"]["per"], x["calibration"]["wer"]))
    baseline = evaluate(confirm, p["default_lm_weight"], p["default_word_score"])
    candidate = evaluate(confirm, selected["lm_weight"], selected["word_score"])
    interval = paired_interval(baseline, candidate, p["seed"], p["bootstrap_replicates"])
    baseline_all = evaluate(dev, p["default_lm_weight"], p["default_word_score"])
    improvement = summary(baseline)["per"] - summary(candidate)["per"]
    gates = {"confirmation_per_improvement": improvement >= p["minimum_confirmation_per_improvement"],
             "confirmation_paired_interval": interval["candidate_minus_baseline_95_interval"][1] < 0,
             "confirmation_wer_not_worse": summary(candidate)["wer"] <= summary(baseline)["wer"]}
    report = {"passed": all(gates.values()), "gates": gates, "selected": selected,
        "calibration_trials": trials, "default_all": summary(baseline_all),
        "default_confirmation": summary(baseline), "selected_confirmation": summary(candidate),
        "confirmation_interval": interval, "default_rows": baseline_all,
        "confirmation_rows": candidate, "protocol_sha256": sha256(protocol_path),
        "index_sha256": sha256(index_path), "lexicon_sha256": sha256(lexicon),
        "language_model_sha256": sha256(lm_path), "word_case": "lower",
        "test_access": False, "scope": p["scope"], "model_weights_changed": False,
        "source_sha256": {str(path): sha256(path) for path in (Path(__file__), Path("kenlm_adapter.py"))}}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "selected": selected,
                      "default_all": report["default_all"], "default_confirmation": report["default_confirmation"],
                      "selected_confirmation": report["selected_confirmation"], "interval": interval}), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    main()
