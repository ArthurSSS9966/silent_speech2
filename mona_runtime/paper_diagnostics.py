"""Development-only scoring and bounded-context probes for frozen MONA weights."""

from collections import Counter
import json
from typing import Any

import numpy as np
import torch

from mona_runtime.error_analysis import align_errors, greedy_ids, summarize


def same_lineage(checkpoint: dict, serialized: dict) -> bool:
    """Compare the checkpoint with its JSON representation, including integer keys."""
    return json.loads(json.dumps(checkpoint)) == serialized


def validate_cohort(rows: list[dict], lineage: dict) -> set[str]:
    """Reject duplicate, non-development or incomplete historical comparisons."""
    ids = [row["id"] for row in rows]
    if not rows or len(set(ids)) != len(ids) or any(row["role"] != "dev" for row in rows):
        raise ValueError("Only unique development recordings are allowed")
    calibration = set(lineage["calibration_ids"])
    confirmation = set(lineage["confirmation_ids"])
    comparable = calibration | confirmation
    if calibration & confirmation or not comparable or not comparable <= set(ids):
        raise ValueError("Historical calibration/confirmation cohort changed")
    return comparable


def score_row(entry: dict, log_probs: np.ndarray, transcript: str, codec: Any,
              tokens: list[str], lexicon_words: set[str], lm: Any) -> dict:
    """Keep greedy-phone and lexical-word paths explicitly separate."""
    if (log_probs.ndim != 2 or log_probs.shape[1] != len(tokens)
            or not len(log_probs) or not np.isfinite(log_probs).all()):
        raise ValueError("Invalid acoustic emissions")
    predicted = greedy_ids(log_probs, tokens.index("_"))
    phone = align_errors(entry["reference"], predicted)
    reference_text = codec.clean_text(entry["text"])
    hypothesis_text = codec.clean_text(transcript.lower())
    reference_words, hypothesis_words = reference_text.split(), hypothesis_text.split()
    word = align_errors(reference_words, hypothesis_words)
    char = align_errors(list(reference_text), list(hypothesis_text))
    return {
        **entry, "predicted": predicted, **phone,
        "reference_text": reference_text, "hypothesis_text": hypothesis_text,
        "word_edits": word["edits"], "words": len(reference_words),
        "word_substitutions": word["substitutions"], "word_deletions": word["deletions"],
        "word_insertions": word["insertions"], "word_operations": word["operations"],
        "char_edits": char["edits"], "characters": len(reference_text),
        "exact_sentence": reference_words == hypothesis_words,
        "lexicon_oov": [w for w in reference_words if w not in lexicon_words],
        "lm_oov": [w for w in reference_words if w not in lm],
        "mean_blank_probability": float(np.exp(log_probs[:, tokens.index("_")]).mean()),
    }


def summary(rows: list[dict]) -> dict:
    counts = summarize(rows)
    for key in ("word_edits", "words", "word_substitutions", "word_deletions",
                "word_insertions", "char_edits", "characters"):
        counts[key] = sum(row[key] for row in rows)
    counts.update(
        wer=counts["word_edits"] / max(1, counts["words"]),
        cer=counts["char_edits"] / max(1, counts["characters"]),
        exact_sentences=sum(row["exact_sentence"] for row in rows),
        empty_transcripts=sum(not row["hypothesis_text"].strip() for row in rows),
        lexicon_oov_tokens=sum(len(row["lexicon_oov"]) for row in rows),
        lm_oov_tokens=sum(len(row["lm_oov"]) for row in rows),
    )
    return counts


def cohort_summaries(rows: list[dict]) -> dict:
    return {
        "comparable175": summary([r for r in rows if r["comparable"]]),
        "additional30": summary([r for r in rows if not r["comparable"]]),
        "all_development": summary(rows),
    }


def taxonomy(rows: list[dict], tokens: list[str]) -> dict:
    phones, words = Counter(), Counter()
    for row in rows:
        phones.update((op, None if ref is None else tokens[ref],
                       None if pred is None else tokens[pred])
                      for op, ref, pred in row["operations"] if op != "match")
        words.update(tuple(op) for op in row["word_operations"] if op[0] != "match")

    def top(counts: Counter) -> list[dict]:
        return [dict(operation=key[0], reference=key[1], predicted=key[2], count=count)
                for key, count in counts.most_common(60)]

    bins = {name: [r for r in rows if low <= r["raw_samples"] / 689.06 < high]
            for name, low, high in (("under5s", 0, 5), ("5to10s", 5, 10),
                                    ("10to15s", 10, 15), ("15s_plus", 15, float("inf")))}
    return {"top_phone_errors": top(phones), "top_word_errors": top(words),
            "by_duration": {key: summary(value) for key, value in bins.items() if value},
            "worst_examples": [dict(id=r["id"], reference=r["reference_text"],
                                    hypothesis=r["hypothesis_text"],
                                    wer=r["word_edits"] / max(1, r["words"]))
                               for r in sorted(rows, key=lambda r: r["word_edits"] /
                                               max(1, r["words"]), reverse=True)[:15]]}


def word_interval(baseline: list[dict], candidate: list[dict], seed: int,
                  replicates: int = 2000) -> dict:
    if not baseline or [r["id"] for r in baseline] != [r["id"] for r in candidate]:
        raise ValueError("Paired word comparison requires identical ordered IDs")
    denominator = np.array([r["words"] for r in baseline])
    if any(a["words"] != b["words"] for a, b in zip(baseline, candidate)):
        raise ValueError("Word references changed")
    differences = np.array([b["word_edits"] - a["word_edits"]
                            for a, b in zip(baseline, candidate)])
    indices = np.random.default_rng(seed).integers(len(baseline), size=(replicates, len(baseline)))
    values = differences[indices].sum(1) / denominator[indices].sum(1).clip(min=1)
    return {"candidate_minus_baseline_wer_95_interval": np.quantile(values, [.025, .975]).tolist(),
            "replicates": replicates,
            "scope": "Paired utterance bootstrap in reused development, not cross-session uncertainty"}


def standalone_config(recipe: dict) -> dict:
    return {**recipe["model"], "num_outs": 41, "latent_affine": True,
            "relative_positional_distance": 100, "frontend_norm": "batch", "norm_first": False}


def bounded_forward(model: torch.nn.Module, signal: torch.Tensor, core: int = 64,
                    left: int = 256, right: int = 43) -> torch.Tensor:
    """Stitch core emissions from independently recomputed bounded context.

    All frame indices are on the model's 8x-downsampled lattice. A core is
    committed only after its right context arrives; no full-utterance future is
    visible. This is an inference probe, not a causally trained model.
    """
    if signal.ndim != 2 or len(signal) % 8 or core < 1 or min(left, right) < 0:
        raise ValueError("Expected stride-aligned input and nonnegative context")
    frames = len(signal) // 8
    output = []
    for start in range(0, frames, core):
        end = min(start + core, frames)
        begin, stop = max(0, start - left), min(frames, end + right)
        emission = model(signal[begin * 8:stop * 8][None])[0]
        output.append(emission[start - begin:end - begin])
    if not output:
        raise ValueError("Empty bounded input")
    return torch.cat(output)
