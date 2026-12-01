"""Reference-free N-best selection and separately labelled oracle diagnostics."""

from typing import Any

import numpy as np
from rapidfuzz.distance import Levenshtein


def unique_candidates(candidates: list[dict]) -> list[dict]:
    """Retain the best score per text, not duplicate pronunciation-path mass."""
    if not candidates:
        raise ValueError("Empty N-best list")
    best: dict[str, dict] = {}
    for row in candidates:
        text = row["text"]
        if not isinstance(text, str) or not np.isfinite(row["score"]):
            raise ValueError("Invalid hypothesis")
        if text not in best or row["score"] > best[text]["score"]:
            best[text] = dict(text=text, score=float(row["score"]))
    return sorted(best.values(), key=lambda row: -row["score"])


def word_distances(candidates: list[dict]) -> np.ndarray:
    words = [row["text"].split() for row in candidates]
    distances = np.zeros((len(words), len(words)), dtype=np.float64)
    for i in range(len(words)):
        for j in range(i):
            distances[i, j] = distances[j, i] = Levenshtein.distance(words[i], words[j])
    return distances


def select_candidate(candidates: list[dict], method: str, temperature: float = 1.0,
                     distances: np.ndarray | None = None) -> int:
    """Select without references; MBR minimizes approximate expected word edits.

    Mixed acoustic/LM decoder scores are energies, not calibrated probabilities.
    Softmax temperature is selected only on the frozen calibration subset.
    """
    if not candidates:
        raise ValueError("Empty N-best list")
    scores = np.asarray([row["score"] for row in candidates], dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    if method == "top1":
        return int(scores.argmax())
    if method != "mbr" or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid selection rule")
    distances = word_distances(candidates) if distances is None else distances
    if distances.shape != (len(candidates), len(candidates)) or not np.isfinite(distances).all():
        raise ValueError("Invalid word-distance matrix")
    weights = np.exp((scores - scores.max()) / temperature)
    risk = distances @ (weights / weights.sum())
    # Stable decoder-score tie break, independent of reference text.
    return min(range(len(candidates)), key=lambda i: (risk[i], -scores[i], i))


def score_words(record: dict, hypothesis: str) -> dict:
    reference = record["reference_text"].split()
    return dict(id=record["id"], split=record["split"], words=len(reference),
                word_edits=Levenshtein.distance(reference, hypothesis.split()),
                hypothesis_text=hypothesis)


def summarize_words(rows: list[dict]) -> dict:
    if not rows or sum(row["words"] for row in rows) <= 0:
        raise ValueError("Empty or unscorable cohort")
    words = sum(row["words"] for row in rows)
    edits = sum(row["word_edits"] for row in rows)
    return dict(utterances=len(rows), words=words, word_edits=edits, wer=edits / words,
                empty_transcripts=sum(not row["hypothesis_text"] for row in rows),
                exact_sentences=sum(row["word_edits"] == 0 for row in rows))


def oracle_row(record: dict, candidates: list[dict]) -> dict:
    """Reference-aware lower bound within this list, NEVER a deployable selector."""
    rows = [score_words(record, row["text"]) for row in candidates]
    return min(rows, key=lambda row: row["word_edits"])


def select_trial(trials: list[dict[str, Any]]) -> dict:
    if not trials or any(row["selection_split"] != "calibration" for row in trials):
        raise ValueError("Only calibration results may select parameters")
    return min(trials, key=lambda row: (row["metrics"]["wer"], row["beam"],
                                      row["method"] != "top1", row["temperature"]))
