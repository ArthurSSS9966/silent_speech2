"""Break unit-model results on unseen sentences down by syllable.

All examples below additionally require --cache CACHE_DIR --table PROMPT_XLSX.
See README.md for source-only setup and explicit input-path examples.

Question: does a model recognise a syllable in a sentence it never trained on,
and does that depend on how many training sentences contain the syllable?

For every syllable of the 20 held-out sentences the script counts the training
sentences that contain it, then scores saved unit models three ways:

``right``    the syllable's units are all matched when the model hears the
             recording of that sentence.
``control``  the same reference scored against the model's outputs for the
             *other* held-out sentences of the same speaker and session. This is
             what the model's habits achieve without the right signal (for
             example answering "w o" at the start of most sentences).
``trained``  how often the same syllable is recognised inside sentences the
             model trained on (the matching seen-sentence cell).

A syllable counts as recognised only if every one of its units is matched in
the minimum-edit alignment of reference and output.

Usage:
    python -I scripts/analyze_syllables.py --name x1-syllables \
        --models s2-units-gru-splice s1-audio-units-local4-splice
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from mandarin_ave.corpus import Sentence, split_syllable  # noqa: E402
from mandarin_ave.metrics import matched_units  # noqa: E402
from run_experiment import (  # noqa: E402
    CELLS, Corpus, decode_units, load_model, normalise_mel, to_device,
)

# Unseen-sentence cell -> the cell with the same speakers and trained sentences.
PAIRS = {"seen_speaker_unseen_sentence": "seen_speaker_seen_sentence",
         "unseen_speaker_unseen_sentence": "unseen_speaker_seen_sentence"}
BINS = ((0, 0), (1, 1), (2, 3), (4, 7), (8, 10 ** 6))
FIELDS = ("syllable", "initial", "final")


def syllable_hits(sentence: Sentence, unit_id: dict[str, int],
                  hypothesis: list[int]) -> list[tuple[float, float, float]]:
    """(whole syllable, initial, final) recognised for each syllable; NaN if it has no initial."""
    matched = matched_units([unit_id[u] for u in sentence.units], hypothesis)
    hits, position = [], 0
    for syllable in sentence.syllables:
        size = len(split_syllable(syllable))
        part = matched[position:position + size]
        hits.append((float(all(part)), float(part[0]) if size == 2 else float("nan"), float(part[-1])))
        position += size
    return hits


def score_cell(corpus: Corpus, cell: str, hypotheses: list[list[int]],
               rng: np.random.Generator, max_others: int = 19) -> dict[str, dict[str, np.ndarray]]:
    """Per syllable type, sums of outcomes with the right and with a mismatched recording.

    Returns:
        ``{syllable: {"count": [syllable, initial, final], "right": [...], "control": [...]}}``
    """
    rows = corpus.rows[cell]
    sentence_of = [corpus.by_index[int(corpus.meta[row, 3])] for row in rows]
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for trial, row in enumerate(rows):
        groups[(int(corpus.meta[row, 1]), int(corpus.meta[row, 2]))].append(trial)
    stats: dict[str, dict[str, np.ndarray]] = defaultdict(
        lambda: {key: np.zeros(3) for key in ("count", "right", "control")})
    for trials in groups.values():
        for trial in trials:
            sentence = sentence_of[trial]
            others = [o for o in trials if sentence_of[o].index != sentence.index]
            if not others:
                continue
            if len(others) > max_others:
                others = [others[i] for i in rng.choice(len(others), max_others, replace=False)]
            right = np.array(syllable_hits(sentence, corpus.unit_id, hypotheses[trial]))
            control = np.mean([syllable_hits(sentence, corpus.unit_id, hypotheses[o]) for o in others],
                              axis=0)
            for syllable, r, c in zip(sentence.syllables, right, control):
                present = ~np.isnan(r)
                stats[syllable]["count"] += present
                stats[syllable]["right"] += np.where(present, r, 0.0)
                stats[syllable]["control"] += np.where(present, c, 0.0)
    return dict(stats)


def rate(total: np.ndarray, count: np.ndarray) -> list[float | None]:
    return [float(t / c) if c else None for t, c in zip(total, count)]


def summarise(unseen: dict, trained: dict, support: dict[str, int]) -> dict:
    """Per-syllable table and the same numbers pooled by training-sentence count."""
    table = []
    for syllable, s in sorted(unseen.items(), key=lambda item: (support[item[0]], item[0])):
        seen = trained.get(syllable)
        table.append({
            "syllable": syllable, "training_sentences": support[syllable],
            "tokens": int(s["count"][0]),
            "right": rate(s["right"], s["count"])[0], "control": rate(s["control"], s["count"])[0],
            "trained": rate(seen["right"], seen["count"])[0] if seen else None,
        })
    bins = []
    for low, high in BINS:
        members = [syl for syl in unseen if low <= support[syl] <= high]
        if not members:
            continue
        count = sum(unseen[m]["count"] for m in members)
        entry = {"training_sentences": f"{low}" if low == high else (f"{low}-{high}" if high < 10 ** 6 else f"{low}+"),
                 "syllable_types": len(members), "tokens": int(count[0])}
        for key in ("right", "control"):
            for field, value in zip(FIELDS, rate(sum(unseen[m][key] for m in members), count)):
                entry[f"{field}_{key}"] = value
        seen_members = [m for m in members if m in trained]
        if seen_members:
            seen_count = sum(trained[m]["count"] for m in seen_members)
            entry["syllable_trained"] = rate(sum(trained[m]["right"] for m in seen_members), seen_count)[0]
        else:
            entry["syllable_trained"] = None
        bins.append(entry)
    return {"bins": bins, "syllables": table}


def percent(value: float | None) -> str:
    return "   --" if value is None else f"{100 * value:5.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--models", nargs="+", required=True, help="saved ctc runs in models/")
    parser.add_argument("--cache", type=Path, required=True,
                        help="Explicit path to the prepared AVE-Speech cache")
    parser.add_argument("--table", type=Path, required=True,
                        help="Explicit path to phonetic_transcription.xlsx")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    output = PROJECT / "reports" / f"{args.name}.json"
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new --name")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = Corpus(args)
    held_syllables = {syl for i in corpus.heldout for syl in corpus.by_index[i].syllables}
    support = {syl: sum(syl in s.syllables for s in corpus.sentences if s.index not in corpus.heldout)
               for syl in held_syllables}
    report = {"name": args.name, "heldout_sentences": sorted(corpus.heldout),
              "training_sentences": len(corpus.sentences) - len(corpus.heldout),
              "definition": __doc__.split("Usage:")[0].strip(), "models": {}}
    for name in args.models:
        model, saved = load_model(name, device)
        if saved["heldout_sentences"] != sorted(corpus.heldout):
            raise SystemExit(f"{name} was trained with a different sentence hold-out")
        from_emg = saved["config"]["channels"] == 6
        source = np.load(args.cache / ("emg_clean_v1.npy" if from_emg else "logmel_125hz.npy"),
                         mmap_mode="r")
        stats = {}
        for cell in CELLS:
            x = to_device(source, corpus.rows[cell], device)
            hypotheses = decode_units(model, x if from_emg else normalise_mel(x))
            del x
            stats[cell] = score_cell(corpus, cell, hypotheses, np.random.default_rng(args.seed))
        report["models"][name] = {"input": "emg" if from_emg else "audio", "cells": {}}
        for cell, paired in PAIRS.items():
            trained = {syl: s for syl, s in stats[paired].items() if syl in held_syllables}
            summary = summarise(stats[cell], trained, support)
            report["models"][name]["cells"][cell] = summary
            print(f"\n{name} ({'EMG' if from_emg else 'audio'}), {cell}")
            print("train sent.  types  tokens | syllable: right control trained | initial: right control"
                  " | final: right control")
            for b in summary["bins"]:
                print(f"{b['training_sentences']:>11}  {b['syllable_types']:5d}  {b['tokens']:6d} |"
                      f"          {percent(b['syllable_right'])}   {percent(b['syllable_control'])}"
                      f"   {percent(b['syllable_trained'])} |"
                      f"          {percent(b['initial_right'])}   {percent(b['initial_control'])} |"
                      f"        {percent(b['final_right'])}   {percent(b['final_control'])}")
        del model
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
