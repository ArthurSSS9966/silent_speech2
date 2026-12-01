"""Score candidate sentences with saved unit models instead of decoding greedily.

All examples below additionally require --cache CACHE_DIR --table PROMPT_XLSX.
See README.md for source-only setup and explicit input-path examples.

Greedy CTC decoding keeps the single best label per frame and discards the
model's second choices. Published EMG recognisers use beam search with a
language model, and later an LLM that rescores the best candidates. No Mandarin
language model is used here, so this script measures what such a stage would
have to work with: when the right sentence is among the candidates, does the
model's CTC likelihood rank it first?

All recordings scored are of the 20 sentences kept out of training.

``among_unseen``    candidates are the 20 held-out sentences (chance 5%).
``among_corpus``    candidates are all 100 sentences (chance 1%); also reports
                    how often a trained sentence wins instead.
``syllable_slots``  every other syllable of the sentence is given correctly and
                    one slot is tried with each of the corpus' syllables. Reports
                    how often the right syllable is the best, or among the best
                    3, 5 or 10, grouped by how many training sentences contain
                    it. This is what a rescoring stage could recover at most.

Usage:
    python -I scripts/rank_candidates.py --name x2-candidates \
        --models s2-units-gru-splice s1-audio-units-local4-splice
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from mandarin_ave.corpus import split_syllable  # noqa: E402
from mandarin_ave.metrics import collapse_ctc  # noqa: E402
from run_experiment import Corpus, forward, load_model, normalise_mel, to_device  # noqa: E402

UNSEEN_CELLS = ("seen_speaker_unseen_sentence", "unseen_speaker_unseen_sentence")
BINS = ((0, 0), (1, 1), (2, 3), (4, 7), (8, 10 ** 6))
TOP = (1, 3, 5, 10)


def pad(sequences: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Label sequences as one zero-padded table and their lengths."""
    lengths = torch.tensor([len(s) for s in sequences], device=device)
    table = torch.zeros(len(sequences), int(lengths.max()), dtype=torch.long, device=device)
    for i, sequence in enumerate(sequences):
        table[i, :len(sequence)] = torch.tensor(sequence, device=device)
    return table, lengths


@torch.no_grad()
def pair_scores(log_probs: torch.Tensor, trials: torch.Tensor, candidates: torch.Tensor,
                table: torch.Tensor, lengths: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """log P(candidate | recording) for each (recording, candidate) pair.

    Args:
        log_probs: Frame log-probabilities, shape (recordings, frames, labels), on the device.
        trials: Recording index of each pair.
        candidates: Row of ``table`` for each pair.
    """
    frames = log_probs.shape[1]
    scores = []
    for start in range(0, len(trials), chunk):
        t, c = trials[start:start + chunk], candidates[start:start + chunk]
        loss = functional.ctc_loss(log_probs[t].transpose(0, 1), table[c],
                                   torch.full((len(t),), frames, device=t.device), lengths[c],
                                   blank=0, reduction="none")
        scores.append(-loss)
    return torch.cat(scores)


def rank_sentences(log_probs: torch.Tensor, truth: list[int], candidate_ids: list[int],
                   corpus: Corpus) -> dict:
    """Rank each recording's true sentence among a fixed list of candidate sentences."""
    device = log_probs.device
    table, lengths = pad([corpus.labels(i) for i in candidate_ids], device)
    n, k = len(truth), len(candidate_ids)
    scores = pair_scores(log_probs, torch.arange(n, device=device).repeat_interleave(k),
                         torch.arange(k, device=device).repeat(n), table, lengths).view(n, k)
    target = torch.tensor([candidate_ids.index(s) for s in truth], device=device)
    best = scores.argmax(dim=1)
    rank = (scores > scores.gather(1, target[:, None])).sum(dim=1)
    trained = torch.tensor([i not in corpus.heldout for i in candidate_ids], device=device)
    return {"candidates": k, "chance": 1 / k,
            "top1": float((best == target).float().mean()),
            "top3": float((rank < 3).float().mean()),
            "winner_is_a_trained_sentence": float(trained[best].float().mean())}


def rank_syllable_slots(log_probs: torch.Tensor, truth: list[int], corpus: Corpus,
                        inventory: list[str], support: dict[str, int]) -> dict:
    """Rank the true syllable in each slot against every syllable of the corpus."""
    device = log_probs.device
    unit_ids = {s: [corpus.unit_id[u] for u in split_syllable(s)] for s in inventory}
    truth_array = np.array(truth)
    hits: dict[str, list] = {}  # bin label -> [tokens, top-k counts...]
    for sentence_id in sorted(set(truth)):
        sentence = corpus.by_index[sentence_id]
        trials = torch.tensor(np.flatnonzero(truth_array == sentence_id), device=device)
        sequences = []
        for slot in range(len(sentence.syllables)):
            for syllable in inventory:
                filled = list(sentence.syllables)
                filled[slot] = syllable
                sequences.append([u for s in filled for u in unit_ids[s]])
        table, lengths = pad(sequences, device)
        k = len(sequences)
        scores = pair_scores(log_probs, trials.repeat_interleave(k),
                             torch.arange(k, device=device).repeat(len(trials)), table, lengths)
        scores = scores.view(len(trials), len(sentence.syllables), len(inventory))
        for slot, syllable in enumerate(sentence.syllables):
            own = scores[:, slot, inventory.index(syllable)]
            rank = (scores[:, slot] > own[:, None]).sum(dim=1)
            n = support[syllable]
            label = next((f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10 ** 6 else f"{lo}+"))
                         for lo, hi in BINS if lo <= n <= hi)
            for key in (label, "all"):
                entry = hits.setdefault(key, [0] + [0] * len(TOP))
                entry[0] += len(trials)
                for i, top in enumerate(TOP):
                    entry[i + 1] += int((rank < top).sum())
    order = [("all", None)] + [(f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10 ** 6 else f"{lo}+"), None)
                               for lo, hi in BINS]
    return {"alternatives_per_slot": len(inventory),
            "groups": [{"training_sentences": key, "tokens": hits[key][0],
                        **{f"top{top}": hits[key][i + 1] / hits[key][0] for i, top in enumerate(TOP)}}
                       for key, _ in order if key in hits]}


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
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    output = PROJECT / "reports" / f"{args.name}.json"
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new --name")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpus = Corpus(args)
    held = sorted(corpus.heldout)
    everything = sorted(s.index for s in corpus.sentences)
    inventory = sorted({syl for s in corpus.sentences for syl in s.syllables})
    support = {syl: sum(syl in s.syllables for s in corpus.sentences if s.index not in corpus.heldout)
               for syl in inventory}
    report = {"name": args.name, "heldout_sentences": held,
              "definition": __doc__.split("Usage:")[0].strip(), "models": {}}
    for name in args.models:
        model, saved = load_model(name, device)
        if saved["heldout_sentences"] != held:
            raise SystemExit(f"{name} was trained with a different sentence hold-out")
        from_emg = saved["config"]["channels"] == 6
        source = np.load(args.cache / ("emg_clean_v1.npy" if from_emg else "logmel_125hz.npy"),
                         mmap_mode="r")
        report["models"][name] = {"input": "emg" if from_emg else "audio", "cells": {}}
        for cell in UNSEEN_CELLS:
            rows = corpus.rows[cell]
            x = to_device(source, rows, device)
            log_probs = forward(model, x if from_emg else normalise_mel(x)).log_softmax(dim=-1).to(device)
            del x
            truth = [int(i) for i in corpus.meta[rows, 3]]
            greedy = [collapse_ctc(frames.tolist()) for frames in log_probs.argmax(dim=-1).cpu()]
            result = {
                "recordings": len(rows),
                "greedy_sentence_exact": sum(g == corpus.labels(t) for g, t in zip(greedy, truth)) / len(rows),
                "among_unseen": rank_sentences(log_probs, truth, held, corpus),
                "among_corpus": rank_sentences(log_probs, truth, everything, corpus),
                "syllable_slots": rank_syllable_slots(log_probs, truth, corpus, inventory, support),
            }
            report["models"][name]["cells"][cell] = result
            print(f"\n{name} ({'EMG' if from_emg else 'audio'}), {cell}, {len(rows)} recordings")
            print(f"  greedy, whole sentence exact:            {100 * result['greedy_sentence_exact']:5.1f}%")
            for key in ("among_unseen", "among_corpus"):
                r = result[key]
                print(f"  right sentence first of {r['candidates']:3d}:             {100 * r['top1']:5.1f}%"
                      f"  (chance {100 * r['chance']:.1f}%, a trained sentence wins "
                      f"{100 * r['winner_is_a_trained_sentence']:.1f}%)")
            print(f"  syllable slot, {len(inventory)} alternatives:   tokens   top1   top3   top5  top10")
            for g in result["syllable_slots"]["groups"]:
                print(f"    in {g['training_sentences']:>4} training sentences        {g['tokens']:6d}"
                      + "".join(f"  {100 * g[f'top{top}']:5.1f}" for top in TOP))
            del log_probs
        del model
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
