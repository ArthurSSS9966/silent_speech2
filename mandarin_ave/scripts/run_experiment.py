"""Train and evaluate models on the cached AVE-Speech recordings.

All examples below additionally require --cache CACHE_DIR --table PROMPT_XLSX.
See README.md for source-only setup and explicit input-path examples.

Tasks (all share one encoder):

``classify``  EMG to one of 101 sentences on the dataset's subject split, to
              compare with the published EMG-only result (75.53% test).
``ctc``       Toneless initial/final recognition with 20 sentences kept out of
              training. ``--input emg`` is the experiment; ``--input mel`` runs
              the same code on the paired audio as a control for what the
              100-sentence corpus can support at all. ``--mel-weight`` adds the
              paired mel spectrogram as a second, frame-aligned target for EMG.
``mel``       EMG to the paired log-mel spectrogram, frame by frame. Scored by
              whether the predicted spectrogram picks out the right sentence
              among that speaker's recordings from a different session.
``cascade``   EMG -> predicted spectrogram (a ``mel`` model) -> units (an audio
              ``ctc`` model). No training.

Every unit and mel result is reported on four cells: seen or unseen speaker,
crossed with seen or unseen sentence.

Usage:
    python -I scripts/run_experiment.py classify --name e0-classify-gru
    python -I scripts/run_experiment.py ctc --name e1-units-gru --context gru
    python -I scripts/run_experiment.py ctc --name a2-audio-units-local4 --input mel --context local
    python -I scripts/run_experiment.py mel --name e3-mel-local4 --context local
    python -I scripts/run_experiment.py ctc --name e4-units-local4-melaux --context local --mel-weight 1
    python -I scripts/run_experiment.py cascade --name c1-cascade --mel-model e3-mel-local4 \
        --unit-model a2-audio-units-local4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as audio_functional
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from mandarin_ave.corpus import (  # noqa: E402
    SILENCE_INDEX, Sentence, choose_heldout_sentences, load_sentences, split_syllable,
    unit_inventory,
)
from mandarin_ave.metrics import collapse_ctc, edit_distance, error_rate  # noqa: E402
from mandarin_ave.model import EMGModel, augment  # noqa: E402
from mandarin_ave.splice import (  # noqa: E402
    Splice, plan_splices, render, speech_extent, syllable_boundaries,
)

TRAIN, VAL, TEST = 0, 1, 2
EMG_STEPS_PER_FRAME = 8
MEL_SCALE = 3.0  # roughly the spread of log-mel values; a fixed constant, not fitted
CELLS = ("seen_speaker_seen_sentence", "seen_speaker_unseen_sentence",
         "unseen_speaker_seen_sentence", "unseen_speaker_unseen_sentence")
PROGRESS: Path | None = None  # per-epoch log file, set in main()


# ----------------------------------------------------------------------------- data

def to_device(array: np.ndarray, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    """Copy the selected recordings to the device as float32 (rows must be sorted)."""
    parts = [torch.from_numpy(np.ascontiguousarray(array[rows[i:i + 4096]])).float()
             for i in range(0, len(rows), 4096)]
    return torch.cat(parts).to(device)


def normalise_mel(mel: torch.Tensor) -> torch.Tensor:
    """Remove each recording's per-band mean (microphone gain, speaker timbre) and rescale."""
    return (mel - mel.mean(dim=1, keepdim=True)) / MEL_SCALE


def last_session(meta: np.ndarray) -> np.ndarray:
    """True for recordings from each subject's final available session."""
    final = {subject: meta[meta[:, 1] == subject, 2].max() for subject in np.unique(meta[:, 1])}
    return np.array([row[2] == final[row[1]] for row in meta])


def sentence_groups(meta: np.ndarray, heldout: set[int]) -> dict[str, np.ndarray]:
    """Row indices for training, model selection and the four test cells."""
    spoken = meta[:, 3] != SILENCE_INDEX
    unseen = np.isin(meta[:, 3], sorted(heldout))
    final = last_session(meta)
    split = meta[:, 0]
    masks = {
        "train": spoken & (split == TRAIN) & ~final & ~unseen,
        "val": spoken & (split == VAL) & ~unseen,
        "seen_speaker_seen_sentence": spoken & (split == TRAIN) & final & ~unseen,
        "seen_speaker_unseen_sentence": spoken & (split == TRAIN) & final & unseen,
        "unseen_speaker_seen_sentence": spoken & (split == TEST) & ~unseen,
        "unseen_speaker_unseen_sentence": spoken & (split == TEST) & unseen,
    }
    return {name: np.where(mask)[0] for name, mask in masks.items()}


class Corpus:
    """Sentence table, unit labels and the split shared by the unit and mel tasks."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.sentences = load_sentences(args.table)
        self.by_index = {s.index: s for s in self.sentences}
        self.units = unit_inventory(self.sentences)
        self.unit_id = {unit: i + 1 for i, unit in enumerate(self.units)}  # 0 is the CTC blank
        self.heldout = set(choose_heldout_sentences(self.sentences, seed=args.split_seed))
        self.meta = np.load(args.cache / "meta.npy")
        self.rows = sentence_groups(self.meta, self.heldout)
        self.reference = {name: [self.labels(int(i)) for i in self.meta[r, 3]]
                          for name, r in self.rows.items()}
        self.train_sequences = {tuple(self.labels(s.index)) for s in self.sentences
                                if s.index not in self.heldout}

    def labels(self, sentence: int) -> list[int]:
        return [self.unit_id[u] for u in self.by_index[sentence].units]

    def reference_points(self) -> dict[str, float]:
        """Unit error rates on unseen sentences that need no signal at all."""
        held = [self.labels(i) for i in sorted(self.heldout)]
        train = [list(t) for t in self.train_sequences]
        # Best case for a model that only memorises: answer with the closest training sentence.
        nearest = [min(self.train_sequences, key=lambda t, r=r: edit_distance(r, t)) for r in held]
        # Best single answer regardless of the input (prefixes of training sentences).
        candidates = {t[:k] for t in self.train_sequences for k in range(len(t) + 1)}
        fixed = min(candidates, key=lambda c: error_rate(train, [c] * len(train)))
        return {"empty_output": 1.0,
                "best_fixed_answer": error_rate(held, [fixed] * len(held)),
                "closest_training_sentence": error_rate(held, nearest)}

    def score_units(self, hypotheses: dict[str, list[list[int]]]) -> dict:
        cells = {}
        for name, hyps in hypotheses.items():
            refs = self.reference[name]
            cells[name] = {
                "recordings": len(hyps),
                "unit_error_rate": error_rate(refs, hyps),
                "sentence_exact": sum(h == r for h, r in zip(hyps, refs)) / len(hyps),
                "outputs_equal_to_a_training_sentence":
                    sum(tuple(h) in self.train_sequences for h in hyps) / len(hyps),
            }
        return cells

    def examples(self, hypotheses: list[list[int]],
                 cell: str = "unseen_speaker_unseen_sentence") -> list[dict]:
        """First decoded recording of each sentence in a cell."""
        out, shown = [], Counter()
        for row, hyp in zip(self.rows[cell], hypotheses):
            sentence: Sentence = self.by_index[int(self.meta[row, 3])]
            if not shown[sentence.index]:
                shown[sentence.index] += 1
                out.append({"sentence": sentence.text, "reference": " ".join(sentence.units),
                            "hypothesis": " ".join(self.units[u - 1] for u in hyp)})
        return out


# ----------------------------------------------------------------------------- training

@torch.no_grad()
def forward(model: nn.Module, x: torch.Tensor, batch: int = 1024, head: int = 0) -> torch.Tensor:
    """Outputs of one head for all of ``x``, on the CPU."""
    model.eval()
    outputs = []
    for start in range(0, len(x), batch):
        out = model(x[start:start + batch])
        outputs.append((out[head] if isinstance(out, tuple) else out).cpu())
    return torch.cat(outputs)


def decode_units(model: nn.Module, x: torch.Tensor) -> list[list[int]]:
    return [collapse_ctc(frames.tolist()) for frames in forward(model, x).argmax(dim=-1)]


def train(model: nn.Module, x: torch.Tensor, loss_fn, augmenter, epochs: int, batch: int,
          lr: float, seed: int, evaluate, log: list) -> dict:
    """AdamW with a one-cycle schedule; keeps the weights with the best validation score.

    Single precision throughout: the cuDNN GRU has no bfloat16 path and falls
    back to a much slower implementation under autocast.
    """
    device = x.device
    generator = torch.Generator(device=device).manual_seed(seed)
    order_generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * (len(x) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    best = {"score": float("inf"), "epoch": -1, "state": None}
    for epoch in range(epochs):
        model.train()
        started = time.time()
        permutation = torch.randperm(len(x), generator=order_generator)
        total = 0.0
        for step in range(len(x) // batch):
            rows = permutation[step * batch:(step + 1) * batch].to(device)
            outputs = model(augmenter(x[rows], generator))
            loss = loss_fn(outputs, rows)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            total += float(loss)
        score = evaluate(model)
        entry = {"epoch": epoch + 1, "train_loss": total / (len(x) // batch),
                 "val_error": score, "seconds": round(time.time() - started, 1)}
        log.append(entry)
        print(json.dumps(entry), flush=True)
        if PROGRESS is not None:
            with PROGRESS.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
        if score < best["score"]:
            best = {"score": score, "epoch": epoch + 1,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return best


def build_model(config: dict, device: torch.device) -> EMGModel:
    return EMGModel(**config).to(device)


def load_model(name: str, device: torch.device) -> tuple[EMGModel, dict]:
    saved = torch.load(PROJECT / "models" / f"{name}.pt", map_location=device, weights_only=True)
    config = dict(saved["config"])
    if "strides" in config:
        config["strides"] = tuple(config["strides"])
    model = build_model(config, device)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved


class FrameShift:
    """Augmentation that shifts EMG by whole frames and remembers the shift for the target."""

    def __init__(self) -> None:
        self.frames = 0

    def __call__(self, batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        self.frames = int(torch.randint(-19, 20, (1,), generator=generator, device=batch.device))
        return augment(batch, generator, shift=self.frames * EMG_STEPS_PER_FRAME)

    def align(self, target: torch.Tensor) -> torch.Tensor:
        return torch.roll(target, self.frames, dims=1)


# ----------------------------------------------------------------------------- tasks

def run_classify(args: argparse.Namespace, device: torch.device) -> tuple[dict, nn.Module, dict]:
    emg = np.load(args.cache / "emg_clean_v1.npy", mmap_mode="r")
    meta = np.load(args.cache / "meta.npy")
    rows = {name: np.where(meta[:, 0] == code)[0] for name, code in
            (("train", TRAIN), ("val", VAL), ("test", TEST))}
    x = {name: to_device(emg, r, device) for name, r in rows.items()}
    y = {name: torch.from_numpy(meta[r, 3]).long() for name, r in rows.items()}
    config = {"outputs": SILENCE_INDEX + 1, "pooled": True, "context": args.context}
    model = build_model(config, device)
    targets = y["train"].to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def predict(m: nn.Module, name: str) -> torch.Tensor:
        return forward(m, x[name]).argmax(dim=-1)

    log: list = []
    best = train(model, x["train"], lambda out, idx: criterion(out, targets[idx]), augment,
                 args.epochs, args.batch, args.lr, args.seed,
                 lambda m: float((predict(m, "val") != y["val"]).float().mean()), log)
    accuracy = {name: float((predict(model, name) == y[name]).float().mean()) for name in ("val", "test")}
    test_prediction = predict(model, "test")
    subjects = meta[rows["test"], 1]
    per_subject = {int(s): float((test_prediction[subjects == s] == y["test"][subjects == s]).float().mean())
                   for s in np.unique(subjects)}
    result = {"task": "classify", "counts": {k: int(len(v)) for k, v in rows.items()},
              "selected_epoch": best["epoch"], "accuracy": accuracy,
              "published_emg_bigru": {"val": 0.7753, "test": 0.7553},
              "test_accuracy_per_subject": per_subject, "log": log}
    return result, model, config


def plan_training_splices(args: argparse.Namespace, corpus: Corpus, device: torch.device
                          ) -> tuple[list[Splice], list[list[int] | None], dict]:
    """Align the training recordings with an audio unit model and plan spliced sentences.

    Only training recordings are aligned and spliced, the alignment model was
    trained on the same training recordings, and no planned sentence may equal a
    held-out sentence.
    """
    if not args.align_model:
        raise SystemExit("--splice-ratio needs --align-model (a saved audio ctc run)")
    aligner, saved = load_model(args.align_model, device)
    if saved["heldout_sentences"] != sorted(corpus.heldout):
        raise SystemExit("The alignment model was trained with a different sentence hold-out")
    rows = corpus.rows["train"]
    mel = np.load(args.cache / "logmel_125hz.npy", mmap_mode="r")
    spectrograms = normalise_mel(to_device(mel, rows, device))
    log_probs = forward(aligner, spectrograms).log_softmax(dim=-1)
    envelopes = spectrograms.mean(dim=2).cpu().numpy()
    del spectrograms

    boundaries: list[list[int] | None] = []
    syllables = []
    durations: list[int] = []
    for i, row in enumerate(rows):
        sentence = corpus.by_index[int(corpus.meta[row, 3])]
        syllables.append(sentence.syllables)
        targets = torch.tensor([corpus.reference["train"][i]])
        try:
            labels, scores = audio_functional.forced_align(log_probs[i:i + 1], targets, blank=0)
            spans = [(s.start, s.end) for s in audio_functional.merge_tokens(labels[0], scores[0].exp())]
        except RuntimeError:
            boundaries.append(None)
            continue
        marks = syllable_boundaries(spans, [len(split_syllable(s)) for s in sentence.syllables],
                                    offset=speech_extent(envelopes[i])[1])
        boundaries.append(marks)
        if marks is not None:
            durations.extend(np.diff(marks).tolist())
    groups = corpus.meta[rows, 1].astype(np.int64) * 100 + corpus.meta[rows, 2]
    forbidden = {corpus.by_index[i].syllables for i in corpus.heldout}
    plans = plan_splices(int(round(args.splice_ratio * len(rows))), groups, syllables, boundaries,
                         forbidden, seed=args.seed)
    training_sentences = {s.syllables for s in corpus.sentences if s.index not in corpus.heldout}
    quantiles = np.percentile(durations, [5, 25, 50, 75, 95]) * 8  # 8 ms per frame
    info = {"ratio": args.splice_ratio, "align_model": args.align_model, "spliced": len(plans),
            "recordings_aligned": int(sum(b is not None for b in boundaries)),
            "recordings_rejected": int(sum(b is None for b in boundaries)),
            "syllable_ms_percentiles_5_25_50_75_95": [float(q) for q in quantiles],
            "spliced_equal_to_a_training_sentence":
                sum(p.syllables in training_sentences for p in plans) / len(plans),
            "examples": [" ".join(p.syllables) for p in plans[:8]]}
    return plans, boundaries, info


def run_ctc(args: argparse.Namespace, device: torch.device) -> tuple[dict, nn.Module, dict]:
    corpus = Corpus(args)
    rows = corpus.rows
    config = {"outputs": len(corpus.units) + 1, "pooled": False, "context": args.context,
              "local_blocks": args.local_blocks}
    use_mel_target = args.mel_weight > 0
    if args.input == "emg":
        source = np.load(args.cache / "emg_clean_v1.npy", mmap_mode="r")
        x = {name: to_device(source, r, device) for name, r in rows.items()}
        config.update(channels=6, strides=(2, 2, 2))
        augmenter = FrameShift() if use_mel_target else augment
    else:
        if use_mel_target:
            raise SystemExit("--mel-weight only applies to --input emg")
        source = np.load(args.cache / "logmel_125hz.npy", mmap_mode="r")
        x = {name: normalise_mel(to_device(source, r, device)) for name, r in rows.items()}
        config.update(channels=int(source.shape[2]), strides=(1, 1, 1))

        def augmenter(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
            return augment(batch, generator, max_shift=19, gain=False)

    mel_target = None
    if use_mel_target:
        mel = np.load(args.cache / "logmel_125hz.npy", mmap_mode="r")
        mel_target = normalise_mel(to_device(mel, rows["train"], device))
        config["aux_outputs"] = int(mel.shape[2])

    train_targets = list(corpus.reference["train"])
    splice_info = None
    if args.splice_ratio > 0:
        if use_mel_target:
            raise SystemExit("--splice-ratio and --mel-weight cannot be combined yet")
        plans, boundaries, splice_info = plan_training_splices(args, corpus, device)
        steps = EMG_STEPS_PER_FRAME if args.input == "emg" else 1
        lead = args.emg_lead_ms if args.input == "emg" else 0  # EMG is sampled once per ms
        splice_info["emg_lead_ms"] = lead
        spliced = render(plans, x["train"].cpu().numpy(), boundaries, steps_per_frame=steps,
                         lead_steps=lead)
        x["train"] = torch.cat([x["train"], torch.from_numpy(spliced).to(device)])
        train_targets += [[corpus.unit_id[u] for s in plan.syllables for u in split_syllable(s)]
                          for plan in plans]
        del spliced

    longest = max(len(target) for target in train_targets)
    padded = torch.zeros(len(train_targets), longest, dtype=torch.long)
    lengths = torch.zeros(len(train_targets), dtype=torch.long)
    for i, target in enumerate(train_targets):
        padded[i, :len(target)] = torch.tensor(target)
        lengths[i] = len(target)
    padded, lengths = padded.to(device), lengths.to(device)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    def loss_fn(outputs, idx: torch.Tensor) -> torch.Tensor:
        logits, predicted_mel = outputs if isinstance(outputs, tuple) else (outputs, None)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
        input_lengths = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.long, device=device)
        loss = ctc(log_probs, padded[idx], input_lengths, lengths[idx])
        if predicted_mel is not None:
            loss = loss + args.mel_weight * nn.functional.mse_loss(
                predicted_mel, augmenter.align(mel_target[idx]))
        return loss

    model = build_model(config, device)
    log: list = []
    best = train(model, x["train"], loss_fn, augmenter, args.epochs, args.batch, args.lr, args.seed,
                 lambda m: error_rate(corpus.reference["val"], decode_units(m, x["val"])), log)
    hypotheses = {name: decode_units(model, x[name]) for name in ("val",) + CELLS}
    result = {"task": "ctc", "input": args.input, "context": args.context,
              "local_blocks": args.local_blocks, "mel_weight": args.mel_weight,
              "splice": splice_info,
              "units": len(corpus.units), "heldout_sentences": sorted(corpus.heldout),
              "counts": {k: int(len(v)) for k, v in rows.items()},
              "selected_epoch": best["epoch"], "val_unit_error_rate": best["score"],
              "cells": corpus.score_units(hypotheses),
              "reference_points_on_unseen_sentences": corpus.reference_points(),
              "examples_unseen_speaker_unseen_sentence":
                  corpus.examples(hypotheses["unseen_speaker_unseen_sentence"]),
              "log": log}
    return result, model, config


def same_trial_identification(prediction: torch.Tensor, truth: torch.Tensor,
                              meta_rows: np.ndarray) -> dict:
    """Does each prediction match its own recording best among the same session's trials?

    Easy to do from timing alone, because the candidate recordings start and stop
    at different moments. Kept for continuity; see ``cross_session_identification``.
    """
    correct = total = groups = 0
    keys = meta_rows[:, 1].astype(np.int64) * 100 + meta_rows[:, 2]
    for key in np.unique(keys):
        members = np.where(keys == key)[0]
        if len(members) < 2:
            continue
        distance = torch.cdist(prediction[members].flatten(1), truth[members].flatten(1))
        correct += int((distance.argmin(dim=1) == torch.arange(len(members))).sum())
        total += len(members)
        groups += 1
    return {"top1": correct / max(1, total), "chance": groups / max(1, total), "trials": total}


def lag_tolerant_distance(queries: torch.Tensor, candidates: torch.Tensor,
                          max_lag: int = 40, step: int = 2) -> torch.Tensor:
    """Smallest Euclidean distance over time shifts of up to ``max_lag`` frames (320 ms)."""
    flat = queries.flatten(1)
    best = torch.full((len(queries), len(candidates)), float("inf"), device=queries.device)
    for lag in range(-max_lag, max_lag + 1, step):
        best = torch.minimum(best, torch.cdist(flat, torch.roll(candidates, lag, dims=1).flatten(1)))
    return best


def cross_session_identification(prediction: torch.Tensor, truth: torch.Tensor, cell_rows: np.ndarray,
                                 meta: np.ndarray, mel: np.ndarray, device: torch.device) -> dict:
    """Pick the sentence by comparing with the speaker's recordings from another session.

    For a trial of speaker p in session a, the candidates are the true spectrograms
    of the cell's sentences spoken by p in a different session. The right answer
    is the other recording of the same sentence. Because the candidates come from
    other takes, the moment speech starts in this trial gives nothing away; a
    time shift of up to 320 ms is allowed when comparing.

    Three views of the predicted spectrogram are scored: ``full``; ``envelope``
    (loudness over time only) and ``shape`` (loudness removed, so only how the
    energy is spread over frequency). ``true_audio`` scores the trial's real
    spectrogram the same way and is the ceiling for this test.
    """
    views = {
        "full": lambda m: m,
        "envelope": lambda m: m.mean(dim=2, keepdim=True),
        "shape": lambda m: m - m.mean(dim=2, keepdim=True),
    }
    counts = {name: 0 for name in list(views) + ["true_audio"]}
    total = 0
    cell_meta = meta[cell_rows]
    sentences_in_cell = np.unique(cell_meta[:, 3])
    for subject in np.unique(cell_meta[:, 1]):
        subject_rows = np.where(meta[:, 1] == subject)[0]
        sessions = np.unique(meta[subject_rows, 2])
        for session in np.unique(cell_meta[cell_meta[:, 1] == subject, 2]):
            others = sessions[sessions != session]
            if not len(others):
                continue
            # Nearest other session, so that drift over a long sitting does not lower the ceiling.
            reference_session = others[np.argmin(np.abs(others - session))]
            candidate_rows = subject_rows[(meta[subject_rows, 2] == reference_session)
                                          & np.isin(meta[subject_rows, 3], sentences_in_cell)]
            members = np.where((cell_meta[:, 1] == subject) & (cell_meta[:, 2] == session))[0]
            candidate_sentences = meta[candidate_rows, 3]
            position = {int(s): k for k, s in enumerate(candidate_sentences)}
            keep = [int(m) for m in members if int(cell_meta[m, 3]) in position]
            if len(candidate_rows) < 2 or not keep:
                continue
            answer = torch.tensor([position[int(cell_meta[m, 3])] for m in keep], device=device)
            candidates = normalise_mel(to_device(mel, candidate_rows, device))
            query = prediction[keep].to(device)
            for name, view in views.items():
                picked = lag_tolerant_distance(view(query), view(candidates)).argmin(dim=1)
                counts[name] += int((picked == answer).sum())
            picked = lag_tolerant_distance(truth[keep].to(device), candidates).argmin(dim=1)
            counts["true_audio"] += int((picked == answer).sum())
            total += len(keep)
    out = {name: correct / max(1, total) for name, correct in counts.items()}
    out.update(trials=total, chance=1 / max(1, len(sentences_in_cell)))
    return out


def mel_scores(prediction: torch.Tensor, truth: torch.Tensor, cell_rows: np.ndarray,
               meta: np.ndarray, mel: np.ndarray, device: torch.device) -> dict:
    """Error, correlation and identification for one cell (tensors on the CPU)."""
    p, t = prediction.flatten(1), truth.flatten(1)
    pc, tc = p - p.mean(dim=1, keepdim=True), t - t.mean(dim=1, keepdim=True)
    correlation = (pc * tc).sum(dim=1) / (pc.norm(dim=1) * tc.norm(dim=1) + 1e-8)
    return {"recordings": len(truth), "mse": float(((prediction - truth) ** 2).mean()),
            "correlation": float(correlation.mean()),
            "same_trial_identification": same_trial_identification(prediction, truth, meta[cell_rows]),
            "cross_session_identification":
                cross_session_identification(prediction, truth, cell_rows, meta, mel, device)}


def run_mel(args: argparse.Namespace, device: torch.device) -> tuple[dict, nn.Module, dict]:
    corpus = Corpus(args)
    rows, meta = corpus.rows, corpus.meta
    emg = np.load(args.cache / "emg_clean_v1.npy", mmap_mode="r")
    mel = np.load(args.cache / "logmel_125hz.npy", mmap_mode="r")
    x = {name: to_device(emg, r, device) for name, r in rows.items()}
    target = {name: normalise_mel(to_device(mel, r, device)) for name, r in rows.items()}
    augmenter = FrameShift()
    config = {"outputs": int(mel.shape[2]), "pooled": False, "context": args.context,
              "local_blocks": args.local_blocks}
    model = build_model(config, device)
    log: list = []
    best = train(model, x["train"],
                 lambda out, idx: nn.functional.mse_loss(out, augmenter.align(target["train"][idx])),
                 augmenter, args.epochs, args.batch, args.lr, args.seed,
                 lambda m: float(((forward(m, x["val"]) - target["val"].cpu()) ** 2).mean()), log)

    # Input-independent reference: the average training spectrogram for every trial.
    average = target["train"].mean(dim=0, keepdim=True).cpu()
    cells, reference = {}, {}
    for name in ("val",) + CELLS:
        truth = target[name].cpu()
        cells[name] = mel_scores(forward(model, x[name]), truth, rows[name], meta, mel, device)
        reference[name] = mel_scores(average.expand_as(truth).clone(), truth, rows[name], meta, mel, device)
    result = {"task": "mel", "context": args.context, "local_blocks": args.local_blocks,
              "heldout_sentences": sorted(corpus.heldout),
              "counts": {k: int(len(v)) for k, v in rows.items()},
              "selected_epoch": best["epoch"], "val_mse": best["score"], "cells": cells,
              "average_spectrogram_reference": reference, "log": log}
    return result, model, config


def run_cascade(args: argparse.Namespace, device: torch.device) -> tuple[dict, None, dict]:
    """EMG -> predicted spectrogram -> units, using two models trained separately."""
    corpus = Corpus(args)
    mel_model, mel_saved = load_model(args.mel_model, device)
    unit_model, unit_saved = load_model(args.unit_model, device)
    for saved in (mel_saved, unit_saved):
        if saved["heldout_sentences"] != sorted(corpus.heldout):
            raise SystemExit("The saved models were trained with a different sentence hold-out")
    emg = np.load(args.cache / "emg_clean_v1.npy", mmap_mode="r")
    mel = np.load(args.cache / "logmel_125hz.npy", mmap_mode="r")
    predicted, real = {}, {}
    for name in ("val",) + CELLS:
        spectrogram = forward(mel_model, to_device(emg, corpus.rows[name], device))
        predicted[name] = decode_units(unit_model, spectrogram.to(device))
        real[name] = decode_units(unit_model, normalise_mel(to_device(mel, corpus.rows[name], device)))
    result = {"task": "cascade", "mel_model": args.mel_model, "unit_model": args.unit_model,
              "heldout_sentences": sorted(corpus.heldout),
              "cells_from_predicted_spectrogram": corpus.score_units(predicted),
              "cells_from_real_audio": corpus.score_units(real),
              "reference_points_on_unseen_sentences": corpus.reference_points(),
              "examples_unseen_speaker_unseen_sentence":
                  corpus.examples(predicted["unseen_speaker_unseen_sentence"]),
              "log": []}
    return result, None, {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["classify", "ctc", "mel", "cascade"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--cache", type=Path, required=True,
                        help="Explicit path to the prepared AVE-Speech cache")
    parser.add_argument("--table", type=Path, required=True,
                        help="Explicit path to phonetic_transcription.xlsx")
    parser.add_argument("--input", choices=["emg", "mel"], default="emg",
                        help="ctc only: recognise units from EMG or from the paired audio")
    parser.add_argument("--mel-weight", type=float, default=0.0,
                        help="ctc with EMG only: weight of the frame-aligned mel target")
    parser.add_argument("--splice-ratio", type=float, default=0.0,
                        help="ctc only: spliced training sentences per real one (0 disables)")
    parser.add_argument("--align-model", help="ctc with --splice-ratio: saved audio ctc run used to align")
    parser.add_argument("--emg-lead-ms", type=int, default=0,
                        help="ctc with --splice-ratio and EMG: cut EMG this much earlier than the audio")
    parser.add_argument("--mel-model", help="cascade only: name of a saved mel run")
    parser.add_argument("--unit-model", help="cascade only: name of a saved audio ctc run")
    parser.add_argument("--context", choices=["gru", "local"], default="gru")
    parser.add_argument("--local-blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    output = PROJECT / "reports" / f"{args.name}.json"
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new --name")
    global PROGRESS
    output.parent.mkdir(exist_ok=True)
    PROGRESS = output.with_suffix(".progress.jsonl")
    PROGRESS.write_text("", encoding="utf-8")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    task = {"classify": run_classify, "ctc": run_ctc, "mel": run_mel, "cascade": run_cascade}[args.task]
    result, model, config = task(args, device)
    result.update({"name": args.name, "seed": args.seed, "epochs": args.epochs, "batch": args.batch,
                   "lr": args.lr, "device": str(device), "torch": torch.__version__,
                   "minutes": round((time.time() - started) / 60, 1)})
    if model is not None:
        (PROJECT / "models").mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(),
                    "config": {k: list(v) if isinstance(v, tuple) else v for k, v in config.items()},
                    "heldout_sentences": result.get("heldout_sentences", []), "name": args.name},
                   PROJECT / "models" / f"{args.name}.pt")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if not result["log"]:
        PROGRESS.unlink()  # nothing was trained, so there is no per-epoch log to keep
    print(json.dumps({k: v for k, v in result.items() if k not in {"log", "test_accuracy_per_subject"}},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
