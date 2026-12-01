"""How much does a little data from a new speaker help a model trained on others?

All examples below additionally require --cache CACHE_DIR --table PROMPT_XLSX.
See README.md for source-only setup and explicit input-path examples.

Starts from a saved EMG unit model trained on speakers 1-70. For each speaker the
model has never seen, it fine-tunes a copy on that speaker's first 1, 2 or 4
sessions (trained sentences only, 80 recordings of 2 s per session) and scores
the speaker's sessions 5-10, which are never used for fine-tuning. Zero sessions
is the model as it is.

The fine-tuning learning rate is chosen on the validation speakers (71-80) with
two calibration sessions; the test speakers (81-100) are only scored.

Usage:
    python -I scripts/calibrate_speaker.py --name x3-calibration --model s2-units-gru-splice
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from mandarin_ave.corpus import SILENCE_INDEX  # noqa: E402
from mandarin_ave.metrics import error_rate  # noqa: E402
from mandarin_ave.model import augment  # noqa: E402
from run_experiment import TEST, VAL, Corpus, build_model, decode_units, load_model, to_device  # noqa: E402

EVAL_FROM = 4  # sessions with this position or later (0-based, sorted) are scored


def fine_tune(state: dict, config: dict, x: torch.Tensor, targets: list[list[int]], steps: int,
              lr: float, batch: int, seed: int) -> nn.Module:
    """Fine-tune a copy of the model on one speaker's calibration recordings."""
    device = x.device
    model = build_model(config, device)
    model.load_state_dict(state)
    longest = max(len(t) for t in targets)
    padded = torch.zeros(len(targets), longest, dtype=torch.long, device=device)
    lengths = torch.tensor([len(t) for t in targets], device=device)
    for i, target in enumerate(targets):
        padded[i, :len(target)] = torch.tensor(target, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    generator = torch.Generator(device=device).manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    model.train()
    for _ in range(steps):
        rows = torch.randint(0, len(x), (min(batch, len(x)),), generator=order).to(device)
        logits = model(augment(x[rows], generator))
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
        frames = torch.full((len(rows),), logits.shape[1], dtype=torch.long, device=device)
        loss = ctc(log_probs, padded[rows], frames, lengths[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model.eval()


def speaker_scores(corpus: Corpus, emg: np.ndarray, subject: int, state: dict, config: dict,
                   sessions: tuple[int, ...], steps: int, lr: float, batch: int, seed: int,
                   device: torch.device) -> dict | None:
    """Unit error on a speaker's later sessions after 0..n calibration sessions."""
    meta = corpus.meta
    rows = np.flatnonzero((meta[:, 1] == subject) & (meta[:, 3] != SILENCE_INDEX))
    available = sorted(set(meta[rows, 2].tolist()))
    if len(available) <= EVAL_FROM or max(sessions) > EVAL_FROM:
        return None
    x = to_device(emg, rows, device)
    labels = [corpus.labels(int(s)) for s in meta[rows, 3]]
    session = meta[rows, 2]
    unseen = np.isin(meta[rows, 3], sorted(corpus.heldout))
    scored = np.isin(session, available[EVAL_FROM:])
    cells = {"trained_sentences": np.flatnonzero(scored & ~unseen),
             "unseen_sentences": np.flatnonzero(scored & unseen)}
    out = {}
    for count in sessions:
        if count == 0:
            model = build_model(config, device)
            model.load_state_dict(state)
            model.eval()
        else:
            chosen = np.flatnonzero(np.isin(session, available[:count]) & ~unseen)
            model = fine_tune(state, config, x[torch.from_numpy(chosen).to(device)],
                              [labels[i] for i in chosen], steps, lr, batch, seed)
        out[str(count)] = {
            name: error_rate([labels[i] for i in idx], decode_units(model, x[torch.from_numpy(idx).to(device)]))
            for name, idx in cells.items()}
        del model
    return out


def summarise(per_speaker: dict[int, dict], sessions: tuple[int, ...]) -> dict:
    summary = {}
    for count in sessions:
        entry = {"calibration_recordings": 80 * count, "calibration_signal_minutes": round(80 * count * 2 / 60, 1)}
        for cell in ("trained_sentences", "unseen_sentences"):
            values = np.array([s[str(count)][cell] for s in per_speaker.values()])
            entry[cell] = {"mean": float(values.mean()), "median": float(np.median(values)),
                           "best": float(values.min()), "worst": float(values.max())}
        summary[str(count)] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True, help="saved EMG ctc run in models/")
    parser.add_argument("--cache", type=Path, required=True,
                        help="Explicit path to the prepared AVE-Speech cache")
    parser.add_argument("--table", type=Path, required=True,
                        help="Explicit path to phonetic_transcription.xlsx")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rates", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    output = PROJECT / "reports" / f"{args.name}.json"
    if output.exists():
        raise SystemExit(f"{output} exists; choose a new --name")

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    corpus = Corpus(args)
    model, saved = load_model(args.model, device)
    if saved["config"]["channels"] != 6:
        raise SystemExit("calibration is defined for EMG models")
    config = dict(saved["config"])
    if "strides" in config:
        config["strides"] = tuple(config["strides"])
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    del model
    emg = np.load(args.cache / "emg_clean_v1.npy", mmap_mode="r")
    subjects = {split: sorted(set(corpus.meta[corpus.meta[:, 0] == split, 1].tolist()))
                for split in (VAL, TEST)}

    # Choose the learning rate on the validation speakers with two calibration sessions.
    selection = {}
    for lr in args.rates:
        scores = [speaker_scores(corpus, emg, s, state, config, (2,), args.steps, lr, args.batch,
                                 args.seed, device) for s in subjects[VAL]]
        selection[str(lr)] = float(np.mean([s["2"]["trained_sentences"] for s in scores if s]))
        print(f"validation speakers, lr {lr:g}: trained-sentence unit error {100 * selection[str(lr)]:.1f}%",
              flush=True)
    best_lr = float(min(selection, key=selection.get))

    sessions = (0, 1, 2, 4)
    per_speaker = {}
    for subject in subjects[TEST]:
        scores = speaker_scores(corpus, emg, subject, state, config, sessions, args.steps, best_lr,
                                args.batch, args.seed, device)
        if scores:
            per_speaker[int(subject)] = scores
            print(f"speaker {subject}: " + "  ".join(
                f"{k} sess {100 * v['trained_sentences']:.1f}/{100 * v['unseen_sentences']:.1f}"
                for k, v in scores.items()), flush=True)
    summary = summarise(per_speaker, sessions)
    report = {"name": args.name, "model": args.model, "steps": args.steps, "batch": args.batch,
              "seed": args.seed, "learning_rate_selection_on_validation_speakers": selection,
              "learning_rate": best_lr, "scored_sessions": "5th and later of each speaker",
              "test_speakers": len(per_speaker), "summary": summary,
              "per_speaker": per_speaker, "definition": __doc__.split("Usage:")[0].strip(),
              "minutes": round((time.time() - started) / 60, 1)}
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\ncalibration sessions | signal min | trained sentences: mean median best worst | unseen: mean")
    for count, entry in summary.items():
        t, u = entry["trained_sentences"], entry["unseen_sentences"]
        print(f"{count:>20} | {entry['calibration_signal_minutes']:10.1f} | "
              f"{100 * t['mean']:23.1f} {100 * t['median']:6.1f} {100 * t['best']:5.1f} {100 * t['worst']:5.1f}"
              f" | {100 * u['mean']:12.1f}")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
