"""Build new training sentences by splicing syllables cut from different recordings.

The corpus has only 100 sentences, so a model sees very few syllable orders.
Given syllable boundaries for each training recording, this module plans random
syllable sequences within one speaker and session and renders them from the
recorded signals. The same plan can be rendered for the spectrogram and for the
EMG of the same trials, because the two are recorded in step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAMES = 250


def speech_extent(envelope: np.ndarray, level: float = 0.3) -> tuple[int, int]:
    """First and one-past-last frame where loudness exceeds a fraction of its range.

    Args:
        envelope: Loudness per frame (for example the band mean of a log-mel).
        level: Threshold as a fraction of the way from the quietest to the loudest frame.
    """
    smooth = np.convolve(envelope, np.ones(5) / 5, mode="same")
    threshold = smooth.min() + level * (smooth.max() - smooth.min())
    active = np.flatnonzero(smooth >= threshold)
    return int(active[0]), int(active[-1]) + 1


def syllable_boundaries(unit_spans: list[tuple[int, int]], syllable_sizes: list[int],
                        offset: int, lead: int = 5, tail: tuple[int, int] = (20, 40)
                        ) -> list[int] | None:
    """Turn per-unit frame spans into one boundary list for the syllables.

    A CTC alignment marks only the frames where each unit is emitted. Measured on
    this corpus, the audio model emits both units of a syllable within 2-3 frames
    at the syllable's start: loudness dips about 40 ms before the first emitted
    frame and rises right after it, and a sentence-final syllable has decayed
    about 240 ms after it. Each syllable therefore runs from ``lead`` frames
    before its first emitted frame to ``lead`` frames before the next syllable's.

    Args:
        unit_spans: (start, end) frames of each unit, end exclusive, in order.
        syllable_sizes: Number of units in each syllable (1 or 2).
        offset: One past the last loud frame of the recording. It ends the last
            syllable, but only within ``tail`` frames (160-320 ms) of that
            syllable's start, because loudness is unreliable in noisy trials.
        lead: Frames before a syllable's first emitted unit where it begins (40 ms).

    Returns:
        ``len(syllable_sizes) + 1`` increasing frame indices, or None when the
        alignment is unusable (wrong unit count or syllables out of order).
    """
    if len(unit_spans) != sum(syllable_sizes) or not syllable_sizes:
        return None
    starts, position = [], 0
    for size in syllable_sizes:
        starts.append(unit_spans[position][0])
        position += size
    if any(later <= earlier for earlier, later in zip(starts, starts[1:])):
        return None
    boundaries = [max(0, start - lead) for start in starts]
    boundaries.append(min(max(offset, starts[-1] + tail[0]), starts[-1] + tail[1], FRAMES))
    if any(b <= a for a, b in zip(boundaries, boundaries[1:])):
        return None
    return boundaries


@dataclass(frozen=True)
class Splice:
    """One synthetic recording: silence, then syllables from several source recordings."""

    lead_source: int                      # recording that supplies the leading silence
    lead_frames: int
    pieces: tuple[tuple[int, int], ...]   # (recording, syllable position) in order
    trail_source: int                     # recording that supplies the trailing silence
    syllables: tuple[str, ...]


def plan_splices(count: int, groups: np.ndarray, syllables: list[tuple[str, ...]],
                 boundaries: list[list[int] | None], forbidden: set[tuple[str, ...]],
                 seed: int, lengths: tuple[int, ...] = (3, 4, 5),
                 length_weights: tuple[float, ...] = (0.18, 0.48, 0.34)) -> list[Splice]:
    """Plan ``count`` synthetic recordings.

    Syllables are drawn only from recordings of the same speaker and session
    (``groups``), so electrode placement and voice stay fixed within a splice.
    Syllable types are drawn uniformly, which evens out the corpus' heavy skew
    towards a few words.

    Args:
        count: Number of splices to plan.
        groups: Speaker-session id of each training recording.
        syllables: Syllable sequence of each training recording.
        boundaries: Syllable boundaries of each recording, None if unusable.
        forbidden: Syllable sequences that must not be produced (the held-out sentences).
        seed: Random seed; the plan is a pure function of the inputs.
    """
    rng = np.random.default_rng(seed)
    usable = np.array([b is not None for b in boundaries])
    bank: dict[int, dict[str, list[tuple[int, int]]]] = {}
    lead_ok: dict[int, list[int]] = {}
    trail_ok: dict[int, list[int]] = {}
    for recording in np.flatnonzero(usable):
        group = int(groups[recording])
        marks = boundaries[recording]
        for position, syllable in enumerate(syllables[recording]):
            bank.setdefault(group, {}).setdefault(syllable, []).append((int(recording), position))
        if marks[0] >= 8:
            lead_ok.setdefault(group, []).append(int(recording))
        if FRAMES - marks[-1] >= 8:
            trail_ok.setdefault(group, []).append(int(recording))
    eligible = [g for g in bank if g in lead_ok and g in trail_ok and len(bank[g]) >= 5]
    if not eligible:
        raise ValueError("No speaker-session has enough aligned recordings to splice")
    sizes = np.array([sum(len(v) for v in bank[g].values()) for g in eligible], dtype=float)
    plans: list[Splice] = []
    while len(plans) < count:
        group = eligible[rng.choice(len(eligible), p=sizes / sizes.sum())]
        types = sorted(bank[group])
        chosen = [types[i] for i in rng.integers(0, len(types), size=rng.choice(lengths, p=length_weights))]
        if tuple(chosen) in forbidden:
            continue
        pieces = tuple(bank[group][t][rng.integers(0, len(bank[group][t]))] for t in chosen)
        speech = sum(boundaries[r][p + 1] - boundaries[r][p] for r, p in pieces)
        if speech > FRAMES - 30:
            continue
        lead = int(rng.integers(15, min(110, FRAMES - speech - 15) + 1))
        first, last = pieces[0][0], pieces[-1][0]
        lead_source = first if boundaries[first][0] >= 8 else lead_ok[group][rng.integers(0, len(lead_ok[group]))]
        trail_source = last if FRAMES - boundaries[last][-1] >= 8 else \
            trail_ok[group][rng.integers(0, len(trail_ok[group]))]
        plans.append(Splice(lead_source, lead, pieces, trail_source, tuple(chosen)))
    return plans


def _fill(silence: np.ndarray, length: int) -> np.ndarray:
    """Repeat a stretch of recorded silence until it covers ``length`` steps."""
    if not len(silence):
        return np.zeros((length, silence.shape[1]), dtype=silence.dtype)
    repeats = -(-length // len(silence))
    return np.tile(silence, (repeats, 1))[:length]


def render(plans: list[Splice], recordings: np.ndarray, boundaries: list[list[int] | None],
           steps_per_frame: int = 1, lead_steps: int = 0) -> np.ndarray:
    """Cut and join the planned pieces from ``recordings``.

    Args:
        plans: Output of ``plan_splices``.
        recordings: Training signals, shape (recordings, 250 * steps_per_frame, channels).
        boundaries: The boundaries the plan was made with, in frames.
        steps_per_frame: 1 for 125 Hz spectrogram frames, 8 for 1 kHz EMG.
        lead_steps: Move every cut this many steps earlier. Muscle activity
            precedes the sound it produces, so EMG may need earlier cuts than
            the audio-derived boundaries.

    Returns:
        float32 array, shape (len(plans), 250 * steps_per_frame, channels).
    """
    total = FRAMES * steps_per_frame
    output = np.empty((len(plans), total, recordings.shape[2]), dtype=np.float32)

    def cut(frame: int) -> int:
        return max(0, frame * steps_per_frame - lead_steps)

    for i, plan in enumerate(plans):
        parts = [_fill(recordings[plan.lead_source, :cut(boundaries[plan.lead_source][0])],
                       plan.lead_frames * steps_per_frame)]
        for recording, position in plan.pieces:
            marks = boundaries[recording]
            parts.append(recordings[recording, cut(marks[position]):cut(marks[position + 1])])
        used = sum(len(p) for p in parts)
        parts.append(_fill(recordings[plan.trail_source, cut(boundaries[plan.trail_source][-1]):],
                           total - used))
        output[i] = np.concatenate(parts)[:total]
    return output
