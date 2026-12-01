"""Tests for syllable boundaries and splicing. No recordings are needed."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mandarin_ave.splice import (  # noqa: E402
    FRAMES, plan_splices, render, speech_extent, syllable_boundaries,
)


class BoundaryTest(unittest.TestCase):
    def test_speech_extent(self) -> None:
        envelope = np.full(FRAMES, -5.0)
        envelope[80:160] = 2.0
        onset, offset = speech_extent(envelope)
        self.assertTrue(76 <= onset <= 82)
        self.assertTrue(158 <= offset <= 164)

    def test_syllables_start_just_before_their_first_unit(self) -> None:
        # "w o | e | l e": units w(80-82) o(82-84), e(110-112), l(140-141) e(142-144)
        spans = [(80, 82), (82, 84), (110, 112), (140, 141), (142, 144)]
        self.assertEqual(syllable_boundaries(spans, [2, 1, 2], offset=170), [75, 105, 135, 170])

    def test_last_syllable_length_is_bounded(self) -> None:
        spans = [(60, 62), (90, 92)]
        # Loudness ends too early or far too late: fall back to 160 ms and 320 ms.
        self.assertEqual(syllable_boundaries(spans, [1, 1], offset=95), [55, 85, 110])
        self.assertEqual(syllable_boundaries(spans, [1, 1], offset=240), [55, 85, 130])

    def test_first_boundary_stays_inside_the_recording(self) -> None:
        self.assertEqual(syllable_boundaries([(2, 4), (30, 32)], [1, 1], offset=60)[0], 0)

    def test_rejects_bad_alignments(self) -> None:
        self.assertIsNone(syllable_boundaries([(10, 20)], [1, 1], offset=30))            # unit missing
        self.assertIsNone(syllable_boundaries([(50, 60), (50, 60)], [1, 1], offset=70))  # no order


def toy_corpus() -> tuple[np.ndarray, list, list, np.ndarray]:
    """Eight recordings in two groups; each sample stores its recording and syllable."""
    names = ["ba", "ma", "di", "li", "gu", "ku"]
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    syllables, boundaries = [], []
    signal = np.zeros((8, FRAMES, 2), dtype=np.float32)
    for r in range(8):
        chosen = (names[r % 6], names[(r + 1) % 6], names[(r + 3) % 6])
        marks = [60 + r, 100 + r, 140 + r, 180 + r]
        syllables.append(chosen)
        boundaries.append(marks)
        signal[r, :, 0] = r                       # which recording
        signal[r, :marks[0], 1] = -1              # leading silence
        signal[r, marks[-1]:, 1] = -2             # trailing silence
        for k in range(3):
            signal[r, marks[k]:marks[k + 1], 1] = names.index(chosen[k])
    return groups, syllables, boundaries, signal


class SpliceTest(unittest.TestCase):
    def test_plan_is_deterministic_and_stays_within_a_group(self) -> None:
        groups, syllables, boundaries, _ = toy_corpus()
        plans = plan_splices(40, groups, syllables, boundaries, forbidden=set(), seed=3)
        self.assertEqual(plans, plan_splices(40, groups, syllables, boundaries, forbidden=set(), seed=3))
        for plan in plans:
            members = {groups[r] for r, _ in plan.pieces} | {groups[plan.lead_source], groups[plan.trail_source]}
            self.assertEqual(len(members), 1)
            self.assertEqual(plan.syllables, tuple(syllables[r][p] for r, p in plan.pieces))

    def test_forbidden_sequences_are_never_planned(self) -> None:
        groups, syllables, boundaries, _ = toy_corpus()
        first = plan_splices(60, groups, syllables, boundaries, forbidden=set(), seed=1)
        banned = {first[0].syllables, first[1].syllables}
        again = plan_splices(60, groups, syllables, boundaries, forbidden=banned, seed=1)
        self.assertFalse(banned & {p.syllables for p in again})

    def test_unusable_recordings_are_left_out(self) -> None:
        groups, syllables, boundaries, _ = toy_corpus()
        boundaries[2] = None
        for plan in plan_splices(40, groups, syllables, boundaries, forbidden=set(), seed=0):
            self.assertNotIn(2, [r for r, _ in plan.pieces] + [plan.lead_source, plan.trail_source])

    def test_render_puts_the_planned_syllables_in_order(self) -> None:
        groups, syllables, boundaries, signal = toy_corpus()
        names = ["ba", "ma", "di", "li", "gu", "ku"]
        plans = plan_splices(25, groups, syllables, boundaries, forbidden=set(), seed=5)
        rendered = render(plans, signal, boundaries)
        self.assertEqual(rendered.shape, (25, FRAMES, 2))
        for plan, out in zip(plans, rendered):
            labels = out[:, 1]
            self.assertTrue((labels[:plan.lead_frames] == -1).all())
            speech = labels[labels >= 0]
            order = [int(v) for i, v in enumerate(speech) if i == 0 or v != speech[i - 1]]
            expected = [names.index(s) for s in plan.syllables]
            collapsed = [v for i, v in enumerate(expected) if i == 0 or v != expected[i - 1]]
            self.assertEqual(order, collapsed)
            self.assertEqual(labels[-1], -2)

    def test_lead_moves_every_cut_earlier(self) -> None:
        groups, syllables, boundaries, signal = toy_corpus()
        plans = plan_splices(10, groups, syllables, boundaries, forbidden=set(), seed=4)
        fine = np.repeat(signal, 8, axis=1)
        plain = render(plans, fine, boundaries, steps_per_frame=8)
        early = render(plans, fine, boundaries, steps_per_frame=8, lead_steps=40)
        self.assertEqual(early.shape, plain.shape)
        for plan, a, b in zip(plans, plain, early):
            start = plan.lead_frames * 8
            recording, position = plan.pieces[0]
            source_start = boundaries[recording][position] * 8
            # The first piece now begins 40 steps earlier in its source recording.
            np.testing.assert_array_equal(a[start:start + 40], fine[recording, source_start:source_start + 40])
            np.testing.assert_array_equal(b[start:start + 40], fine[recording, source_start - 40:source_start])

    def test_render_at_emg_resolution_matches_frame_resolution(self) -> None:
        groups, syllables, boundaries, signal = toy_corpus()
        plans = plan_splices(10, groups, syllables, boundaries, forbidden=set(), seed=2)
        fine = render(plans, np.repeat(signal, 8, axis=1), boundaries, steps_per_frame=8)
        self.assertEqual(fine.shape, (10, FRAMES * 8, 2))
        np.testing.assert_array_equal(fine[:, ::8], render(plans, signal, boundaries))


if __name__ == "__main__":
    unittest.main()
