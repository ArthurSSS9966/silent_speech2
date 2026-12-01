"""Tests for error rates, CTC collapsing, filtering and model shapes."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mandarin_ave.data import clean  # noqa: E402
from mandarin_ave.metrics import collapse_ctc, edit_distance, error_rate, matched_units  # noqa: E402
from mandarin_ave.model import EMGModel  # noqa: E402


class MetricsTest(unittest.TestCase):
    def test_edit_distance(self) -> None:
        self.assertEqual(edit_distance([1, 2, 3], [1, 2, 3]), 0)
        self.assertEqual(edit_distance([1, 2, 3], [1, 3]), 1)
        self.assertEqual(edit_distance([1, 2, 3], []), 3)
        self.assertEqual(edit_distance([], [4, 5]), 2)
        self.assertEqual(edit_distance("kitten", "sitting"), 3)

    def test_error_rate_pools_edits_over_reference_length(self) -> None:
        self.assertAlmostEqual(error_rate([[1, 2], [3, 4, 5, 6]], [[1, 2], [3, 4]]), 2 / 6)

    def test_collapse_ctc(self) -> None:
        self.assertEqual(collapse_ctc([0, 3, 3, 0, 3, 5, 5, 0]), [3, 3, 5])
        self.assertEqual(collapse_ctc([0, 0, 0]), [])

    def test_matched_units(self) -> None:
        self.assertEqual(matched_units("abc", "abc"), [True, True, True])
        self.assertEqual(matched_units("abc", ""), [False, False, False])
        self.assertEqual(matched_units(["w", "o", "k", "ou", "k", "e"], ["w", "o", "k", "e", "k", "e"]),
                         [True, True, True, False, True, True])
        # Two substitutions and "delete, match, insert" both cost two edits: prefer the match.
        self.assertEqual(matched_units("ab", "bc"), [False, True])
        self.assertEqual(matched_units("ba", "b"), [True, False])

    def test_matched_units_agrees_with_edit_distance(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            ref = rng.integers(0, 4, size=rng.integers(0, 7)).tolist()
            hyp = rng.integers(0, 4, size=rng.integers(0, 7)).tolist()
            matches = sum(matched_units(ref, hyp))
            # edits >= substitutions + deletions = len(ref) - matches, and one extra per surplus item
            self.assertGreaterEqual(edit_distance(ref, hyp), len(ref) - matches)
            self.assertLessEqual(matches, min(len(ref), len(hyp)))


class CleanTest(unittest.TestCase):
    def test_removes_mains_and_offset(self) -> None:
        t = np.arange(2000) / 1000
        rng = np.random.default_rng(0)
        signal_part = rng.standard_normal((2000, 6))
        # Mains 20 times larger than the signal, about the worst case measured in the corpus.
        raw = 500 + 20 * np.sin(2 * np.pi * 50 * t)[:, None] + signal_part
        out = clean(raw)
        self.assertEqual(out.shape, (2000, 6))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out.mean(axis=0), 0, atol=1e-3)
        np.testing.assert_allclose(out.std(axis=0), 1, atol=1e-2)
        mains_bin = 100  # 50 Hz at 0.5 Hz resolution
        before = np.abs(np.fft.rfft((raw - raw.mean(axis=0))[:, 0]))[mains_bin]
        after = np.abs(np.fft.rfft(out[:, 0]))[mains_bin]
        # The finite 2 s window leaves a small edge transient, so require 26 dB, not perfection.
        self.assertLess(after, 0.05 * before)


class ModelTest(unittest.TestCase):
    def test_output_shapes(self) -> None:
        x = torch.randn(3, 2000, 6)
        for context in ("gru", "local"):
            frames = EMGModel(outputs=60, pooled=False, context=context).eval()(x)
            self.assertEqual(tuple(frames.shape), (3, 250, 60))
        pooled = EMGModel(outputs=101, pooled=True).eval()(x)
        self.assertEqual(tuple(pooled.shape), (3, 101))

    def test_local_context_is_bounded(self) -> None:
        """A change late in the trial must not alter early frames of the local model."""
        torch.manual_seed(0)
        model = EMGModel(outputs=10, pooled=False, context="local", local_blocks=4).eval()
        x = torch.randn(1, 2000, 6)
        changed = x.clone()
        changed[:, 1500:] += 5
        with torch.no_grad():
            difference = (model(x) - model(changed)).abs().amax(dim=-1)[0]
        self.assertEqual(float(difference[:125].max()), 0.0)   # first second untouched
        self.assertGreater(float(difference[200:].max()), 0.0)


if __name__ == "__main__":
    unittest.main()
