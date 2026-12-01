"""Protect error accounting, repeated-phone decoding and training-only augmentation."""

import itertools
import sys
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.error_analysis import align_errors, greedy_ids
from mona_runtime.phone_decoder import PhoneDecoder
from mona_runtime.emg_augmentation import augment_raw_emg
from mona_runtime.signal_calibration import apply_channel_gains, fit_channel_gains
from mona_runtime.phone_targets import canonical_phone_targets, normalize_phone_text
from scripts.calibrate_phone_decoder import split_group
from train_mona_smoke import edit_distance


class PerAnalysisTests(unittest.TestCase):
    def test_versioned_phone_targets_remove_only_boundary_artifacts(self):
        tokens = ["D", "OW", "N", "T", "|", "_"]
        g2p = lambda _text: ["D", "OW1", "N", "T", " ", ",", " ", "D", " ", "."]
        self.assertEqual(canonical_phone_targets("text", g2p, tokens), [0, 1, 2, 3, 4, 0])
        self.assertEqual(normalize_phone_text("I\u2019m speaking\u2014silently"), "I'm speaking silently")
        with self.assertRaises(ValueError):
            canonical_phone_targets(".", lambda _x: ["."], tokens)

    def test_fixed_channel_calibration_is_identity_and_chunk_invariant(self):
        x = np.random.default_rng(42).normal(size=(96, 8)).astype(np.float32)
        np.testing.assert_array_equal(apply_channel_gains(x, np.ones(8)), x)
        gains = np.linspace(.7, 1.4, 8)
        together = apply_channel_gains(x, gains)
        chunks = np.concatenate([apply_channel_gains(x[:31], gains), apply_channel_gains(x[31:], gains)])
        np.testing.assert_array_equal(together, chunks)
        scaled = apply_channel_gains(x, np.full(8, 1.2))
        fitted = fit_channel_gains([x], [scaled], (.5, 2))
        np.testing.assert_allclose(fitted, np.full(8, 1 / 1.2), atol=1e-6)

    def test_error_counts_equal_reference_levenshtein(self):
        sequences = [list(p) for size in range(4) for p in itertools.product(range(2), repeat=size)]
        for a in sequences:
            for b in sequences:
                result = align_errors(a, b)
                self.assertEqual(result["edits"], edit_distance(a, b))
                self.assertEqual(result["edits"], sum(result[k] for k in ("substitutions", "deletions", "insertions")))

    def test_repeat_collapse_occurs_before_blank_removal(self):
        x = np.full((5, 3), -20, dtype=np.float32)
        x[np.arange(5), [0, 0, 2, 0, 2]] = 0
        self.assertEqual(greedy_ids(x, 2), [0, 0])
        self.assertEqual(PhoneDecoder(["A", "|", "_"])(x), [0, 0])

    def test_acoustic_beam_keeps_repeats_and_all_blank(self):
        decoder = PhoneDecoder(["A", "|", "_"], "ctc_logadd")
        x = np.full((5, 3), -20, dtype=np.float32)
        x[np.arange(5), [0, 0, 2, 0, 2]] = 0
        self.assertEqual(decoder(x), [0, 0])
        x[:] = -20
        x[:, 2] = 0
        self.assertEqual(decoder(x), [])

    def test_acoustic_beam_matches_enumerated_ctc_sequence_probability(self):
        decoder = PhoneDecoder(["A", "|", "_"], "ctc_logadd", beam_size=100)
        rng = np.random.default_rng(71)
        for _ in range(12):
            probabilities = rng.dirichlet([1, 1, 1], size=3).astype(np.float32)
            totals = {}
            for path in itertools.product(range(3), repeat=3):
                collapsed = tuple(token for j, token in enumerate(path)
                                  if (j == 0 or token != path[j - 1]) and token != 2)
                mass = float(np.prod([probabilities[t, token] for t, token in enumerate(path)]))
                totals[collapsed] = totals.get(collapsed, 0) + mass
            self.assertEqual(tuple(decoder(np.log(probabilities))), max(totals, key=totals.get))

    def test_default_augmentation_is_length_preserving_and_seeded(self):
        x = torch.randn(64, 8)
        torch.testing.assert_close(augment_raw_emg(x, torch.Generator(), 0), x, rtol=0, atol=0)
        a = augment_raw_emg(x, torch.Generator().manual_seed(42), 7, (.7, 1.4))
        b = augment_raw_emg(x, torch.Generator().manual_seed(42), 7, (.7, 1.4))
        self.assertEqual(a.shape, x.shape)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(a).all())
        self.assertLessEqual(float(a.abs().max()), 50)
        self.assertFalse(torch.equal(x, a))

    def test_augmentation_rng_does_not_change_dropout_rng(self):
        x = torch.ones(32, 8)
        torch.manual_seed(12)
        before = torch.get_rng_state().clone()
        augment_raw_emg(x, torch.Generator().manual_seed(8), 7, (.7, 1.4))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_prompt_group_partition_does_not_depend_on_whitespace_or_case(self):
        self.assertEqual(split_group("A  sentence", 42, .4), split_group("a sentence", 42, .4))


if __name__ == "__main__":
    unittest.main()
