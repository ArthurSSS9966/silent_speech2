"""Reference leakage, deterministic selection and corpus WER regression checks."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.nbest_diagnostics import (oracle_row, score_words, select_candidate,
                                          select_trial, summarize_words,
                                          unique_candidates, word_distances)


class NBestTests(unittest.TestCase):
    def test_duplicate_paths_do_not_multiply_text_probability(self):
        rows = unique_candidates([dict(text="a", score=1), dict(text="b", score=2),
                                  dict(text="a", score=3), dict(text="a", score=3)])
        self.assertEqual(rows, [dict(text="a", score=3), dict(text="b", score=2)])

    def test_mbr_can_select_consensus_without_reference(self):
        rows = [dict(text="totally different phrase", score=0),
                dict(text="we go home", score=-.1), dict(text="we go", score=-.2),
                dict(text="we go home now", score=-.3)]
        self.assertEqual(select_candidate(rows, "top1"), 0)
        self.assertEqual(select_candidate(rows, "mbr", 1), 1)

    def test_temperature_is_stable_for_large_negative_scores(self):
        rows = [dict(text="a", score=-10000), dict(text="b", score=-10010)]
        self.assertEqual(select_candidate(rows, "mbr", .01), 0)

    def test_distances_are_word_level_not_character_level(self):
        distances = word_distances([dict(text="a longword"), dict(text="a b"), dict(text="")])
        np.testing.assert_array_equal(distances, [[0, 1, 2], [1, 0, 2], [2, 2, 0]])

    def test_empty_prediction_counts_deletions(self):
        row = score_words(dict(id="a", split="calibration", reference_text="we go home"), "")
        self.assertEqual(row["word_edits"], 3)
        self.assertEqual(summarize_words([row])["wer"], 1)

    def test_corpus_wer_uses_total_words_not_mean_utterance_wer(self):
        a = score_words(dict(id="a", split="calibration", reference_text="a b c d"), "a b c")
        b = score_words(dict(id="b", split="calibration", reference_text="a"), "x")
        self.assertEqual(summarize_words([a, b])["wer"], 2 / 5)

    def test_oracle_is_a_separate_reference_aware_diagnostic(self):
        record = dict(id="a", split="confirmation", reference_text="we go home")
        rows = [dict(text="we go", score=1), dict(text="we go home", score=0)]
        self.assertEqual(select_candidate(rows, "top1"), 0)
        self.assertEqual(oracle_row(record, rows)["word_edits"], 0)

    def test_confirmation_cannot_select_parameters(self):
        trial = dict(selection_split="confirmation", metrics=dict(wer=0), beam=150,
                     method="top1", temperature=1)
        with self.assertRaises(ValueError):
            select_trial([trial])

    def test_ties_prefer_frozen_decoder(self):
        base = dict(selection_split="calibration", metrics=dict(wer=.3), beam=150,
                    method="top1", temperature=1)
        candidates = [dict(base, method="mbr"), dict(base, beam=5000), base]
        self.assertEqual(select_trial(candidates), base)

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            unique_candidates([])
        with self.assertRaises(ValueError):
            unique_candidates([dict(text="a", score=float("nan"))])
        for temperature in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                select_candidate([dict(text="a", score=0)], "mbr", temperature)
        with self.assertRaises(ValueError):
            select_candidate([dict(text="a", score=0)], "mbr", distances=np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main()
