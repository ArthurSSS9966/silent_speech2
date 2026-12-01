"""Safety, metric and export parity checks without training or held-out data."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_cpu import MONACPU
from mona_runtime.paper_diagnostics import (bounded_forward, cohort_summaries, score_row,
                                          same_lineage, standalone_config, summary, taxonomy,
                                          validate_cohort, word_interval)
from mona_runtime.paper_recipe import build_original_model


class Codec:
    def clean_text(self, text):
        return text.lower()


class FrameModel(torch.nn.Module):
    def forward(self, x):
        return x[:, ::8, :2]


class PaperDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def make_row(self, comparable=True, hypothesis="a c"):
        entry = dict(id="dev-1", role="dev", comparable=comparable, reference=[0, 1],
                     text="A B", raw_samples=64)
        logits = np.log(np.array([[.8, .1, .1], [.1, .1, .8], [.1, .8, .1]], dtype=np.float32))
        return score_row(entry, logits, hypothesis, Codec(), ["A", "B", "_"], {"a", "b"}, {"a", "c"})

    def test_word_and_phone_metrics_are_separate(self):
        row = self.make_row()
        result = summary([row])
        self.assertEqual(result["per"], 0)
        self.assertEqual(result["wer"], .5)
        self.assertEqual(row["word_operations"][-1], ("substitution", "b", "c"))
        self.assertEqual(row["lm_oov"], ["b"])
        self.assertEqual(result["word_substitutions"], 1)

    def test_integer_class_keys_survive_json_lineage_comparison(self):
        checkpoint = dict(train_counts={0: 752, 1: 5469}, source_sha256={"a": "abc"})
        serialized = json.loads(json.dumps(checkpoint))
        self.assertTrue(same_lineage(checkpoint, serialized))
        serialized["source_sha256"]["a"] = "changed"
        self.assertFalse(same_lineage(checkpoint, serialized))

    def test_extra_development_is_not_silently_mixed_into_comparison(self):
        good = self.make_row(hypothesis="a b")
        extra = self.make_row(False, "")
        report = cohort_summaries([good, extra])
        self.assertEqual(report["comparable175"]["wer"], 0)
        self.assertEqual(report["additional30"]["wer"], 1)
        self.assertEqual(report["all_development"]["wer"], .5)
        self.assertEqual(report["additional30"]["empty_transcripts"], 1)

    def test_only_unique_development_and_disjoint_original_slices_allowed(self):
        rows = [dict(id="a", role="dev"), dict(id="b", role="dev"), dict(id="c", role="dev")]
        lineage = dict(calibration_ids=["a"], confirmation_ids=["b"])
        self.assertEqual(validate_cohort(rows, lineage), {"a", "b"})
        for invalid in ([dict(id="a", role="test"), rows[1]], rows + [rows[0]], rows[1:]):
            with self.assertRaises(ValueError):
                validate_cohort(invalid, lineage)
        with self.assertRaises(ValueError):
            validate_cohort(rows, dict(calibration_ids=["a"], confirmation_ids=["a"]))

    def test_invalid_or_nonfinite_emissions_fail(self):
        entry = dict(reference=[0], text="a")
        for array in (np.empty((0, 3)), np.full((2, 3), np.nan), np.ones((2, 4))):
            with self.assertRaises(ValueError):
                score_row(entry, array, "", Codec(), ["A", "B", "_"], set(), set())

    def test_taxonomy_is_word_based_not_phone_based(self):
        result = taxonomy([self.make_row()], ["A", "B", "_"])
        self.assertEqual(result["top_phone_errors"], [])
        self.assertEqual(result["top_word_errors"][0]["reference"], "b")

    def test_bootstrap_preserves_reference_denominators_and_id_pairing(self):
        baseline = [dict(id="a", words=10, word_edits=5), dict(id="b", words=5, word_edits=3)]
        candidate = [dict(id="a", words=10, word_edits=3), dict(id="b", words=5, word_edits=1)]
        interval = word_interval(baseline, candidate, 2, 200)
        self.assertLess(interval["candidate_minus_baseline_wer_95_interval"][1], 0)
        with self.assertRaises(ValueError):
            word_interval(baseline, candidate[::-1], 2)
        with self.assertRaises(ValueError):
            word_interval(baseline, [dict(candidate[0], words=11), candidate[1]], 2)

    def test_bounded_stitching_has_no_missing_or_repeated_frames(self):
        x = torch.arange(8 * 113 * 2).reshape(8 * 113, 2).float()
        expected = FrameModel()(x[None])[0]
        actual = bounded_forward(FrameModel(), x, core=13, left=7, right=3)
        torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            bounded_forward(FrameModel(), x[:-1])

    def test_standalone_unpadded_logits_match_original_architecture(self):
        recipe = json.loads(Path("configs/paper-reproduction-v1.json").read_text())
        recipe["model"] = dict(input_channels=8, d_model=16, num_heads=2, attn_layers=2, d_inner=32)
        torch.manual_seed(67)
        original = build_original_model(recipe).eval()
        standalone = MONACPU(standalone_config(recipe)).eval()
        standalone.load_state_dict(original.state_dict(), strict=True)
        for length in (128, 264, 632):
            x = torch.randn(1, length, 8)
            with torch.inference_mode():
                expected = original.emg_forward(x)[0]
                actual = standalone(x)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
