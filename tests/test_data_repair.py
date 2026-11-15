"""Regression tests for corrected targets, bounded assets and split policies."""

from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from prepare_training import ctc_min_frames, exclude_shared_prompts, validate_targets
from safe_assets import read_index_mapping, read_tensor_example, load_normalizers
from train_mona_smoke import edit_distance, greedy_phones
from source_components import signal_components
from transformer import MultiHeadAttention
from validate_prepared import predict_frames
from prepared_data import verify_alignment
from qualify_speech_cache import classify_omission
from audit_training_data import sha256


class DataRepairTests(unittest.TestCase):
    def test_ctc_repeats_and_blank_are_checked(self):
        self.assertEqual(ctc_min_frames([1, 1, 2]), 4)
        validate_targets([1, 1, 2], 4, 40)
        for ids, frames in (([], 5), ([40], 5), ([1, 1], 2), ([-1], 5)):
            with self.assertRaises(ValueError):
                validate_targets(ids, frames, 40)

    def test_shared_prompts_are_not_independent(self):
        rows = [{"normalized_text": "same", "role": "train"},
                {"normalized_text": "same", "role": "test"},
                {"normalized_text": "different", "role": "dev"}]
        self.assertEqual(exclude_shared_prompts(rows), ["same"])
        self.assertEqual([x["role"] for x in rows], ["quarantine", "quarantine", "dev"])

    def test_safe_tensor_example_roundtrip(self):
        item = {"audio_features": torch.zeros(10, 80), "phonemes": torch.zeros(10, dtype=torch.long),
                "text": "hello", "text_int": torch.tensor([1, 2], dtype=torch.long)}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "item.pkl"
            path.write_bytes(pickle.dumps(item, protocol=5))
            loaded = read_tensor_example(path)
            self.assertEqual(loaded["text"], "hello")
            torch.testing.assert_close(loaded["audio_features"], item["audio_features"])

    def test_executable_payloads_are_rejected(self):
        class Evil:
            def __reduce__(self):
                return (eval, ("1 / 0",))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evil.pkl"
            path.write_bytes(pickle.dumps(Evil()))
            with self.assertRaises(pickle.UnpicklingError):
                read_tensor_example(path)
            with self.assertRaises(pickle.UnpicklingError):
                read_index_mapping(path)
            with self.assertRaises(pickle.UnpicklingError):
                load_normalizers(path)

    def test_noncontiguous_or_duplicate_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mapping.pkl"
            for mapping in ({1: 1}, {0: 2, 1: 2}, {0: -1}):
                path.write_bytes(pickle.dumps(mapping))
                with self.assertRaises(ValueError):
                    read_index_mapping(path)

    def test_normalizer_numeric_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stats.npz"
            np.savez(path, audio_mean=np.ones((1, 80)), audio_std=2.0,
                     emg_mean=np.ones((1, 112)), emg_std=np.ones((1, 112)))
            a, _ = load_normalizers(path)
            sample = np.full((3, 80), 7, dtype=np.float32)
            np.testing.assert_array_equal(a.inverse(a.normalize(sample)), sample)

    def test_missing_alignment_mask_is_not_known_silence(self):
        path = REPO.parent / "Dataset/emg_data/nonparallel_data/4-25_2"
        if not path.exists():
            self.skipTest("Local raw data required")
        parts = signal_components()["load_utterance"](
            str(path), 135, text_align_directory=str(REPO.parent / "Dataset/text_alignments"),
            use_neighbors=False, missing_alignment="mask")
        self.assertTrue((parts[4] == -1).all())
        with self.assertRaises(FileNotFoundError):
            signal_components()["load_utterance"](
                str(path), 135, text_align_directory=str(REPO.parent / "Dataset/text_alignments"),
                use_neighbors=False, missing_alignment="error")

    def test_greedy_ctc_collapse_and_error_count(self):
        logits = torch.full((6, 4), -10.0)
        logits[torch.arange(6), torch.tensor([1, 1, 3, 1, 2, 2])] = 0
        self.assertEqual(greedy_phones(logits, 3), [1, 1, 2])
        self.assertEqual(edit_distance([1, 2, 3], [1, 3]), 1)

    def test_padding_mask_blocks_padded_keys(self):
        torch.manual_seed(1)
        attention = MultiHeadAttention(16, 4, dropout=0).eval()
        short = torch.randn(7, 1, 16)
        padded = torch.cat([short, torch.randn(4, 1, 16) * 100])
        mask = torch.tensor([[False] * 7 + [True] * 4])
        torch.testing.assert_close(attention(short), attention(padded, key_padding_mask=mask)[:7],
                                   rtol=1e-5, atol=1e-5)

    def test_causal_mask_blocks_future_keys(self):
        torch.manual_seed(1)
        attention = MultiHeadAttention(16, 4, dropout=0).eval()
        x = torch.randn(9, 1, 16)
        changed = x.clone()
        changed[5:] += 100
        mask = torch.ones(9, 9, dtype=torch.bool).triu(1)
        torch.testing.assert_close(attention(x, attn_mask=mask)[:5],
                                   attention(changed, attn_mask=mask)[:5])

    def test_fully_masked_attention_fails_instead_of_nan(self):
        attention = MultiHeadAttention(16, 4, dropout=0).eval()
        with self.assertRaises(ValueError):
            attention(torch.randn(5, 1, 16), key_padding_mask=torch.ones(1, 5, dtype=torch.bool))

    def test_header_frame_prediction_matches_known_source_bundle(self):
        raw, frames = predict_frames(2808, 44760, 16000)
        self.assertEqual((raw, frames), (1920, 240))

    def test_alignment_hash_changes_and_new_supervision_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.TextGrid"
            verify_alignment(path, None)
            path.write_text("original")
            expected = {"sha256": sha256(path)}
            verify_alignment(path, expected)
            with self.assertRaises(ValueError):
                verify_alignment(path, None)
            path.write_text("changed")
            with self.assertRaises(ValueError):
                verify_alignment(path, expected)
            path.unlink()
            with self.assertRaises(ValueError):
                verify_alignment(path, expected)

    def test_missing_and_configured_omissions_do_not_read_audio(self):
        def forbidden():
            raise RuntimeError("Audio should not be read")
        self.assertEqual(classify_omission("1-2-3", 2, {2}, [], forbidden)["reason"],
                         "configured_chapter_exclusion")
        self.assertEqual(classify_omission("1-2-3", 2, set(), [], forbidden)["reason"],
                         "missing_alignment")

    def test_existing_alignment_failure_is_recorded_not_filled(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "1/2/1-2-3.TextGrid"
            path.parent.mkdir(parents=True)
            path.write_text("placeholder")
            def fail(*args, **kwargs):
                raise AssertionError("alignment too short")
            with patch("qualify_speech_cache.sf.info", return_value=SimpleNamespace(
                    frames=16000, samplerate=16000, channels=1)), patch(
                    "qualify_speech_cache.signal_components", return_value={"read_phonemes": fail}):
                result = classify_omission("1-2-3", 2, set(), [root], lambda: b"test")
            self.assertEqual(result["reason"], "alignment_loader_failure")
            self.assertEqual(result["audio_feature_frames"], 86)
            self.assertEqual(result["error_type"], "AssertionError")

    def test_unexplained_omission_remains_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "1/2/1-2-3.TextGrid"
            path.parent.mkdir(parents=True)
            path.write_text("placeholder")
            with patch("qualify_speech_cache.sf.info", return_value=SimpleNamespace(
                    frames=16000, samplerate=16000, channels=1)), patch(
                    "qualify_speech_cache.signal_components", return_value={"read_phonemes": lambda *a, **k: None}):
                result = classify_omission("1-2-3", 2, set(), [root], lambda: b"test")
            self.assertEqual(result["reason"], "unexplained_legacy_cache_omission")


if __name__ == "__main__":
    unittest.main()
