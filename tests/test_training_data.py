"""Small fixtures for Week 1 data checks; never import the training stack."""

import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from audit_training_data import audit_emg, compare_roots, load_split, transcript_status
from cache_contract import inspect_cache_mode, require_cache_mode
from runtime_paths import resolve_paths


class DataReadinessTests(unittest.TestCase):
    def test_non_speech_and_damaged_text_are_flagged(self):
        self.assertEqual(transcript_status("* * *"), "punctuation_or_placeholder_only")
        self.assertEqual(transcript_status("."), "punctuation_or_placeholder_only")
        self.assertEqual(transcript_status("\ufffdHello"), "replacement_character_requires_review")
        self.assertEqual(transcript_status("Hello, world!"), "text_present_unverified")

    def test_paths_do_not_depend_on_cwd(self):
        paths = resolve_paths(REPO, {})
        self.assertEqual(paths.repo, REPO)
        self.assertEqual(paths.split, REPO / "testset_largedev.json")
        self.assertEqual(paths.lm_dir, REPO)
        self.assertEqual(paths.cache_dir, REPO / "scratch")

    def test_overrides_and_legacy_data_dir(self):
        paths = resolve_paths(REPO, {"DATA_DIR": "legacy", "MONA_EMG_ROOT": "emg",
                                     "MONA_SPLIT_FILE": "custom.json"})
        self.assertEqual(paths.emg_root, REPO / "emg")
        self.assertEqual(paths.librispeech_root, REPO / "legacy")
        self.assertEqual(paths.split, REPO / "custom.json")

    def test_mode_guard_rejects_character_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "instance.pkl"
            path.write_bytes(pickle.dumps({"text_transform": {"togglePhones": False}}))
            self.assertIs(inspect_cache_mode(path)["togglePhones"], False)
            with self.assertRaisesRegex(ValueError, "label-mode mismatch"):
                require_cache_mode(path, True)
            require_cache_mode(path, False)

    def test_unknown_and_malformed_modes_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "instance.pkl"
            for payload in (b"broken", pickle.dumps({"name": "togglePhones", "value": 1})):
                path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    require_cache_mode(path, True)

    def test_large_cache_mode_scan_is_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "large.pkl"
            path.write_bytes(pickle.dumps({"togglePhones": False, "data": b"x" * (9 * 1024 * 1024)}))
            evidence = inspect_cache_mode(path)
            self.assertTrue(evidence["prefix_only"])
            self.assertLessEqual(evidence["scanned_bytes"], 8 * 1024 * 1024)
            self.assertIs(evidence["togglePhones"], False)
            with self.assertRaises(ValueError):
                require_cache_mode(path, True)

    def test_pickle_reducer_is_never_executed(self):
        class Unsafe:
            def __reduce__(self):
                return (eval, ("1 / 0",))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "instance.pkl"
            path.write_bytes(pickle.dumps({"unsafe": Unsafe(), "togglePhones": True}))
            self.assertIs(inspect_cache_mode(path)["togglePhones"], True)

    def test_split_overlap_and_duplicates_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "split.json"
            for data in ({"dev": [["book", 1]], "test": [["book", 1]]},
                         {"dev": [["book", 1], ["book", 1]], "test": []}):
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_split(path)

    def test_manifest_keeps_pair_in_same_partition_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            split = root / "split.json"
            split.write_text(json.dumps({"dev": [["book", 1]], "test": []}), encoding="utf-8")
            for family in ("silent_parallel_data", "nonparallel_data", "voiced_parallel_data"):
                directory = root / "emg_data" / family / family
                directory.mkdir(parents=True)
                if family == "nonparallel_data":
                    continue
                (directory / "1_info.json").write_text(json.dumps({
                    "book": "book", "sentence_index": 1, "text": "hello", "chunks": [[10, 10, 0]]
                }), encoding="utf-8")
                np.save(directory / "1_emg.npy", np.zeros((10, 8), dtype=np.float64))
                (directory / "1_audio_clean.flac").write_bytes(b"header-only-test-fixture")
                alignment = root / "text_alignments" / family / f"{family}_1_audio.TextGrid"
                alignment.parent.mkdir(parents=True)
                alignment.write_text("fixture", encoding="utf-8")
            first = audit_emg(root, split, True)
            self.assertEqual(first["issues"], [])
            self.assertEqual({x["role"] for x in first["records"]}, {"dev"})
            self.assertEqual(len(first["records"][0]["voiced_candidates"]), 1)
            target = root / "emg_data/silent_parallel_data/silent_parallel_data/1_emg.npy"
            np.save(target, np.ones((10, 8), dtype=np.float64))
            second = audit_emg(root, split, True)
            self.assertEqual(len(compare_roots(first, second)["differing_records"]), 1)


if __name__ == "__main__":
    unittest.main()
