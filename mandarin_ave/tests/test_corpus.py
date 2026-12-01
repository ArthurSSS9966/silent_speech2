"""Tests for pinyin units and the sentence hold-out. No recordings are needed."""

import os
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mandarin_ave.corpus import (  # noqa: E402
    Sentence, choose_heldout_sentences, heldout_report, load_sentences, split_syllable,
    unit_inventory,
)

# Real-corpus checks are opt-in; a source-only test run never discovers local data.
TABLE = Path(os.environ["AVE_SENTENCE_TABLE"]) if os.environ.get("AVE_SENTENCE_TABLE") else None


class SplitSyllableTest(unittest.TestCase):
    def test_initial_and_final(self) -> None:
        self.assertEqual(split_syllable("zhuan"), ("zh", "uan"))
        self.assertEqual(split_syllable("wo"), ("w", "o"))

    def test_zero_initial(self) -> None:
        self.assertEqual(split_syllable("e"), ("e",))
        self.assertEqual(split_syllable("an"), ("an",))

    def test_front_vowel_after_palatals(self) -> None:
        self.assertEqual(split_syllable("xue"), ("x", "ve"))
        self.assertEqual(split_syllable("yuan"), ("y", "van"))
        self.assertEqual(split_syllable("lu"), ("l", "u"))

    def test_apical_vowels_are_distinct(self) -> None:
        self.assertEqual(split_syllable("si"), ("s", "ii"))
        self.assertEqual(split_syllable("shi"), ("sh", "iii"))
        self.assertEqual(split_syllable("xi"), ("x", "i"))


def toy_sentences() -> list[Sentence]:
    """Twelve sentences over four syllables, so every unit is well supported."""
    syllables = ["ba", "ma", "di", "li"]
    out = []
    for i in range(12):
        pair = (syllables[i % 4], syllables[(i + 1 + i // 4) % 4], syllables[(i + 2) % 4])
        out.append(Sentence(i, "字字字", pair, (1, 2, 3)))
    return out


class HeldoutTest(unittest.TestCase):
    def test_is_deterministic_and_keeps_units_supported(self) -> None:
        sentences = toy_sentences()
        first = choose_heldout_sentences(sentences, count=3, min_train_support=2, seed=1)
        self.assertEqual(first, choose_heldout_sentences(sentences, count=3, min_train_support=2, seed=1))
        self.assertEqual(len(set(first)), 3)
        support = Counter(u for s in sentences if s.index not in first for u in set(s.units))
        for sentence in sentences:
            if sentence.index in first:
                self.assertTrue(all(support[u] >= 2 for u in sentence.units))

    def test_impossible_constraint_is_reported(self) -> None:
        with self.assertRaises(ValueError):
            choose_heldout_sentences(toy_sentences(), count=3, min_train_support=100)


@unittest.skipUnless(TABLE is not None, "Set AVE_SENTENCE_TABLE to opt into the real-corpus check")
class RealCorpusTest(unittest.TestCase):
    def test_table_and_default_split(self) -> None:
        sentences = load_sentences(TABLE)
        self.assertEqual(len(sentences), 100)
        self.assertEqual(sum(len(s.syllables) for s in sentences), 416)
        self.assertEqual(len(unit_inventory(sentences)), 59)
        heldout = choose_heldout_sentences(sentences)
        self.assertEqual(len(heldout), 20)
        report = heldout_report(sentences, heldout)
        self.assertGreater(report["syllable_pairs_unseen_in_training"], 0)


if __name__ == "__main__":
    unittest.main()
