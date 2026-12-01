"""Exercise the actual native decoder with a word beyond the six-label limit."""

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from flashlight.lib.text.dictionary import create_word_dict, load_words
from torchaudio.models.decoder import CTCDecoderLM, CTCDecoderLMState, ctc_decoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.complete_lexicon import complete_decoder


class FavorWord(CTCDecoderLM):
    def __init__(self, wanted):
        super().__init__()
        self.wanted = wanted

    def start(self, start_with_nothing):
        return CTCDecoderLMState()

    def score(self, state, usr_token_idx):
        # Exact-score tie order is unspecified in the native beam; use a unique LM score.
        score = 10.0 if usr_token_idx == self.wanted else -float(usr_token_idx + 1)
        return state.child(usr_token_idx), score

    def finish(self, state):
        return state, 0.0


class CompleteLexiconTests(unittest.TestCase):
    def fixture(self, path, count):
        path.write_text("".join(f"WORD{i} A\n" for i in range(count)))
        lexicon = load_words(str(path))
        # Match the installed loader's actual insertion order, not file order.
        last_word = [word for word, spellings in lexicon.items() if spellings][-1]
        words = create_word_dict(lexicon)
        lm = FavorWord(words.get_index(last_word))
        control = ctc_decoder(str(path), ["_", "|", "A"], lm=lm,
                              blank_token="_", sil_token="|", beam_size=150, lm_weight=2)
        emissions = torch.full((1, 5, 3), -100.0)
        for i, token in enumerate([1, 2, 0, 1, 0]):
            emissions[0, i, token] = 0
        return control, emissions, last_word

    def test_eighth_homophone_becomes_decodable_without_mutating_control(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lexicon.txt"
            control, emissions, wanted = self.fixture(path, 8)
            before = control(emissions)[0][0].words
            candidate, audit = complete_decoder(control, path)
            self.assertNotIn(wanted, before)
            self.assertEqual(candidate(emissions)[0][0].words, [wanted])
            self.assertEqual(control(emissions)[0][0].words, before)
            self.assertEqual(audit["restored_pronunciation_labels"], 2)
            self.assertEqual(len(audit["unreachable_words_under_cap"]), 2)
            self.assertFalse(audit["vocabulary_added"])

    def test_under_capacity_has_identical_output_and_score(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lexicon.txt"
            control, emissions, wanted = self.fixture(path, 4)
            candidate, audit = complete_decoder(control, path)
            a, b = control(emissions)[0][0], candidate(emissions)[0][0]
            self.assertEqual(a.words, b.words)
            self.assertEqual(a.score, b.score)
            self.assertEqual(audit["restored_pronunciation_labels"], 0)
            self.assertEqual(b.words, [wanted])


if __name__ == "__main__":
    unittest.main()
