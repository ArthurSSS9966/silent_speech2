"""Exercise real local KenLM scoring and synthetic CTC emissions."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from flashlight.lib.text.dictionary import Dictionary

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from kenlm_adapter import PythonKenLM, make_decoder
from recover_mona_config import source_phone_tokens

MODULE_DIR = REPO / 'kenlm/build/lib.win-amd64-cpython-310'
LM_FILE = REPO / 'lm.binary'


@unittest.skipUnless(LM_FILE.exists() and MODULE_DIR.exists(), 'Local KenLM assets required')
class KenLMAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dictionary = Dictionary()
        for word in ['ARE', 'WE', 'FAR', 'FROM', 'SUNBURY', 'CAT', '<unk>']:
            cls.dictionary.add_entry(word)
        cls.lm = PythonKenLM(LM_FILE, cls.dictionary, MODULE_DIR)

    def test_sentence_score_matches_direct_kenlm(self):
        state = self.lm.start(False)
        total = 0
        for i in range(5):
            state, score = self.lm.score(state, i)
            total += score
        _, score = self.lm.finish(state)
        self.assertAlmostEqual(total + score, self.lm.model.score('are we far from sunbury'), places=5)

    def test_null_context_and_oov_match_direct_kenlm(self):
        state = self.lm.start(True)
        state, score = self.lm.score(state, 6)
        _, eos = self.lm.finish(state)
        self.assertAlmostEqual(score + eos, self.lm.model.score('<unk>', bos=False), places=5)

    def test_branch_and_repeated_transition(self):
        root = self.lm.start(False)
        _, cat_score = self.lm.score(root, 5)
        _, are_score = self.lm.score(root, 0)
        _, repeated = self.lm.score(root, 5)
        self.assertEqual(cat_score, repeated)
        self.assertAlmostEqual(are_score, self.lm.model.score('are', eos=False), places=5)

    def test_bad_index(self):
        with self.assertRaises(IndexError):
            self.lm.score(self.lm.start(False), -1)

    def test_preserve_case(self):
        self.lm.words[0] = 'ARE'
        try:
            _, score = self.lm.score(self.lm.start(False), 0)
            self.assertAlmostEqual(score, self.lm.model.score('ARE', eos=False), places=5)
        finally:
            self.lm.words[0] = 'are'

    def test_synthetic_word_and_repeated_decode(self):
        tokens = source_phone_tokens(REPO / 'data_utils.py')
        with tempfile.TemporaryDirectory() as directory:
            lexicon = Path(directory) / 'lexicon.txt'
            lexicon.write_text('CAT K AE T |\nDOG D AO G |\n', encoding='ascii')
            decoder, _ = make_decoder(lexicon, LM_FILE, tokens, MODULE_DIR, beam_size=4)
            sequence = ['|', 'K', '_', 'AE', '_', 'T', '_', '|', '_']
            emissions = torch.full((1, len(sequence), len(tokens)), -100.0)
            for frame, token in enumerate(sequence):
                emissions[0, frame, tokens.index(token)] = 0
            for _ in range(2):
                result = decoder(emissions)
                self.assertEqual(result[0][0].words, ['CAT'])


if __name__ == '__main__':
    unittest.main()
