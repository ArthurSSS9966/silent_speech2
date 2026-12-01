"""Likelihood masking and candidate batching tests, with no pretrained weights."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mona_runtime.local_lm_scoring import score_sentences, sequence_log_likelihood


class Tokenizer:
    bos_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [int(word) for word in text.split()]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(16, dtype=torch.float).reshape(4, 4))

    def forward(self, input_ids, attention_mask, use_cache):
        return SimpleNamespace(logits=self.table[input_ids])


class LocalLMTests(unittest.TestCase):
    def test_padding_excluded_but_first_token_and_eos_included(self):
        ids = torch.tensor([[0, 1, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 0]])
        logits = torch.zeros((1, 4, 4))
        score = sequence_log_likelihood(logits, ids, mask)
        self.assertAlmostEqual(score.item(), -2 * torch.log(torch.tensor(4.)).item())

    def test_batch_and_singleton_scores_and_original_order_match(self):
        model = Model().eval()
        texts = ["1 2 3", "1", "2 3", ""]
        self.assertEqual(score_sentences(model, Tokenizer(), texts, 1),
                         score_sentences(model, Tokenizer(), texts, 4))

    def test_long_sentences_fail_instead_of_truncating(self):
        with self.assertRaises(ValueError):
            score_sentences(Model().eval(), Tokenizer(), ["1 2 3"], max_tokens=4)

    def test_training_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            score_sentences(Model(), Tokenizer(), ["1"])

    def test_invalid_logits_fail(self):
        with self.assertRaises(ValueError):
            sequence_log_likelihood(torch.full((1, 3, 4), float("nan")),
                                    torch.zeros((1, 3), dtype=torch.long), torch.ones((1, 3)))


if __name__ == "__main__":
    unittest.main()
