"""Optional acoustic-only CTC decoding; defaults preserve historical greedy PER."""

import math
from typing import Literal

import numpy as np
import torch

from mona_runtime.error_analysis import greedy_ids


class PhoneDecoder:
    """Decode phonemes without a lexicon, language model or reference text."""

    def __init__(self, tokens: list[str], mode: Literal["greedy", "ctc_logadd"] = "greedy",
                 blank_penalty: float = 0.0, beam_size: int = 50) -> None:
        if (not tokens or tokens[-1] != "_" or len(set(tokens)) != len(tokens)
                or not math.isfinite(blank_penalty) or not 0 <= blank_penalty <= 5
                or not 1 <= beam_size <= 500 or mode not in {"greedy", "ctc_logadd"}):
            raise ValueError("Invalid acoustic CTC decoder configuration")
        self.blank = len(tokens) - 1
        self.blank_penalty = blank_penalty
        self.mode = mode
        self.tokens = tokens
        self.decoder = None
        if mode == "ctc_logadd":
            from torchaudio.models.decoder import ctc_decoder
            self.decoder = ctc_decoder(lexicon=None, tokens=tokens, lm=None,
                beam_size=beam_size, beam_threshold=50, log_add=True, lm_weight=0,
                # Lexicon-free decoding must not inject artificial boundary phones.
                blank_token="_", sil_token="_", sil_score=0)

    def __call__(self, log_probs: np.ndarray) -> list[int]:
        values = np.asarray(log_probs, dtype=np.float32)
        if (values.ndim != 2 or values.shape[1] != len(self.tokens)
                or not len(values) or not np.isfinite(values).all()):
            raise ValueError("Expected finite nonempty time-by-vocabulary log probabilities")
        if self.mode == "greedy":
            return greedy_ids(values, self.blank, self.blank_penalty)
        scores = torch.from_numpy(values.copy())
        scores[:, self.blank] -= self.blank_penalty
        scores = torch.log_softmax(scores, dim=-1).unsqueeze(0).contiguous()
        return self.decoder(scores)[0][0].tokens.tolist()
