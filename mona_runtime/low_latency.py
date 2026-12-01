"""Opt-in latency experiments; the validated buffered-offline-v1 is unchanged."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from flashlight.lib.text.dictionary import create_word_dict, load_words
from torchaudio.models.decoder import ctc_decoder

from kenlm_adapter import PythonKenLM
from mona_runtime.frontend import BufferedFrontendConfig, BufferedOfflinePreprocessor


@dataclass(frozen=True)
class ShortBufferConfig(BufferedFrontendConfig):
    core_samples: int = 50
    left_samples: int = 2000
    right_samples: int = 100
    initial_crop: int = 8

    def __post_init__(self) -> None:
        if (type(self.core_samples) is not int or self.core_samples != 50
                or type(self.left_samples) is not int or self.left_samples != 2000
                or type(self.right_samples) is not int or self.right_samples not in (100, 200, 300, 400)
                or self.initial_crop != 8):
            raise ValueError("Only preregistered short-buffer geometries are supported")

    def to_dict(self) -> dict:
        return {**super().to_dict(), "name": "buffered-short-v1"}


class MemoizedKenLM(PythonKenLM):
    """Exact repeated transition reuse within one Flashlight decoding call.

    Prefix acoustic logits can revise previous frames; this cache never assumes
    that different prefix decodes share acoustic/beam state. It resets at start.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.transitions: dict[Any, tuple[Any, float]] = {}
        self.hits = 0
        self.misses = 0

    def start(self, start_with_nothing: bool) -> Any:
        self.transitions.clear()
        self.hits = self.misses = 0
        return super().start(start_with_nothing)

    def _advance(self, state: Any, index: int, word: str) -> tuple[Any, float]:
        key = (state, index)
        cached = self.transitions.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        result = super()._advance(state, index, word)
        if len(self.transitions) < 65536:
            self.transitions[key] = result
        return result


def fast_decoder(tokens: list[str], beam: int) -> tuple[Any, MemoizedKenLM]:
    words = create_word_dict(load_words("cmudict.txt"))
    lm = MemoizedKenLM(Path("lm.binary"), words, Path("kenlm/build/lib.win-amd64-cpython-310"), "lower")
    decoder = ctc_decoder(lexicon="cmudict.txt", tokens=tokens, lm=lm, blank_token="_", sil_token="|",
                          nbest=1, lm_weight=2, word_score=0, beam_size=beam)
    if any(decoder.word_dict.get_entry(i) != words.get_entry(i) for i in range(words.index_size())):
        raise ValueError("Decoder/LM word indices differ")
    return decoder, lm


def preprocess(raw: np.ndarray, config: ShortBufferConfig, packet: int = 100) -> np.ndarray:
    frontend = BufferedOfflinePreprocessor(config=config)
    pieces = [frontend.process(raw[i:i + packet]) for i in range(0, len(raw), packet)]
    pieces.append(frontend.flush())
    value = np.concatenate(pieces)
    return np.ascontiguousarray(value[:len(value) // 8 * 8])


def acoustic(model: torch.nn.Module, x: np.ndarray, device: str = "cuda",
             bf16: bool = True) -> tuple[np.ndarray, float]:
    """Recompute the received prefix only, on the original stride-aligned lattice."""
    from contextlib import nullcontext

    n = len(x) // 8 * 8
    if n < 8:
        raise ValueError("A complete model frame is required")
    value = torch.from_numpy(np.ascontiguousarray(x[:n], dtype=np.float32)).to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    before = time.perf_counter()
    context = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" and bf16 else nullcontext()
    with torch.inference_mode(), context:
        emissions = model(value[None])[0].float().cpu().contiguous().numpy()
    return emissions, time.perf_counter() - before
