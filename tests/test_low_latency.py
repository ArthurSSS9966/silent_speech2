"""Latency adapter invariants without model training or final-test data."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mona_runtime.frontend import BufferedFrontendConfig
from mona_runtime.low_latency import MemoizedKenLM, ShortBufferConfig, acoustic, preprocess


class Context:
    def __init__(self) -> None:
        self.value = 0


class FakeLanguageModel:
    def __init__(self) -> None:
        self.calls = 0

    def BeginSentenceWrite(self, state: Context) -> None:
        state.value = 1

    def NullContextWrite(self, state: Context) -> None:
        state.value = 0

    def BaseScore(self, parent: Context, word: str, child: Context) -> float:
        self.calls += 1
        child.value = parent.value + len(word)
        return -float(child.value)


def fake_initialization(lm: MemoizedKenLM, *args: object, **kwargs: object) -> None:
    from torchaudio.models.decoder import CTCDecoderLM
    CTCDecoderLM.__init__(lm)
    lm.mapping = {}
    lm.model = FakeLanguageModel()
    lm.kenlm = SimpleNamespace(State=Context)
    lm.words = ["one", "two"]


class LowLatencyTests(unittest.TestCase):
    def test_old_geometry_is_unchanged(self) -> None:
        old = BufferedFrontendConfig()
        self.assertEqual(old.maximum_delay_seconds, 2.251)
        self.assertEqual(old.to_dict()["name"], "buffered-offline-v1")

    def test_registered_geometries_and_validation(self) -> None:
        for right in (100, 200, 300, 400):
            config = ShortBufferConfig(right_samples=right)
            self.assertLess(config.maximum_delay_seconds, .5)
            self.assertEqual(config.to_dict()["name"], "buffered-short-v1")
        with self.assertRaises(ValueError):
            ShortBufferConfig(right_samples=150)

    def test_short_chunk_invariance(self) -> None:
        x = np.random.default_rng(4).normal(0, 20, (4107, 8))
        for right in (100, 200, 300, 400):
            config = ShortBufferConfig(right_samples=right)
            np.testing.assert_array_equal(preprocess(x, config, 4107), preprocess(x, config, 17))

    def test_memoized_transition_is_exact_and_resets_between_decodes(self) -> None:
        with patch("kenlm_adapter.PythonKenLM.__init__", fake_initialization):
            lm = MemoizedKenLM()
            state = lm.start(False)
            a = lm.score(state, 0)
            b = lm.score(state, 0)
            self.assertEqual(a, b)
            self.assertEqual((lm.hits, lm.misses, lm.model.calls), (1, 1, 1))
            lm.finish(a[0])
            lm.finish(a[0])
            self.assertEqual(lm.model.calls, 2)
            state = lm.start(True)
            self.assertEqual((lm.hits, lm.misses, len(lm.transitions)), (0, 0, 0))
            self.assertEqual(lm.score(state, 0)[1], -3)

    def test_dynamic_inference_only_uses_complete_received_stride(self) -> None:
        class TinyModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.received = x.clone()
                return x[:, ::8, :]
        model = TinyModel().eval()
        x = np.arange(67 * 8, dtype=np.float32).reshape(67, 8)
        logits, seconds = acoustic(model, x, "cpu")
        self.assertEqual(model.received.shape, (1, 64, 8))
        self.assertEqual(logits.shape, (8, 8))
        self.assertGreaterEqual(seconds, 0)


if __name__ == "__main__":
    unittest.main()
