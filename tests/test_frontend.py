"""Signal-only contracts for the delayed offline-compatible adapter."""

import unittest

import numpy as np
from scipy import signal

from mona_runtime.frontend import (BufferedFrontendConfig, BufferedOfflinePreprocessor,
                                   TrainingGridResampler, normalize, training_filters)
from mona_runtime.stream import CausalPreprocessor


class FrontendTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(10)
        t = np.arange(9000) / 1000
        self.x = (rng.normal(0, 50, (9000, 8)) +
                  (200 * np.sin(2 * np.pi * .3 * t))[:, None])

    def run_chunks(self, size: int) -> tuple[np.ndarray, BufferedOfflinePreprocessor]:
        frontend = BufferedOfflinePreprocessor()
        pieces = [frontend.process(self.x[i:i + size]) for i in range(0, len(self.x), size)]
        pieces.append(frontend.flush())
        return np.concatenate(pieces), frontend

    def test_grid_matches_training_interpolation_and_crop(self) -> None:
        times = np.arange(len(self.x)) / 1000
        target = np.arange(0, times[-1], 1 / 689.06)
        expected = normalize(np.stack([np.interp(target, times, c) for c in self.x.T], axis=1))[8:]
        sampler = TrainingGridResampler()
        got = np.concatenate([sampler.process(self.x[i:i + 17])
                              for i in range(0, len(self.x), 17)])
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_strict_endpoint(self) -> None:
        sampler = TrainingGridResampler(source_rate=689.06, initial_crop=0)
        got = sampler.process(self.x[:20])
        self.assertEqual(len(got), 19)
        self.assertEqual(len(sampler.process(self.x[20:21])), 1)

    def test_chunk_invariance_and_storage_bound(self) -> None:
        expected, _ = self.run_chunks(9000)
        for size in (1, 73, 500):
            got, frontend = self.run_chunks(size)
            np.testing.assert_array_equal(got, expected)
            c = frontend.config
            self.assertLessEqual(frontend.maximum_buffer_samples,
                                 c.left_samples + c.right_samples + 2 * c.core_samples)
            self.assertEqual(len(frontend.buffer), 0)

    def test_commits_are_immutable_and_have_declared_delay(self) -> None:
        a, b = BufferedOfflinePreprocessor(), BufferedOfflinePreprocessor()
        shared = self.x[:3000]
        committed = a.process(shared)
        np.testing.assert_array_equal(committed, b.process(shared))
        changed = self.x[3000:].copy() * -5
        a.process(self.x[3000:])
        b.process(changed)
        self.assertGreater(len(committed), 0)
        self.assertEqual(a.config.maximum_delay_seconds, 2.251)

    def test_reset_and_flush(self) -> None:
        y, frontend = self.run_chunks(100)
        self.assertEqual(len(frontend.flush()), 0)
        with self.assertRaises(ValueError):
            frontend.process(self.x[:100])
        frontend.reset()
        got = np.concatenate([frontend.process(self.x), frontend.flush()])
        np.testing.assert_array_equal(got, y)

    def test_offline_numeric_approximation(self) -> None:
        y, _ = self.run_chunks(100)
        sampler = TrainingGridResampler()
        reference = sampler.process(training_filters(self.x))
        self.assertEqual(y.shape, reference.shape)
        self.assertLess(float(np.sqrt(np.mean((y - reference) ** 2))), .003)

    def test_forward_filter_order_and_sos_are_not_a_material_confound(self) -> None:
        existing = CausalPreprocessor()
        # Its final three sections are solely the extra sixth-order lowpass.
        without_lowpass = signal.sosfilt(existing.sos[:-3], self.x, axis=0)
        original_order = training_filters(self.x, zero_phase=False)
        np.testing.assert_allclose(normalize(without_lowpass), normalize(original_order),
                                   rtol=1e-6, atol=1e-6)

    def test_reject_invalid_and_short_inputs(self) -> None:
        with self.assertRaises(ValueError):
            BufferedOfflinePreprocessor(800)
        with self.assertRaises(ValueError):
            BufferedFrontendConfig(initial_crop=0)
        frontend = BufferedOfflinePreprocessor()
        with self.assertRaises(ValueError):
            frontend.process(np.full((20, 8), np.nan))
        frontend.process(self.x[:5])
        with self.assertRaises(ValueError):
            frontend.flush()


if __name__ == "__main__":
    unittest.main()
