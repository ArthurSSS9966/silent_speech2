"""Boundary estimate is bounded, packet-invariant and never emitted as raw data."""

import unittest

import numpy as np

from mona_runtime.frontend import TrainingGridResampler
from mona_runtime.predictive_frontend import PredictiveConfig, PredictivePreprocessor, preprocess_predictive


class PredictiveFrontendTests(unittest.TestCase):
    def test_chunk_and_output_lattice_invariance(self) -> None:
        x = np.random.default_rng(11).normal(0, 20, (4107, 8))
        expected = preprocess_predictive(x, packet=4107)
        np.testing.assert_array_equal(preprocess_predictive(x, packet=17), expected)
        frontend = PredictivePreprocessor()
        output = np.concatenate([frontend.process(x), frontend.flush()])
        grid = TrainingGridResampler().process(np.zeros_like(x))
        self.assertEqual(len(output), len(grid))
        self.assertLessEqual(frontend.maximum_buffer_samples, 2300)
        self.assertEqual(len(frontend.flush()), 0)

    def test_explicit_real_and_synthetic_future(self) -> None:
        config = PredictiveConfig()
        self.assertEqual(config.maximum_delay_seconds, .251)
        self.assertEqual(config.to_dict()["synthetic_extension_samples"], 2000)
        self.assertFalse(config.to_dict()["strictly_causal"])
        with self.assertRaises(ValueError):
            PredictiveConfig(right_samples=300)

    def test_reset(self) -> None:
        x = np.ones((500, 8))
        frontend = PredictivePreprocessor()
        y = np.concatenate([frontend.process(x), frontend.flush()])
        frontend.reset()
        np.testing.assert_array_equal(np.concatenate([frontend.process(x), frontend.flush()]), y)


if __name__ == "__main__":
    unittest.main()
