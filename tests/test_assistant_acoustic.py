"""Clock alignment controls; neither test opens an audio device."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from assistant_ab_acoustic import RATE, match


class AcousticControls(unittest.TestCase):
    def test_known_delay_with_background_noise(self) -> None:
        rng = np.random.default_rng(11)
        first = 127
        ref = rng.normal(0, .1, RATE*2)
        ref[:first] = 0
        mic = rng.normal(0, .002, RATE*3)
        digital = .10
        delay = .14
        origin = round((digital+delay)*RATE)-first
        mic[origin:origin+len(ref)] += .12*ref
        result = match(ref, mic, first, 100., 100.+digital)
        self.assertTrue(result["valid"])
        self.assertAlmostEqual(result["lag_after_dac_s"], delay, places=3)

    def test_unrelated_input_is_not_acoustic_onset(self) -> None:
        rng = np.random.default_rng(58)
        result = match(rng.normal(size=RATE*2), rng.normal(size=RATE*3), 0, 100., 100.1)
        self.assertFalse(result["valid"])
        self.assertIsNone(result["lag_after_dac_s"])

    def test_one_syllable_does_not_count_as_two_landmarks(self) -> None:
        result = match(np.ones(RATE//4), np.ones(RATE), 0, 0, .05)
        self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()
