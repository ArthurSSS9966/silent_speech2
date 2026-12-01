"""Delayed EMG-only approximation to the frozen offline training frontend.

This is NOT causal-v1 and does not make offline weights causally trained.
Committed cores use a fixed amount of future EMG, never audio or labels.
"""

from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np
from scipy import signal


OUTPUT_RATE = 689.06


def validate_raw(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        raise ValueError("Expected finite EMG with eight channels")
    return x


def training_filters(x: np.ndarray, source_rate: float = 1000.0,
                     zero_phase: bool = True) -> np.ndarray:
    """Match the original notch-then-highpass BA filters, without extra lowpass."""
    x = validate_raw(x)
    apply = signal.filtfilt if zero_phase else signal.lfilter
    for frequency in range(60, 421, 60):
        b, a = signal.iirnotch(frequency, 30, source_rate)
        x = apply(b, a, x, axis=0)
    b, a = signal.butter(3, 2, "highpass", fs=source_rate)
    return apply(b, a, x, axis=0)


def normalize(x: np.ndarray) -> np.ndarray:
    return (50 * np.tanh(x / 1000)).astype(np.float32)


class TrainingGridResampler:
    """Global linear grid with the training reader's strict excluded endpoint."""

    def __init__(self, source_rate: float = 1000.0, initial_crop: int = 8) -> None:
        if not np.isfinite(source_rate) or source_rate <= 0 or initial_crop < 0:
            raise ValueError("Invalid resampling contract")
        self.step = Fraction(str(source_rate)) / Fraction(str(OUTPUT_RATE))
        self.initial_crop = initial_crop
        self.reset()

    def reset(self) -> None:
        self.input_count = 0
        self.output_count = 0
        self.previous: np.ndarray | None = None

    def process(self, filtered: np.ndarray) -> np.ndarray:
        filtered = validate_raw(filtered)
        if not len(filtered):
            return np.empty((0, 8), dtype=np.float32)
        start = self.input_count
        self.input_count += len(filtered)
        if self.previous is not None:
            filtered = np.concatenate([self.previous[None], filtered])
            start -= 1
        numerator, denominator = self.step.numerator, self.step.denominator
        stop = ((self.input_count - 1) * denominator + numerator - 1) // numerator
        indices = np.arange(self.output_count, stop, dtype=np.int64)
        positions = indices * numerator / denominator - start
        xp = np.arange(len(filtered))
        output = np.stack([np.interp(positions, xp, c) for c in filtered.T], axis=1)
        self.output_count = stop
        self.previous = filtered[-1].copy()
        return normalize(output[indices >= self.initial_crop])


@dataclass(frozen=True)
class BufferedFrontendConfig:
    """Fixed before development evaluation; source samples at exactly 1000 Hz."""

    core_samples: int = 250
    left_samples: int = 2000
    right_samples: int = 2000
    initial_crop: int = 8

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid frontend parameter: {name}")
        if (not 32 <= self.core_samples <= 1000 or not 1000 <= self.left_samples <= 8000
                or not 500 <= self.right_samples <= 8000 or self.initial_crop != 8):
            raise ValueError("Unsupported buffered frontend geometry")

    @property
    def maximum_delay_seconds(self) -> float:
        # One interpolation source sample may be needed after a committed core.
        return (self.core_samples + self.right_samples + 1) / 1000

    def to_dict(self) -> dict:
        return {**asdict(self), "source_rate": 1000.0, "output_rate": OUTPUT_RATE,
                "name": "buffered-offline-v1", "audio_required": False,
                "maximum_frontend_delay_seconds": self.maximum_delay_seconds,
                "strictly_causal": False}


class BufferedOfflinePreprocessor:
    """Bounded overlapping filtfilt, fixed core commits and global resampling.

    A core is immutable after its right context arrives. At an explicit endpoint,
    flush uses only the actual remaining EMG; it never pads an audio-derived crop.
    No new packets are accepted after flush until reset. Filter history is bounded
    independently of recording duration. This approximates, not equals, filtfilt
    over an entire utterance because IIR filters have infinite impulse responses.
    """

    output_rate = OUTPUT_RATE

    def __init__(self, source_rate: float = 1000.0,
                 config: BufferedFrontendConfig | None = None) -> None:
        if source_rate != 1000.0:
            raise ValueError("The offline-compatible adapter currently requires 1000 Hz")
        self.config = config or BufferedFrontendConfig()
        self.reset()

    def reset(self) -> None:
        self.buffer = np.empty((0, 8), dtype=np.float64)
        self.buffer_start = 0
        self.input_count = 0
        self.committed = 0
        self.maximum_buffer_samples = 0
        self.closed = False
        self.resampler = TrainingGridResampler(initial_crop=self.config.initial_crop)

    def _commit(self, final: bool) -> list[np.ndarray]:
        result = []
        c = self.config
        while self.committed < self.input_count:
            end = min(self.committed + c.core_samples, self.input_count)
            stop = end + c.right_samples
            if not final and stop > self.input_count:
                break
            stop = min(stop, self.input_count)
            begin = max(0, self.committed - c.left_samples)
            window = self.buffer[begin - self.buffer_start:stop - self.buffer_start]
            if len(window) <= 12:
                if final:
                    raise ValueError("At least 13 raw samples are required for offline-compatible filtering")
                break
            filtered = training_filters(window)
            core = filtered[self.committed - begin:end - begin]
            result.append(self.resampler.process(core))
            self.committed = end
            keep = max(0, self.committed - c.left_samples)
            self.buffer = self.buffer[keep - self.buffer_start:].copy()
            self.buffer_start = keep
        return result

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.closed:
            raise ValueError("Reset the frontend after endpoint flush before accepting new packets")
        x = validate_raw(x)
        outputs = []
        # Bound storage even if an offline caller submits an entire recording.
        for start in range(0, len(x), self.config.core_samples):
            part = x[start:start + self.config.core_samples]
            self.buffer = np.concatenate([self.buffer, part])
            self.input_count += len(part)
            self.maximum_buffer_samples = max(self.maximum_buffer_samples, len(self.buffer))
            outputs.extend(self._commit(False))
        return np.concatenate(outputs) if outputs else np.empty((0, 8), dtype=np.float32)

    def flush(self) -> np.ndarray:
        if self.closed:
            return np.empty((0, 8), dtype=np.float32)
        outputs = self._commit(True)
        self.closed = True
        self.buffer = np.empty((0, 8), dtype=np.float64)
        return np.concatenate(outputs) if outputs else np.empty((0, 8), dtype=np.float32)

