"""Explicit acquisition contracts and chunk-invariant causal preprocessing."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class InputContract:
    sample_rate: float = 1000.0
    channels: tuple[str, ...] = tuple(f"emg_{i}" for i in range(8))
    units: str = "dataset_native"
    scale_to_training: float = 1.0
    mode: str = "replay"
    preprocessing: str = "causal-v1"
    device_qualified: bool = False
    max_packet_samples: int = 500

    def __post_init__(self) -> None:
        if (not np.isfinite(self.sample_rate) or not 500 <= self.sample_rate <= 8000
                or len(self.channels) != 8 or len(set(self.channels)) != 8
                or any(not x or len(x) > 64 for x in self.channels)
                or not self.units or not np.isfinite(self.scale_to_training)
                or self.scale_to_training <= 0 or not 1 <= self.max_packet_samples <= 2000):
            raise ValueError("Invalid EMG input contract")
        if self.mode not in {"replay", "prepared_replay", "live"}:
            raise ValueError("Unknown input mode")
        if self.preprocessing not in {"causal-v1", "prepared-v1"}:
            raise ValueError("Unknown preprocessing")
        if self.preprocessing == "prepared-v1" and (
                self.mode != "prepared_replay" or self.sample_rate != 689.06 or self.units != "prepared_normalized"):
            raise ValueError("Prepared input requires explicit 689.06Hz normalized diagnostic replay")
        if self.mode == "live" and (not self.device_qualified or self.units == "dataset_native"):
            raise ValueError("Live input requires a qualified device and explicit physical units")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PacketCursor:
    def __init__(self, contract: InputContract) -> None:
        self.contract = contract
        self.sequence = 0
        self.sample = 0
        self.origin: float | None = None

    def accept(self, packet: dict) -> np.ndarray:
        if packet.get("schema") != 1 or type(packet.get("seq")) is not int or type(packet.get("start")) is not int:
            raise ValueError("Packet schema/indices invalid")
        if packet["seq"] != self.sequence or packet["start"] != self.sample:
            raise ValueError("Duplicate, missing or out-of-order packet; reset required")
        x = np.asarray(packet.get("samples"), dtype=np.float64)
        if (x.ndim != 2 or x.shape[1] != 8 or not 0 < len(x) <= self.contract.max_packet_samples
                or not np.isfinite(x).all() or np.abs(x).max() > 1e9):
            raise ValueError("Expected bounded finite samples with eight channels")
        timestamp = float(packet.get("timestamp", float("nan")))
        if not np.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Invalid acquisition timestamp")
        origin = timestamp if self.origin is None else self.origin
        expected = origin + self.sample / self.contract.sample_rate
        if abs(timestamp - expected) > max(2 / self.contract.sample_rate, 0.002):
            raise ValueError("Timestamp disagrees with sample clock")
        self.origin = origin
        self.sequence += 1
        self.sample += len(x)
        return x * self.contract.scale_to_training


class CausalPreprocessor:
    """SOS state plus rational linear resampling; at most one source sample lookahead.

    Zero initial state is explicit. Chunk boundaries never reset the filters.
    Linear interpolation is not an anti-alias FIR claim. This is a separately
    trained frontend, not numerical equivalence to offline filtfilt preprocessing.
    """

    output_rate = 689.06

    def __init__(self, source_rate: float = 1000.0) -> None:
        if not np.isfinite(source_rate) or not 500 <= source_rate <= 8000:
            raise ValueError("Unsupported source rate")
        sections = [signal.butter(3, 2, "highpass", fs=source_rate, output="sos")]
        for frequency in range(60, 421, 60):
            if frequency < source_rate / 2:
                b, a = signal.iirnotch(frequency, 30, fs=source_rate)
                sections.append(signal.tf2sos(b, a))
        # Protect interpolation downsampling from high-frequency aliasing.
        cutoff = min(source_rate, self.output_rate) * 0.4
        sections.append(signal.butter(6, cutoff, "lowpass", fs=source_rate, output="sos"))
        self.sos = np.concatenate(sections)
        self.step = Fraction(str(source_rate)) / Fraction(str(self.output_rate))
        self.reset()

    def reset(self) -> None:
        self.zi = np.zeros((len(self.sos), 2, 8), dtype=np.float64)
        self.input_count = 0
        self.output_count = 0
        self.previous: np.ndarray | None = None

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
            raise ValueError("Invalid causal EMG array")
        if not len(x):
            return np.empty((0, 8), dtype=np.float32)
        filtered, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        start = self.input_count
        self.input_count += len(x)
        if self.previous is not None:
            filtered = np.concatenate([self.previous[None], filtered])
            start -= 1
        last = self.input_count - 1
        stop = last * self.step.denominator // self.step.numerator + 1
        indices = np.arange(self.output_count, stop, dtype=np.int64)
        positions = indices * self.step.numerator / self.step.denominator - start
        self.output_count = stop
        self.previous = filtered[-1].copy()
        xp = np.arange(len(filtered))
        out = np.stack([np.interp(positions, xp, channel) for channel in filtered.T], axis=1)
        return (50 * np.tanh(out / 1000)).astype(np.float32)


class TextCommitter:
    """Revision-aware bounded phrase state; only finalized phrases are speakable."""

    def __init__(self, session: str) -> None:
        self.session = session
        self.phrase = 0
        self.revision = 0
        self.previous = ""
        self.history: list[list[str]] = []

    def update(self, text: str, final: bool = False, reason: str = "manual") -> dict:
        words = text.strip().split()
        self.history = (self.history + [words])[-3:]
        stable = 0
        if len(self.history) == 3:
            for group in zip(*self.history):
                if len(set(group)) != 1:
                    break
                stable += 1
        self.revision += 1
        event = {"schema": 1, "type": "final" if final else "partial",
                 "session": self.session, "phrase_id": self.phrase, "revision": self.revision,
                 "text": " ".join(words), "stable_words": stable, "reason": reason,
                 "abstained": not words, "speakable": final and bool(words)}
        self.previous = event["text"]
        if final:
            self.phrase += 1
            self.revision = 0
            self.history.clear()
            self.previous = ""
        return event
