"""Fixed robust-mean boundary extension; no learned or reference-conditioned input."""

from dataclasses import dataclass

import numpy as np

from mona_runtime.frontend import BufferedOfflinePreprocessor, training_filters
from mona_runtime.low_latency import ShortBufferConfig


@dataclass(frozen=True)
class PredictiveConfig(ShortBufferConfig):
    right_samples: int = 200

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.right_samples != 200:
            raise ValueError("Only the single declared boundary-extension candidate is supported")

    def to_dict(self) -> dict:
        return {**super().to_dict(), "name": "buffered-extrapolated-v1",
                "synthetic_extension_samples": 2000, "boundary_median_samples": 200,
                "future_estimate": "constant channel median; not acquired EMG"}


class PredictivePreprocessor(BufferedOfflinePreprocessor):
    """Use a fixed median continuation to stabilize the backward IIR boundary.

    Real lookahead is still200ms. Synthetic continuation affects filter state only
    and is never emitted as model input. At the true endpoint no synthetic future
    is used, matching the original recording-end convention.
    """

    def __init__(self, source_rate: float = 1000.0, config: PredictiveConfig | None = None) -> None:
        super().__init__(source_rate, config or PredictiveConfig())

    def _commit(self, final: bool) -> list[np.ndarray]:
        outputs = []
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
                    raise ValueError("At least13raw samples required")
                break
            if stop < self.input_count or not final:
                boundary = np.median(window[-200:], axis=0)
                window = np.concatenate([window, np.broadcast_to(boundary, (2000, 8))])
            filtered = training_filters(window)
            outputs.append(self.resampler.process(filtered[self.committed - begin:end - begin]))
            self.committed = end
            keep = max(0, self.committed - c.left_samples)
            self.buffer = self.buffer[keep - self.buffer_start:].copy()
            self.buffer_start = keep
        return outputs


def preprocess_predictive(raw: np.ndarray, config: PredictiveConfig | None = None,
                          packet: int = 50) -> np.ndarray:
    frontend = PredictivePreprocessor(config=config)
    outputs = [frontend.process(raw[i:i + packet]) for i in range(0, len(raw), packet)]
    outputs.append(frontend.flush())
    x = np.concatenate(outputs)
    return np.ascontiguousarray(x[:len(x) // 8 * 8])
