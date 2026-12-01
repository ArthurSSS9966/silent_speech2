"""Optional fixed channel calibration for separately qualified recording sessions."""

import numpy as np


def validate_raw(raw: np.ndarray) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float32)
    if (value.ndim != 2 or value.shape[1] != 8 or not len(value)
            or not np.isfinite(value).all() or np.abs(value).max() > 50.001):
        raise ValueError("Expected finite causal-v1 bounded EMG")
    return value


def unbounded_channel_rms(raw: np.ndarray) -> np.ndarray:
    value = validate_raw(raw)
    signal = np.arctanh(np.clip(value.astype(np.float64) / 50, -.999999, .999999))
    return np.sqrt(np.mean(signal ** 2, axis=0))


def fit_channel_gains(reference: list[np.ndarray], calibration: list[np.ndarray],
                      bounds: tuple[float, float] = (.7, 1.4)) -> np.ndarray:
    """Match robust channel scales without any text, targets or confirmation samples."""
    if not reference or not calibration or not 0 < bounds[0] <= bounds[1]:
        raise ValueError("Calibration requires samples and positive gain bounds")
    target = np.median([unbounded_channel_rms(raw) for raw in reference], axis=0)
    observed = np.median([unbounded_channel_rms(raw) for raw in calibration], axis=0)
    if (observed <= 1e-8).any() or (target <= 1e-8).any():
        raise ValueError("Flat channels require acquisition diagnosis, not amplified noise")
    return np.clip(target / observed, *bounds).astype(np.float32)


def apply_channel_gains(raw: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Apply constant gains in the pre-tanh domain; chunk boundaries have no effect."""
    value = validate_raw(raw)
    gains = np.asarray(gains, dtype=np.float32)
    if gains.shape != (8,) or not np.isfinite(gains).all() or (gains <= 0).any():
        raise ValueError("Expected eight finite positive channel gains")
    if np.array_equal(gains, np.ones(8, dtype=np.float32)):
        return value.copy()
    unbounded = np.arctanh(np.clip(value.astype(np.float64) / 50, -.999999, .999999))
    return (50 * np.tanh(unbounded * gains)).astype(np.float32)
