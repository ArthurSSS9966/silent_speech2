"""Training-only, length-preserving EMG perturbations with independent RNG state."""

import math

import torch
from torch.nn import functional as F


def augment_raw_emg(raw: torch.Tensor, generator: torch.Generator,
                    max_shift: int = 7, gain_range: tuple[float, float] = (1.0, 1.0)) -> torch.Tensor:
    """Use sub-stride time shifts and physical-domain channel gains, not target edits."""
    low, high = gain_range
    if (raw.ndim != 2 or raw.shape[1] != 8 or not len(raw) or not raw.is_floating_point()
            or not torch.isfinite(raw).all() or not 0 <= max_shift < len(raw)
            or not math.isfinite(low) or not math.isfinite(high) or not 0 < low <= high):
        raise ValueError("Invalid EMG augmentation input or range")
    value = raw
    if gain_range != (1.0, 1.0):
        log_gain = torch.rand(8, generator=generator) * (math.log(high) - math.log(low)) + math.log(low)
        gains = log_gain.exp().to(raw.device)
        # Undo only the known bounded amplitude transform, not the causal filters.
        unbounded = torch.atanh((value / 50).clamp(-.999999, .999999))
        value = 50 * torch.tanh(unbounded * gains)
    if max_shift:
        shift = int(torch.randint(max_shift + 1, (1,), generator=generator))
        if shift:
            value = F.pad(value[:-shift], (0, 0, shift, 0))
    return value
