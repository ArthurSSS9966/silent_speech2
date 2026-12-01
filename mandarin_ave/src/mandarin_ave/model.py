"""EMG encoder with a choice of temporal context, plus classification and CTC heads."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int = 1) -> None:
        super().__init__(
            nn.Conv1d(inputs, outputs, kernel, stride=stride, padding=kernel // 2),
            nn.BatchNorm1d(outputs),
            nn.GELU(),
        )


class ResBlock(nn.Module):
    def __init__(self, width: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.body = nn.Sequential(ConvBlock(width, width, kernel), nn.Dropout(dropout),
                                  nn.Conv1d(width, width, kernel, padding=kernel // 2),
                                  nn.BatchNorm1d(width))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


class Encoder(nn.Module):
    """Strided convolutions (8x downsampling, 125 frames per second) and a temporal stage.

    ``context="gru"`` sees the whole 2 s trial in both directions. ``context="local"``
    uses only convolutions, so each output frame depends on roughly
    ``95 + 64 * local_blocks`` ms of signal. The local variant cannot learn which
    sentence it is in, which matters when testing on sentences absent from training.
    """

    def __init__(self, channels: int = 6, width: int = 256, context: str = "gru",
                 local_blocks: int = 4, dropout: float = 0.2,
                 strides: tuple[int, int, int] = (2, 2, 2)) -> None:
        super().__init__()
        if context not in {"gru", "local"}:
            raise ValueError("context must be 'gru' or 'local'")
        # Strides (2, 2, 2) take 1 kHz EMG to 125 frames/s. Input that is already
        # at the frame rate, such as mel spectrograms, uses (1, 1, 1).
        self.front = nn.Sequential(
            ConvBlock(channels, 64, 7, stride=strides[0]), ConvBlock(64, 128, 5, stride=strides[1]),
            ConvBlock(128, width, 5, stride=strides[2]), ResBlock(width, 3, dropout),
            ResBlock(width, 3, dropout),
        )
        self.context = context
        if context == "gru":
            self.temporal = nn.GRU(width, width // 2, num_layers=2, batch_first=True,
                                   bidirectional=True, dropout=dropout)
        else:
            self.temporal = nn.Sequential(*[ResBlock(width, 5, dropout) for _ in range(local_blocks)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, samples, channels) to (batch, frames, width)."""
        h = self.front(x.transpose(1, 2))
        if self.context == "gru":
            h, _ = self.temporal(h.transpose(1, 2))
        else:
            h = self.temporal(h).transpose(1, 2)
        return self.dropout(h)


class EMGModel(nn.Module):
    """Encoder with a linear head: sentence classes, CTC units (blank is index 0) or mel bands.

    With ``aux_outputs`` a second per-frame head is added, and ``forward`` returns
    ``(main, auxiliary)``. It is used to predict the paired mel spectrogram as an
    extra, frame-aligned training target next to the CTC loss.
    """

    def __init__(self, outputs: int, pooled: bool, aux_outputs: int = 0, **encoder: object) -> None:
        super().__init__()
        self.encoder = Encoder(**encoder)
        self.pooled = pooled
        width = int(encoder.get("width", 256))
        self.head = nn.Linear(width, outputs)
        self.aux = nn.Linear(width, aux_outputs) if aux_outputs else None

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        main = self.head(h.mean(dim=1) if self.pooled else h)
        return main if self.aux is None else (main, self.aux(h))


def augment(x: torch.Tensor, generator: torch.Generator, shift: int | None = None,
            max_shift: int = 150, gain: bool = True) -> torch.Tensor:
    """Random time shift, optional per-channel gain, and a little noise.

    Args:
        x: Batch shaped (batch, time, channels).
        shift: Shift in time steps; drawn uniformly from ``[-max_shift, max_shift]`` when None.
            Pass it explicitly when a frame-aligned target must be shifted by the same amount.
        max_shift: 150 steps is 150 ms for 1 kHz EMG.
        gain: Scale each channel by a random factor (suits EMG, not log-mel).
    """
    if shift is None:
        shift = int(torch.randint(-max_shift, max_shift + 1, (1,), generator=generator, device=x.device))
    x = torch.roll(x, shift, dims=1)
    if gain:
        x = x * torch.empty(x.shape[0], 1, x.shape[2], device=x.device).uniform_(0.7, 1.4, generator=generator)
    return x + torch.randn(x.shape, device=x.device, generator=generator) * 0.05
