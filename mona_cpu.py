"""Lean MONA EMG modules with checkpoint aliases and optional padding masks."""

from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy import signal
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio

from transformer import TransformerEncoderLayer


class ChannelLayerNorm(nn.LayerNorm):
    """Normalize channels per time step, independent of batch size and padding."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


def channel_normalizer(channels: int, kind: str, affine: bool = True) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm1d(channels, affine=affine)
    if kind == "layer":
        return ChannelLayerNorm(channels, elementwise_affine=affine)
    raise ValueError(f"Unknown frontend normalization: {kind}")


class ResBlock(nn.Module):
    """Preserve the original parameter aliases for strict checkpoint loading."""

    def __init__(self, num_ins: int, num_outs: int, stride: int = 1,
                 beta: float = 1.0, normalization: str = "batch") -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(num_ins, num_outs, 3, padding=1, stride=stride)
        self.norm1 = channel_normalizer(num_outs, normalization)
        self.conv2 = nn.Conv1d(num_outs, num_outs, 3, padding=1)
        self.norm2 = channel_normalizer(num_outs, normalization)
        self.act = nn.GELU()
        self.beta = beta
        if stride != 1 or num_ins != num_outs:
            self.residual_path = nn.Conv1d(num_ins, num_outs, 1, stride=stride)
            self.res_norm = channel_normalizer(num_outs, normalization)
            self.skip = nn.Sequential(self.residual_path, self.res_norm)
        else:
            self.skip = nn.Identity()
        self.block = nn.Sequential(self.conv1, self.norm1, self.act, self.conv2, self.norm2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.skip(x) + self.block(x) * self.beta)


class MONACPU(nn.Module):
    """Keep both stored branches; return EMG-to-phoneme log probabilities."""

    def __init__(self, config: dict[str, Any], beta: float = 2 ** -0.5) -> None:
        super().__init__()
        d = config['d_model']
        normalization = config.get('frontend_norm', 'batch')
        self.emg_conv_blocks = nn.Sequential(
            ResBlock(config['input_channels'], d, 2, beta, normalization),
            ResBlock(d, d, 2, beta ** 2, normalization), ResBlock(d, d, 2, beta ** 3, normalization))
        self.audio_conv_blocks = nn.Sequential(
            ResBlock(80, d, beta=beta, normalization=normalization),
            ResBlock(d, d, beta=beta ** 2, normalization=normalization),
            ResBlock(d, d, beta=beta ** 3, normalization=normalization))
        self.emg_latent_linear = nn.Linear(d, d)
        self.emg_latent_norm = channel_normalizer(d, normalization, config['latent_affine'])
        self.audio_latent_linear = nn.Linear(d, d)
        self.audio_latent_norm = channel_normalizer(d, normalization, config['latent_affine'])
        layer = TransformerEncoderLayer(
            d, config['num_heads'], dim_feedforward=config['d_inner'], dropout=0.2,
            relative_positional=True,
            relative_positional_distance=config['relative_positional_distance'],
            norm_first=config.get('norm_first', False))
        self.transformer = nn.TransformerEncoder(
            layer, config['attn_layers'], enable_nested_tensor=False,
            norm=nn.LayerNorm(d) if config.get('norm_first', False) else None)
        self.w_out = nn.Linear(d, config['num_outs'])

    def forward(self, x: torch.Tensor, input_lengths: torch.Tensor | None = None) -> torch.Tensor:
        if input_lengths is not None and (
            input_lengths.dtype not in (torch.int32, torch.int64)
            or input_lengths.shape != (x.shape[0],) or (input_lengths <= 0).any()
            or (input_lengths > x.shape[1]).any()
        ):
            raise ValueError("Invalid raw EMG input lengths")
        x = self.emg_conv_blocks(x.transpose(1, 2)).transpose(1, 2)
        x = self.emg_latent_linear(x)
        x = self.emg_latent_norm(x.transpose(1, 2)).transpose(1, 2)
        padding_mask = None
        if input_lengths is not None:
            output_lengths = torch.div(input_lengths.to(x.device) + 7, 8, rounding_mode="floor")
            padding_mask = torch.arange(x.shape[1], device=x.device)[None, :] >= output_lengths[:, None]
        x = self.transformer(x.transpose(0, 1), src_key_padding_mask=padding_mask).transpose(0, 1)
        return F.log_softmax(self.w_out(x), dim=2)


def _load_emg(path: Path) -> np.ndarray:
    x = np.load(path, allow_pickle=False)
    if (x.ndim != 2 or x.shape[1] != 8 or len(x) < 16 or len(x) > 2_000_000
            or x.dtype.kind not in 'fi' or not np.isfinite(x).all()):
        raise ValueError(f'Expected finite numeric EMG with shape (16..2000000, 8): {path}')
    return x


def _resample(x: np.ndarray, rate: float) -> np.ndarray:
    times = np.arange(len(x)) / 1000
    target = np.arange(0, times[-1], 1 / rate)
    return np.stack([np.interp(target, times, channel) for channel in x.T], axis=1)


def prepare_emg(path: Path, limit_length: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """Reproduce current raw branch; paired audio supplies crop length only.

    This dataset adapter requires the original numbered bundle. Audio samples
    are never sent to the speech decoder, but their length affects cropping as
    in read_emg.load_utterance. Arbitrary standalone NPY files need another
    explicitly validated crop policy.
    """
    index = int(path.stem.removesuffix('_emg'))
    raw = _load_emg(path)
    neighbors = [path.with_name(f'{index + delta}_emg.npy') for delta in (-1, 1)]
    before, after = [_load_emg(p) if p.exists() else np.zeros((0, 8)) for p in neighbors]
    joined = np.concatenate((before, raw, after), axis=0)
    channels = []
    for channel in joined.T:
        for harmonic in range(1, 8):
            b, a = signal.iirnotch(60 * harmonic, 30, 1000)
            channel = signal.filtfilt(b, a, channel)
        b, a = signal.butter(3, 2, 'highpass', fs=1000)
        channels.append(signal.filtfilt(b, a, channel))
    filtered = np.stack(channels, axis=1)[len(before):len(before) + len(raw)]
    raw_resampled = _resample(filtered, 689.06)
    feature_signal = _resample(filtered, 516.79)
    feature_frames = 1 + (len(feature_signal) - 16) // 6
    audio_file = path.with_name(f'{index}_audio_clean.flac')
    audio, rate = torchaudio.load(str(audio_file), backend='soundfile')
    if rate == 16000:
        audio_signal = librosa.resample(audio[0].numpy(), orig_sr=16000, target_sr=22050)
    elif rate == 22050:
        audio_signal = audio[0].numpy()
    else:
        raise ValueError(f'Unexpected paired audio sample rate {rate}')
    frames = min(feature_frames, len(audio_signal) // 256, 800 if limit_length else feature_frames)
    if frames < 1:
        raise ValueError('Recording too short for training crop policy')
    cropped = raw_resampled[8:8 + frames * 8].astype(np.float32)
    if len(cropped) != frames * 8:
        raise ValueError('Raw EMG/audio crop lengths disagree')
    normalized = 50 * np.tanh((cropped / 20) / 50.0)
    return normalized, {'raw_shape': list(raw.shape), 'input_shape': list(normalized.shape),
                        'frames': frames, 'sample_rate_assumption_hz': 1000,
                        'audio_length_used_for_crop': True,
                        'neighbor_context': [str(p) for p in neighbors if p.exists()]}
