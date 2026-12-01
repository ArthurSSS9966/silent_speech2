"""Cache the audio paired with every cached EMG recording.

Rows follow ``meta.npy`` of the EMG cache, so row i of every array is the same trial.
Writes, next to the EMG cache:

    audio_16k.npy      N x 32000 int16, resampled from 44.1 kHz
    logmel_125hz.npy   N x 250 x 80 float16, natural-log mel energies, 125 frames/s
    has_audio.npy      N bool, False where the audio archive lacks that trial

Usage (third-party files, so run isolated):
    python -I scripts/build_audio_cache.py --root ../Dataset/AVE-Speech --cache ../Dataset/AVE-Speech-cache
"""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy import signal

SPLIT_NAMES = {0: "Train", 1: "Val", 2: "Test"}
RATE, SAMPLES, HOP, N_FFT, MELS = 16000, 32000, 128, 400, 80


def log_mel(wave: torch.Tensor, filterbank: torch.Tensor) -> torch.Tensor:
    """Batch of 16 kHz waveforms (B, 32000) to log-mel (B, 250, 80)."""
    spectrum = torch.stft(wave, N_FFT, hop_length=HOP, window=torch.hann_window(N_FFT),
                          return_complex=True).abs() ** 2          # (B, 201, 251)
    mel = filterbank @ spectrum[:, :, :SAMPLES // HOP]            # (B, 80, 250)
    return torch.log(mel + 1e-10).transpose(1, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)

    meta = np.load(args.cache / "meta.npy")
    count = len(meta)
    audio = np.lib.format.open_memmap(args.cache / "audio_16k.npy", mode="w+", dtype=np.int16,
                                      shape=(count, SAMPLES))
    mel = np.lib.format.open_memmap(args.cache / "logmel_125hz.npy", mode="w+", dtype=np.float16,
                                    shape=(count, SAMPLES // HOP, MELS))
    present = np.zeros(count, dtype=bool)
    filterbank = torch.from_numpy(librosa.filters.mel(sr=RATE, n_fft=N_FFT, n_mels=MELS)).float()
    problems = []

    for subject in np.unique(meta[:, 1]):
        rows = np.where(meta[:, 1] == subject)[0]
        archive = args.root / SPLIT_NAMES[int(meta[rows[0], 0])] / "Audio" / f"subject_{subject}.zip"
        waves = np.zeros((len(rows), SAMPLES), dtype=np.float32)
        with zipfile.ZipFile(archive) as handle:
            names = set(handle.namelist())
            for k, row in enumerate(rows):
                name = f"session{meta[row, 2]}/{meta[row, 3]}.wav"
                if name not in names:
                    continue
                data, rate = sf.read(io.BytesIO(handle.read(name)), dtype="float32")
                if data.ndim != 1 or rate != 44100 or not len(data):
                    problems.append({"archive": archive.name, "member": name,
                                     "reason": f"rate {rate}, shape {data.shape}"})
                    continue
                resampled = signal.resample_poly(data, 160, 441)[:SAMPLES]
                waves[k, :len(resampled)] = resampled
                present[row] = True
        audio[rows] = np.clip(np.round(waves * 32767), -32768, 32767).astype(np.int16)
        mel[rows] = log_mel(torch.from_numpy(waves), filterbank).numpy().astype(np.float16)
        print(f"subject {subject}: {int(present[rows].sum())}/{len(rows)} trials with audio", flush=True)

    audio.flush()
    mel.flush()
    np.save(args.cache / "has_audio.npy", present)
    summary = {"recordings": int(count), "with_audio": int(present.sum()), "problems": problems,
               "sample_rate": RATE, "mel": {"bands": MELS, "n_fft": N_FFT, "hop": HOP,
                                              "frames_per_second": RATE / HOP, "log": "natural"}}
    (args.cache / "audio_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "problems"}), "problems:", len(problems))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
