"""Read AVE-Speech EMG archives into one array and clean the signal."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import scipy.io
from scipy import signal

SAMPLE_RATE = 1000
SAMPLES = 2000
CHANNELS = ("mentalis", "risorius", "levator_anguli_oris", "anterior_digastric",
            "mylohyoid", "platysma")
SPLITS = {"Train": 0, "Val": 1, "Test": 2}
_MEMBER = re.compile(r"^session(\d+)/(\d+)\.mat$")


def build_raw_cache(root: Path, out: Path) -> dict:
    """Collect every EMG recording into ``emg_raw.npy`` plus a metadata table.

    Args:
        root: Dataset folder holding ``Train|Val|Test/EMG/subject_N.zip``.
        out: New folder for ``emg_raw.npy`` (N x 2000 x 6, float32),
            ``meta.npy`` (N x 4 int: split, subject, session, sentence) and
            ``manifest.json``.

    Returns:
        The manifest: counts and every recording that was skipped, with the reason.
    """
    out.mkdir(parents=True, exist_ok=False)
    archives = sorted(root.glob("*/EMG/subject_*.zip"),
                      key=lambda p: int(p.stem.split("_")[1]))
    members = []
    for archive in archives:
        split = SPLITS[archive.parts[-3]]
        subject = int(archive.stem.split("_")[1])
        with zipfile.ZipFile(archive) as handle:
            for name in handle.namelist():
                match = _MEMBER.match(name)
                if match:
                    members.append((archive, name, split, subject, int(match[1]), int(match[2])))
    members.sort(key=lambda m: m[2:])

    data = np.lib.format.open_memmap(out / "emg_raw.npy", mode="w+", dtype=np.float32,
                                     shape=(len(members), SAMPLES, len(CHANNELS)))
    meta = np.zeros((len(members), 4), dtype=np.int32)
    skipped = []
    kept = 0
    opened: tuple[Path, zipfile.ZipFile] | None = None
    for archive, name, split, subject, session, sentence in members:
        if opened is None or opened[0] != archive:
            if opened is not None:
                opened[1].close()
            opened = (archive, zipfile.ZipFile(archive))
        mat = scipy.io.loadmat(io.BytesIO(opened[1].read(name)))
        x = np.asarray(mat.get("data"), dtype=np.float64)
        label = int(np.asarray(mat.get("label", -1)).ravel()[0])
        problem = None
        if x.shape != (SAMPLES, len(CHANNELS)):
            problem = f"shape {x.shape}"
        elif not np.isfinite(x).all():
            problem = "non-finite samples"
        elif label != sentence:
            problem = f"label {label} differs from file name"
        if problem:
            skipped.append({"archive": archive.name, "member": name, "reason": problem})
            continue
        data[kept] = x
        meta[kept] = (split, subject, session, sentence)
        kept += 1
    if opened is not None:
        opened[1].close()
    data.flush()
    del data
    if kept != len(members):
        # Rewrite without the unused tail so the array length equals the metadata length.
        full = np.load(out / "emg_raw.npy", mmap_mode="r")
        trimmed = np.lib.format.open_memmap(out / "emg_raw.tmp.npy", mode="w+",
                                            dtype=np.float32, shape=(kept, SAMPLES, len(CHANNELS)))
        trimmed[:] = full[:kept]
        trimmed.flush()
        del trimmed, full
        (out / "emg_raw.npy").unlink()
        (out / "emg_raw.tmp.npy").rename(out / "emg_raw.npy")
    np.save(out / "meta.npy", meta[:kept])
    manifest = {
        "recordings": kept,
        "archives": len(archives),
        "skipped": skipped,
        "per_split": {name: int((meta[:kept, 0] == code).sum()) for name, code in SPLITS.items()},
        "subjects": int(len(np.unique(meta[:kept, 1]))),
        "channels": list(CHANNELS),
        "sample_rate": SAMPLE_RATE,
        "meta_columns": ["split", "subject", "session", "sentence"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def clean_filter(mains: float = 50.0, highpass: float = 20.0) -> np.ndarray:
    """Second-order sections: high-pass plus notches at mains and its harmonics."""
    sections = [signal.butter(4, highpass, "highpass", fs=SAMPLE_RATE, output="sos")]
    frequency = mains
    while frequency < SAMPLE_RATE / 2 - 1:
        b, a = signal.iirnotch(frequency, 30, fs=SAMPLE_RATE)
        sections.append(signal.tf2sos(b, a))
        frequency += mains
    return np.concatenate(sections)


def clean(batch: np.ndarray, sos: np.ndarray | None = None) -> np.ndarray:
    """Zero-phase filter and standardise each recording channel by channel.

    Each 2 s trial is standardised on its own because electrode gain differs by
    orders of magnitude between channels and subjects. This uses no statistics
    from other recordings, so nothing leaks between training and test data.

    Args:
        batch: Raw EMG, shape (..., 2000, 6).

    Returns:
        float32 array of the same shape with zero mean and unit variance per channel.
    """
    sos = clean_filter() if sos is None else sos
    x = signal.sosfiltfilt(sos, np.asarray(batch, dtype=np.float64), axis=-2)
    x -= x.mean(axis=-2, keepdims=True)
    x /= x.std(axis=-2, keepdims=True) + 1e-6
    return np.clip(x, -20, 20).astype(np.float32)
