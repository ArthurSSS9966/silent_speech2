"""CWD-independent local paths, with explicit overrides per asset family."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class RuntimePaths:
    repo: Path
    emg_root: Path
    librispeech_root: Path
    cache_dir: Path
    lm_dir: Path
    normalizers: Path
    split: Path
    alignments: Path


def resolve_paths(
    repo: Path | None = None, env: Mapping[str, str] | None = None
) -> RuntimePaths:
    repo = (repo or Path(__file__).resolve().parent).resolve()
    env = os.environ if env is None else env

    def path(name: str, default: Path) -> Path:
        value = Path(env.get(name, str(default))).expanduser()
        return (value if value.is_absolute() else repo / value).resolve()

    emg_root = path("MONA_EMG_ROOT", Path(env.get("DATA_DIR", str(repo.parent / "Dataset"))))
    speech_default = Path(env.get("DATA_DIR", "D:/Blcdata/hf_cache"))
    return RuntimePaths(
        repo=repo,
        emg_root=emg_root,
        librispeech_root=path("MONA_LIBRISPEECH_ROOT", speech_default),
        cache_dir=path("MONA_CACHE_DIR", repo / "scratch"),
        lm_dir=path("MONA_LM_DIR", repo),
        normalizers=path("MONA_NORMALIZERS", repo / "normalizers.pkl"),
        split=path("MONA_SPLIT_FILE", repo / "testset_largedev.json"),
        alignments=path("MONA_ALIGNMENT_ROOT", emg_root / "text_alignments"),
    )
