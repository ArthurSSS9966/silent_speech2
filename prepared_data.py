"""Safe prepared EMG and lazy phoneme-corrected LibriSpeech datasets."""

import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import torch

from audit_training_data import sha256
from prepare_training import validate_targets
from safe_assets import load_normalizers, read_index_mapping, read_tensor_example, validate_stats
from source_components import REPO, signal_components, text_transform


def verify_alignment(path: Path, expected: dict | None) -> None:
    """Keep both present and deliberately missing supervision immutable."""
    if expected is None:
        if path.exists():
            raise ValueError(f"Previously missing alignment appeared; prepare a new version: {path}")
    elif not path.is_file() or sha256(path) != expected["sha256"]:
        raise ValueError(f"Alignment changed after preparation: {path}")


class PreparedEMGDataset(torch.utils.data.Dataset):
    def __init__(self, prepared: Path, role: str, profile: str = "session-disjoint") -> None:
        self.prepared = prepared.resolve()
        provenance = json.loads((prepared / "provenance.json").read_text())
        for name in ("data_utils.py", "read_emg.py", "source_components.py"):
            if sha256(REPO / name) != provenance["source_sha256"][name]:
                raise ValueError(f"Preprocessing/token source changed after preparation: {name}")
        for name, key in (("manifest.json", "manifest_sha256"), ("normalizers.npz", "normalizers_sha256")):
            if sha256(prepared / name) != provenance[key]:
                raise ValueError(f"Prepared artifact hash mismatch: {name}")
        self.manifest = json.loads((prepared / "manifest.json").read_text())
        if self.manifest["normalizer_profile"] != profile:
            raise ValueError("Normalization fitting profile differs from requested partition profile")
        self.rows = [r for r in self.manifest["profiles"][profile] if r["role"] == role]
        self.tokens = self.manifest["tokens"]
        self.blank_id = self.manifest["blank_id"]
        self.mfcc_norm, self.emg_norm = load_normalizers(prepared / "normalizers.npz")
        self.root = Path(os.environ.get("MONA_EMG_ROOT", self.manifest["emg_root"]))

    def __len__(self) -> int:
        return len(self.rows)

    def _read(self, row: dict) -> tuple:
        relative = Path(row["id"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe recording ID")
        metadata = self.root / relative
        ident = int(relative.stem.removesuffix("_info"))
        for name, filename in (("metadata", metadata.name), ("emg", f"{ident}_emg.npy"),
                               ("audio", f"{ident}_audio_clean.flac")):
            if sha256(metadata.with_name(filename)) != row["files"][name]["sha256"]:
                raise ValueError(f"Source data changed: {row['id']} ({name})")
        session = metadata.parent.name
        alignment = self.root.parent / "text_alignments" / session / f"{session}_{ident}_audio.TextGrid"
        verify_alignment(alignment, row["files"].get("alignment"))
        return signal_components()["load_utterance"](
            str(metadata.parent), ident, text_align_directory=str(self.root.parent / "text_alignments"),
            use_neighbors=False, missing_alignment="mask")

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        audio, features, _, _, phones, raw = self._read(row)
        x = (50 * np.tanh((raw / 20) / 50)).astype(np.float32)
        validate_targets(row["text_int"], len(x) // 8, self.blank_id)
        result = {"raw_emg": torch.from_numpy(x),
                  "emg": torch.from_numpy(8 * np.tanh(self.emg_norm.normalize(features) / 8)),
                  "audio_features": torch.from_numpy(self.mfcc_norm.normalize(audio)),
                  "text_int": torch.tensor(row["text_int"], dtype=torch.long),
                  "text": row["text"], "id": row["id"], "silent": row["family"] == "silent_parallel_data"}
        if row["paired_voiced"]:
            pa, _, _, _, phones, pr = self._read(row["paired_voiced"])
            result["parallel_voiced_audio_features"] = torch.from_numpy(self.mfcc_norm.normalize(pa))
            result["parallel_voiced_raw_emg"] = torch.from_numpy(
                (50 * np.tanh((pr / 20) / 50)).astype(np.float32))
        result["phonemes"] = torch.from_numpy(phones)
        result["phone_supervision_mask"] = torch.from_numpy(phones >= 0)
        for key, value in result.items():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise ValueError(f"Non-finite prepared tensor: {row['id']} / {key}")
        return result


class RelabeledSpeechDataset(torch.utils.data.Dataset):
    """Reuse tensor-only items, never the executable dill instance.

    Cached audio is inverse-scaled with saved legacy numeric statistics, then
    normalized with new training-only statistics. This has float32 roundoff and
    is explicitly not a bit-exact raw-audio cache regeneration claim.
    """

    def __init__(self, cache_dir: Path, prepared: Path, require_source: bool = True) -> None:
        prepared = prepared.resolve()
        cache_dir = cache_dir.resolve()
        provenance = json.loads((prepared / "provenance.json").read_text())
        for name in ("data_utils.py", "source_components.py"):
            if sha256(REPO / name) != provenance["source_sha256"][name]:
                raise ValueError(f"Speech preprocessing/token source changed: {name}")
        for name, key in (("manifest.json", "manifest_sha256"), ("normalizers.npz", "normalizers_sha256"),
                          ("legacy-normalizers.json", "legacy_normalizers_sha256")):
            if sha256(prepared / name) != provenance[key]:
                raise ValueError(f"Prepared artifact hash mismatch: {name}")
        self.contract = sha256(prepared / "provenance.json")
        self.cache_dir = cache_dir
        self.mapping = read_index_mapping(cache_dir / "index_mapping.pkl")
        with os.scandir(cache_dir) as entries:
            existing = {int(e.name[:-4]) for e in entries if e.name.endswith(".pkl")
                        and e.name[:-4].isdecimal() and e.is_file()}
        if existing != set(self.mapping.values()):
            raise ValueError("Cache index mapping and item files disagree")
        self.mfcc_norm, _ = load_normalizers(prepared / "normalizers.npz")
        old = json.loads((prepared / "legacy-normalizers.json").read_text())
        self.old_norm = validate_stats(old["audio_mean"], old["audio_std"], 80)
        manifest = json.loads((prepared / "manifest.json").read_text())
        self.tokens = manifest["tokens"]
        self.blank_id = manifest["blank_id"]
        self.sidecar = prepared / "speech-labels.sqlite"
        self._connection: sqlite3.Connection | None = None
        self._source_connection: sqlite3.Connection | None = None
        source_db = prepared / "speech-source.sqlite"
        self.source_qualified = source_db.is_file()
        if require_source and not self.source_qualified:
            raise ValueError("Run qualify_speech_cache.py before reusing speech cache for training")
        self.source_db = source_db
        self.source_split = cache_dir.name.split("_")[0]
        if self.source_qualified:
            contract = json.loads(source_db.with_suffix(".json").read_text())
            if (contract["sha256"] != sha256(source_db) or contract["contract"] != self.contract
                or contract["mapping_sha256"][self.source_split] != sha256(cache_dir / "index_mapping.pkl")):
                raise ValueError("Speech source/index contract mismatch")
            with sqlite3.connect(source_db.as_uri() + "?mode=ro", uri=True) as db:
                rows = db.execute("SELECT idx FROM sources WHERE split=? AND eligible=1 ORDER BY idx",
                                  (self.source_split,)).fetchall()
            self.mapping = dict(enumerate(row[0] for row in rows))
            if not set(self.mapping.values()) <= existing:
                raise ValueError("Qualified source mapping refers to missing cache files")

    def __len__(self) -> int:
        return len(self.mapping)

    def _labels(self, text: str) -> list[int]:
        if self._connection is None:
            self._connection = sqlite3.connect(self.sidecar)
            self._connection.execute("CREATE TABLE IF NOT EXISTS labels(text TEXT PRIMARY KEY, ids TEXT NOT NULL)")
            self._connection.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            vocabulary = json.dumps(self.tokens)
            self._connection.execute("INSERT OR IGNORE INTO metadata VALUES('tokens', ?)", (vocabulary,))
            if self._connection.execute("SELECT value FROM metadata WHERE key='tokens'").fetchone()[0] != vocabulary:
                raise ValueError("Speech label sidecar vocabulary mismatch")
            self._connection.commit()
            self._connection.execute("INSERT OR IGNORE INTO metadata VALUES('contract', ?)", (self.contract,))
            if self._connection.execute("SELECT value FROM metadata WHERE key='contract'").fetchone()[0] != self.contract:
                raise ValueError("Speech label sidecar data contract mismatch")
            self._connection.commit()
        record = self._connection.execute("SELECT ids FROM labels WHERE text=?", (text,)).fetchone()
        if record:
            return json.loads(record[0])
        codec = text_transform()
        if codec.chars + ["_"] != self.tokens:
            raise ValueError("Source and prepared tokenizer differ")
        ids = [int(x) for x in codec.text_to_int(text)]
        self._connection.execute("INSERT OR IGNORE INTO labels VALUES(?,?)", (text, json.dumps(ids)))
        self._connection.commit()
        return ids

    def __getitem__(self, index: int) -> dict[str, Any]:
        original_index = self.mapping[index]
        item = read_tensor_example(self.cache_dir / f"{original_index}.pkl")
        inventory_size = len(signal_components()["phoneme_inventory"])
        if ((item["phonemes"] < -1) | (item["phonemes"] >= inventory_size)).any():
            raise ValueError("Frame phone IDs outside their separate supervision vocabulary")
        if self.source_qualified:
            if self._source_connection is None:
                self._source_connection = sqlite3.connect(self.source_db.as_uri() + "?mode=ro", uri=True)
            source = self._source_connection.execute(
                "SELECT text,eligible FROM sources WHERE split=? AND idx=?",
                (self.source_split, original_index)).fetchone()
            if source is None or not source[1] or item["text"] != source[0]:
                raise ValueError("Cached example text/source identity changed")
        ids = self._labels(item["text"])
        validate_targets(ids, len(item["audio_features"]), self.blank_id)
        item = dict(item)
        item["text_int"] = torch.tensor(ids, dtype=torch.long)
        restored = self.old_norm.inverse(item["audio_features"].numpy())
        item["audio_features"] = torch.from_numpy(self.mfcc_norm.normalize(restored))
        if not torch.isfinite(item["audio_features"]).all():
            raise ValueError("Non-finite renormalized speech features")
        item["phone_supervision_mask"] = item["phonemes"] >= 0
        return item

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_connection"] = None
        state["_source_connection"] = None
        return state
