"""Lazy, bounded datasets for the original MONA training path; no holdout training."""

from collections import OrderedDict
import json
from pathlib import Path
from typing import Any

import torch

from audit_training_data import sha256
from mona_runtime.paper_recipe import original_definitions
from prepared_data import RelabeledSpeechDataset, PreparedEMGDataset
from source_components import text_transform


class SpeechWithoutSideEffects(RelabeledSpeechDataset):
    """Keep new label memoization in RAM, not in the frozen prepared directory."""

    def _labels(self, text: str) -> list[int]:
        return [int(value) for value in text_transform().text_to_int(text)]


def tensor_bytes(item: dict[str, Any]) -> int:
    return sum(value.numel() * value.element_size() for value in item.values()
               if isinstance(value, torch.Tensor))


class PaperDataset:
    def __init__(self, recipe: dict, verify_all: bool = True) -> None:
        self.recipe = recipe
        self.root = Path(recipe["index"])
        self.index_path = self.root / "index.json"
        self.index = json.loads(self.index_path.read_text())
        self.items = self.index["items"]
        self.prepared = Path(recipe["prepared"])
        if (self.index["data_sha256"] != sha256(self.prepared / "provenance.json")
                or self.index["profile"] != recipe["partition_profile"]
                or self.index["speech_mapping_sha256"] != sha256(Path(recipe["speech_cache"]) / "index_mapping.pkl")):
            raise ValueError("Paper data index belongs to a different data contract")
        if recipe["partition_profile"] != "session-disjoint" or not recipe["preserve_all_frozen_holdouts"]:
            raise ValueError("User authorized retention of all frozen holdouts only")
        self.speech = SpeechWithoutSideEffects(cache_dir=Path(recipe["speech_cache"]), prepared=self.prepared, require_source=True)
        if verify_all:
            for entry in self.items:
                if entry["kind"] == "emg" and sha256(self.root / entry["cache"]) != entry["sha256"]:
                    raise ValueError("Prepared numeric EMG cache changed")
        self.cache: OrderedDict[int, dict] = OrderedDict()
        self.cached_bytes = 0
        self.limit_bytes = recipe["cache_limit_mib"] * 1024 ** 2

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, position: int) -> dict:
        if position in self.cache:
            self.cache.move_to_end(position)
            return self.cache[position]
        entry = self.items[position]
        if entry["kind"] == "emg":
            path = self.root / entry["cache"]
            if sha256(path) != entry["sha256"]:
                raise ValueError("Numeric cache hash changed")
            item = torch.load(path, map_location="cpu", weights_only=True)
        else:
            original = self.speech.mapping[entry["position"]]
            if original != entry["source_index"]:
                raise ValueError("Qualified speech source mapping changed")
            path = Path(self.recipe["speech_cache"]) / f"{original}.pkl"
            if sha256(path) != entry["sha256"]:
                raise ValueError("Speech cache changed since indexing")
            item = self.speech[entry["position"]]
        if tensor_bytes(item) <= self.limit_bytes:
            self.cache[position] = item
            self.cached_bytes += tensor_bytes(item)
            while self.cached_bytes > self.limit_bytes:
                _, removed = self.cache.popitem(last=False)
                self.cached_bytes -= tensor_bytes(removed)
        return item

    def batches(self, epoch: int) -> list[list[int]]:
        import numpy as np
        return original_definitions()["pack_items"](
            np.array([item["length"] for item in self.items]),
            np.array([item["class"] for item in self.items]),
            self.recipe["max_raw_budget"] // 8,
            np.array(self.recipe["class_proportions"]),
            self.recipe["always_include_class"], seed=self.recipe["seed"] + epoch)


def build_index(recipe: dict, maximum_speech: int = 0) -> dict:
    """Create a new index with bounded memory; scan train cache only, never test."""
    from safe_assets import read_tensor_example

    root = Path(recipe["index"])
    if root.exists():
        raise ValueError("Use a new index version; never overwrite or silently resume")
    if maximum_speech:
        raise ValueError("An incomplete speech index cannot authorize training")
    root.mkdir(parents=True)
    (root / "emg").mkdir()
    prepared = Path(recipe["prepared"])
    train = PreparedEMGDataset(prepared, "train", recipe["partition_profile"])
    speech = SpeechWithoutSideEffects(cache_dir=Path(recipe["speech_cache"]), prepared=prepared, require_source=True)
    manifest = train.manifest
    protected = {r["normalized_text"] for r in manifest["profiles"]["session-disjoint"]
                 if r["role"] in {"dev", "test", "reserved_original_holdout"}}
    protected_keys = {tuple(r["key"]) for r in manifest["profiles"]["session-disjoint"]
                      if r["role"] in {"dev", "test", "reserved_original_holdout"}}
    items = []
    for i, row in enumerate(train.rows):
        if tuple(row["key"]) in protected_keys or row["normalized_text"] in protected:
            raise ValueError("A protected EMG prompt entered training")
        item = train[i]
        # Preserve the local source sampler's conservative length accounting,
        # including its un-divided parallel raw-EMG length. Do not use lengths.pkl.
        length = len(item["raw_emg"]) // 8
        if item["silent"]:
            length += len(item["parallel_voiced_raw_emg"]) + len(item["parallel_voiced_audio_features"])
        else:
            length += len(item["audio_features"])
        path = root / "emg" / f"{i:05d}.pt"
        torch.save(item, path)
        items.append(dict(kind="emg", id=row["id"], length=length,
                          **{"class": 0 if item["silent"] else 1},
                          cache=str(path.relative_to(root)), sha256=sha256(path)))
        if (i + 1) % 100 == 0:
            print(json.dumps(dict(stage="index_emg", completed=i + 1, total=len(train))), flush=True)
    for position, source_index in speech.mapping.items():
        path = Path(recipe["speech_cache"]) / f"{source_index}.pkl"
        item = read_tensor_example(path)
        if text_transform().clean_text(item["text"]).strip() in protected:
            raise ValueError("Protected EMG text entered speech training")
        items.append(dict(kind="speech", position=position, source_index=source_index,
                          length=len(item["audio_features"]), **{"class": 2}, sha256=sha256(path)))
        if (position + 1) % 5000 == 0:
            print(json.dumps(dict(stage="index_speech", completed=position + 1, total=len(speech))), flush=True)
    result = dict(schema_version=1, profile=recipe["partition_profile"], items=items,
                  data_sha256=sha256(prepared / "provenance.json"),
                  speech_mapping_sha256=sha256(Path(recipe["speech_cache"]) / "index_mapping.pkl"),
                  speech_source_sha256=sha256(prepared / "speech-source.sqlite"),
                  train_emg_count=len(train), train_speech_count=len(speech),
                  test_access=False, preprocessing="original offline, no cross-recording neighbors",
                  sampler_length_policy="exact local emg_speech_dset_lengths, without stale lengths.pkl")
    (root / "index.json").write_text(json.dumps(result), encoding="utf-8")
    return result
