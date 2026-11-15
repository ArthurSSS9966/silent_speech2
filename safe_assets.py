"""Bounded readers for primitive mappings, numeric stats and tensor-only examples.

Legacy dill dataset instances are deliberately unsupported. Only explicitly
validated local reconstruction functions may run; serialized code is rejected.
This is not a hostile-input resource sandbox; use only trusted local assets.
"""

from collections import OrderedDict
from dataclasses import dataclass
import io
import math
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch


def read_bounded(path: Path, limit: int) -> bytes:
    size = path.stat().st_size
    if size <= 0 or size > limit:
        raise ValueError(f"Asset exceeds size bounds: {path} ({size})")
    return path.read_bytes()


class PrimitiveReader(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        raise pickle.UnpicklingError(f"Global forbidden: {module}.{name}")

    def persistent_load(self, pid: Any) -> Any:
        raise pickle.UnpicklingError("Persistent objects forbidden")


def read_index_mapping(path: Path) -> dict[int, int]:
    value = PrimitiveReader(io.BytesIO(read_bounded(path, 16 * 1024 * 1024))).load()
    if not isinstance(value, dict) or len(value) > 1_000_000:
        raise ValueError("Invalid index mapping")
    if any(type(k) is not int for k in value) or set(value) != set(range(len(value))) or any(
        type(v) is not int or v < 0 or v > 10_000_000 for v in value.values()
    ) or len(set(value.values())) != len(value):
        raise ValueError("Mapping must have contiguous logical IDs and unique nonnegative source IDs")
    return value


def safe_storage(payload: bytes) -> Any:
    if not isinstance(payload, bytes) or len(payload) > 32 * 1024 * 1024:
        raise ValueError("Storage payload exceeds bounds")
    value = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(value, (torch.storage.TypedStorage, torch.UntypedStorage)):
        raise ValueError("Expected a tensor storage")
    if value.nbytes() > 32 * 1024 * 1024:
        raise ValueError("Storage exceeds bounds")
    return value


def safe_tensor(storage: Any, offset: int, size: tuple, stride: tuple,
                requires_grad: bool, hooks: Any, metadata: Any = None) -> torch.Tensor:
    if not isinstance(size, tuple) or not 1 <= len(size) <= 3 or any(
        type(x) is not int or x < 0 or x > 2_000_000 for x in size
    ) or math.prod(size) > 4_000_000:
        raise ValueError("Tensor shape exceeds bounds")
    if type(offset) is not int or offset < 0 or not isinstance(stride, tuple) or any(
        type(x) is not int or x < 0 for x in stride
    ) or len(stride) != len(size) or hooks or metadata or requires_grad:
        raise ValueError("Unexpected tensor metadata")
    return torch._utils._rebuild_tensor_v2(storage, offset, size, stride, False, OrderedDict())


class TensorReader(PrimitiveReader):
    def find_class(self, module: str, name: str) -> Any:
        allowed = {("torch.storage", "_load_from_bytes"): safe_storage,
                   ("torch._utils", "_rebuild_tensor_v2"): safe_tensor,
                   ("collections", "OrderedDict"): OrderedDict}
        if (module, name) not in allowed:
            return super().find_class(module, name)
        return allowed[module, name]


def read_tensor_example(path: Path) -> dict[str, Any]:
    value = TensorReader(io.BytesIO(read_bounded(path, 32 * 1024 * 1024))).load()
    if not isinstance(value, dict) or set(value) != {"audio_features", "phonemes", "text", "text_int"}:
        raise ValueError("Unexpected cached example fields")
    if not isinstance(value["text"], str) or len(value["text"]) > 20000:
        raise ValueError("Invalid cached text")
    for name in ("audio_features", "phonemes", "text_int"):
        t = value[name]
        if not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not torch.isfinite(t).all():
            raise ValueError(f"Invalid cached tensor: {name}")
    if value["audio_features"].ndim != 2 or value["audio_features"].shape[1] != 80:
        raise ValueError("Expected 80-dimensional audio features")
    if value["audio_features"].dtype != torch.float32 or any(
        value[x].ndim != 1 or value[x].dtype != torch.int64 for x in ("phonemes", "text_int")
    ):
        raise ValueError("Unexpected cached tensor dtype")
    if len(value["phonemes"]) != len(value["audio_features"]):
        raise ValueError("Frame phone/audio lengths differ")
    return value


class ArrayTag:
    pass


class NumericArray:
    def __setstate__(self, state: tuple) -> None:
        version, shape, dtype, fortran, payload = state
        if version != 1 or not isinstance(shape, tuple) or len(shape) > 2 or any(
            type(x) is not int or not 0 < x <= 4096 for x in shape
        ) or dtype.kind not in "fi" or not isinstance(payload, bytes):
            raise ValueError("Invalid numeric array state")
        if len(payload) != math.prod(shape) * dtype.itemsize or len(payload) > 65536:
            raise ValueError("Invalid numeric array size")
        self.value = np.frombuffer(payload, dtype=dtype).reshape(shape, order="F" if fortran else "C").copy()


def numeric_array(tag: type, shape: tuple, dtype: bytes) -> NumericArray:
    if tag is not ArrayTag or shape != (0,) or dtype != b"b":
        raise ValueError("Unexpected numpy reconstruction")
    return NumericArray()


def numeric_dtype(value: str, *args: Any) -> np.dtype:
    if value not in {"f4", "f8", "i4", "i8"}:
        raise ValueError("Only numeric normalization dtypes allowed")
    return np.dtype(value)


def numeric_scalar(dtype: np.dtype, payload: bytes) -> float:
    if dtype.kind != "f" or len(payload) != dtype.itemsize:
        raise ValueError("Invalid numeric scalar")
    return float(np.frombuffer(payload, dtype=dtype)[0])


class StatsShell:
    def __setstate__(self, state: dict) -> None:
        if set(state) != {"feature_means", "feature_stddevs"}:
            raise ValueError("Unexpected normalizer fields")
        self.mean = state["feature_means"].value
        scale = state["feature_stddevs"]
        self.std = scale.value if isinstance(scale, NumericArray) else scale


class StatsReader(PrimitiveReader):
    def find_class(self, module: str, name: str) -> Any:
        allowed = {("data_utils", "FeatureNormalizer"): StatsShell,
                   ("numpy.core.multiarray", "_reconstruct"): numeric_array,
                   ("numpy", "ndarray"): ArrayTag, ("numpy", "dtype"): numeric_dtype,
                   ("numpy.core.multiarray", "scalar"): numeric_scalar}
        if (module, name) not in allowed:
            return super().find_class(module, name)
        return allowed[module, name]


@dataclass
class Normalizer:
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, sample: np.ndarray) -> np.ndarray:
        return ((sample - self.mean) / self.std).astype(np.float32)

    def inverse(self, sample: np.ndarray) -> np.ndarray:
        return (sample * self.std + self.mean).astype(np.float32)


def validate_stats(mean: Any, std: Any, width: int) -> Normalizer:
    mean, std = np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)
    if mean.shape != (1, width) or std.shape not in {(), (1, width)} or not (
        np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    ):
        raise ValueError("Invalid normalizer shape/scale")
    return Normalizer(mean, std)


def load_normalizers(path: Path) -> tuple[Normalizer, Normalizer]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return (validate_stats(data["audio_mean"], data["audio_std"], 80),
                    validate_stats(data["emg_mean"], data["emg_std"], 112))
    values = StatsReader(io.BytesIO(read_bounded(path, 65536))).load()
    if not isinstance(values, tuple) or len(values) != 2 or any(
        not isinstance(x, StatsShell) for x in values
    ):
        raise ValueError("Expected two numeric normalizers")
    return tuple(validate_stats(x.mean, x.std, width) for x, width in zip(values, (80, 112)))
