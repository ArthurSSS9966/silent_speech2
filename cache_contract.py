"""Inspect cache label-mode evidence without executing pickle reducers."""

import pickletools
from pathlib import Path
from typing import Any


def inspect_cache_mode(path: Path) -> dict[str, Any]:
    """Read bounded opcodes only; this does not validate or authorize unpickling."""
    if path.is_dir():
        path = path / "instance.pkl"
    if not path.is_file():
        return {"path": str(path), "status": "missing"}
    prefix_only = path.stat().st_size > 8 * 1024 * 1024
    with path.open("rb") as stream:
        payload = stream.read(8 * 1024 * 1024)
    modes: list[bool] = []
    pending = False
    try:
        for op, arg, _ in pickletools.genops(payload):
            if pending:
                if op.name in {"MEMOIZE", "BINPUT", "LONG_BINPUT", "PUT"}:
                    continue
                if op.name in {"NEWTRUE", "NEWFALSE"}:
                    modes.append(op.name == "NEWTRUE")
                pending = False
            if isinstance(arg, str) and arg == "togglePhones":
                pending = True
    except (ValueError, EOFError, UnicodeError) as error:
        if not prefix_only:
            return {"path": str(path), "status": "malformed", "error": str(error)}
    modes = sorted(set(modes))
    return {"path": str(path), "status": "observed" if len(modes) == 1 else "unknown",
            "togglePhones": modes[0] if len(modes) == 1 else None,
            "prefix_only": prefix_only, "scanned_bytes": len(payload),
            "scope": "literal opcode evidence only; token order and normalization unverified"}


def require_cache_mode(path: Path, toggle_phones: bool) -> None:
    """Reject incompatible or uninspectable existing caches before deserialization."""
    result = inspect_cache_mode(path)
    if result["status"] == "missing":
        return
    if result.get("togglePhones") is not toggle_phones:
        raise ValueError(
            f"Cache CTC label-mode mismatch or missing evidence: {result}. "
            f"Expected togglePhones={toggle_phones}. Do not reuse this cache silently. "
            "Re-encode text_int from stored text with the selected TextTransform in a "
            "separate versioned cache; changing the folder name does not change labels."
        )
