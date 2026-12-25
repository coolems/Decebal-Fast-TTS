"""Strict Supertonic 3 voice-style JSON handling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TTL_DIMS = (1, 50, 256)
DP_DIMS = (1, 8, 16)


class VoiceSchemaError(ValueError):
    """Raised when a JSON document cannot be a Supertonic 3 style."""


@dataclass(frozen=True)
class VoiceStyle:
    """The two tensors consumed by public Supertonic 3 ONNX graphs."""

    style_ttl: np.ndarray
    style_dp: np.ndarray
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        _validate_array("style_ttl", self.style_ttl, TTL_DIMS)
        _validate_array("style_dp", self.style_dp, DP_DIMS)

    def to_json(self) -> dict[str, Any]:
        return {
            "style_ttl": _array_to_json(self.style_ttl),
            "style_dp": _array_to_json(self.style_dp),
            "metadata": self.metadata,
        }


def _validate_array(name: str, value: np.ndarray, expected_shape: tuple[int, ...]) -> None:
    if not isinstance(value, np.ndarray):
        raise VoiceSchemaError(f"{name} must be a NumPy array")
    if value.shape != expected_shape:
        raise VoiceSchemaError(f"{name} shape must be {expected_shape}, got {value.shape}")
    if value.dtype != np.float32:
        raise VoiceSchemaError(f"{name} dtype must be float32, got {value.dtype}")
    if not np.isfinite(value).all():
        raise VoiceSchemaError(f"{name} contains NaN or Inf")


def _array_to_json(array: np.ndarray) -> dict[str, Any]:
    return {"data": array.tolist(), "dims": list(array.shape), "type": "float32"}


def _parse_tensor(document: dict[str, Any], name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    field = document.get(name)
    if not isinstance(field, dict):
        raise VoiceSchemaError(f"missing object field: {name}")
    if tuple(field.get("dims", ())) != expected_shape:
        raise VoiceSchemaError(f"{name}.dims must be {list(expected_shape)}")
    if field.get("type") != "float32":
        raise VoiceSchemaError(f"{name}.type must be float32")
    try:
        array = np.asarray(field["data"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise VoiceSchemaError(f"{name}.data is not valid float32 data") from exc
    _validate_array(name, array, expected_shape)
    return array


def load_voice_style(path: str | Path) -> VoiceStyle:
    """Load and validate exactly the public Supertonic 3 style schema."""
    voice_path = Path(path)
    try:
        document = json.loads(voice_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise VoiceSchemaError(f"invalid JSON: {voice_path}") from exc
    if not isinstance(document, dict):
        raise VoiceSchemaError("voice JSON must be an object")
    metadata = document.get("metadata", {})
    if not isinstance(metadata, dict):
        raise VoiceSchemaError("metadata must be an object when present")
    return VoiceStyle(_parse_tensor(document, "style_ttl", TTL_DIMS), _parse_tensor(document, "style_dp", DP_DIMS), metadata)


def save_voice_style(path: str | Path, style: VoiceStyle) -> Path:
    """Save a finite float32 Supertonic 3 style with stable JSON formatting."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(style.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


def style_statistics(array: np.ndarray) -> dict[str, float | list[int] | str]:
    _validate_array("style", array, tuple(array.shape))
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "finite": bool(np.isfinite(array).all()),
    }


def ensure_reasonable(style: VoiceStyle, absolute_limit: float = 100.0) -> None:
    """Reject obviously corrupt vectors without inventing a preset-value range."""
    for name, array in (("style_ttl", style.style_ttl), ("style_dp", style.style_dp)):
        if np.abs(array).max() > absolute_limit or math.isnan(float(array.mean())):
            raise VoiceSchemaError(f"{name} exceeds the corruption guard ({absolute_limit})")

