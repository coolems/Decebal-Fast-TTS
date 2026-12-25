"""Reference-text metadata and alignment guards for same-text reconstruction."""

from __future__ import annotations

from pathlib import Path


class ReferenceTextError(ValueError):
    """Raised when same-text reconstruction lacks usable reference text."""


def load_reference_text(path: str | Path) -> str:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ReferenceTextError("reference text is empty")
    return text


def require_same_text(reference_text: str | None) -> str:
    if not reference_text:
        raise ReferenceTextError("prosody losses require --reference-text for same-text reconstruction")
    return reference_text

