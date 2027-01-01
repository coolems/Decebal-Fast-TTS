"""Sentence splitting for Decebal-Fast-TTS.

The synthesis path splits text into sentences at . : ; ! ? before
generation. (Syllable counting / adaptive speed belonged to the old
Supertonic sentence loop and were removed with it.)
"""
from __future__ import annotations

import re
from typing import Iterator

_SENTENCE_END = re.compile(r"(?<=[.:;!?\u2026])\s+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at . : ; ! ? (terminator kept with its part)."""
    clean = " ".join(text.split())
    return [part.strip() for part in _SENTENCE_END.split(clean) if part.strip()]


def iter_sentences(text: str) -> Iterator[str]:
    """Yield each sentence as soon as its terminator is reached."""
    start = 0
    for match in _SENTENCE_END.finditer(text):
        part = " ".join(text[start:match.start()].split())
        if part:
            yield part
        start = match.end()
    tail = " ".join(text[start:].split())
    if tail:
        yield tail
