"""Sentence splitting and Romanian syllable counting for Decebal-Fast-TTS."""
from __future__ import annotations

import re
from typing import Iterator

from addons.math_addon import _int_to_words

_SENTENCE_END = re.compile(r"(?<=[.:;!?\u2026])\s+")
_DIGITS = re.compile(r"\d+")
_VOWELS = set("aeiou\u0103\u00e2\u00ee")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at . : ; ! ? followed by whitespace."""
    clean = " ".join(text.split())
    return [part.strip() for part in _SENTENCE_END.split(clean) if part.strip()]


def iter_sentences(text: str) -> Iterator[str]:
    """Yield each sentence as soon as its terminator is reached (same split as split_sentences)."""
    start = 0
    for match in _SENTENCE_END.finditer(text):
        part = " ".join(text[start:match.start()].split())
        if part:
            yield part
        start = match.end()
    tail = " ".join(text[start:].split())
    if tail:
        yield tail


def _number_words(match: re.Match) -> str:
    try:
        return _int_to_words(int(match.group(0)))
    except (ValueError, KeyError, IndexError):
        return ""


def count_syllables(text: str) -> int:
    """Rough Romanian syllable count: one per vowel, digits read as numbers."""
    spoken = _DIGITS.sub(_number_words, text)
    return sum(1 for ch in spoken.lower() if ch in _VOWELS)
