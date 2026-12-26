"""Sentence splitting and Romanian syllable counting for Decebal-Fast-TTS."""
from __future__ import annotations

import re

from addons.math_addon import _int_to_words

_SENTENCE_END = re.compile(r"(?<=[.:;!?\u2026])\s+")
_DIGITS = re.compile(r"\d+")
_VOWELS = set("aeiou\u0103\u00e2\u00ee")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at . : ; ! ? followed by whitespace."""
    clean = " ".join(text.split())
    return [part.strip() for part in _SENTENCE_END.split(clean) if part.strip()]


def _number_words(match: re.Match) -> str:
    try:
        return _int_to_words(int(match.group(0)))
    except (ValueError, KeyError, IndexError):
        return ""


def count_syllables(text: str) -> int:
    """Rough Romanian syllable count: one per vowel, digits read as numbers."""
    spoken = _DIGITS.sub(_number_words, text)
    return sum(1 for ch in spoken.lower() if ch in _VOWELS)
