"""Sentence splitting and Romanian syllable counting for Decebal-Fast-TTS."""
from __future__ import annotations

import re
from typing import Iterator

from addons.math_addon import _int_to_words

_SENTENCE_END = re.compile(r"(?<=[.:;!?\u2026])\s+")
_DIGITS = re.compile(r"\d+")
_VOWELS = set("aeiou\u0103\u00e2\u00ee")
_MAX_SENTENCE_CHARS = 150   # longer sentences are cut at commas / spaces: the model repeats words on long takes
_CLAUSE_BREAK = re.compile(r"(?<=,)\s+")


def _pack(parts: list[str]) -> list[str]:
    """Greedily join parts with spaces, starting a new chunk before one would pass the limit."""
    chunks: list[str] = []
    current = ""
    for part in parts:
        if current and len(current) + 1 + len(part) > _MAX_SENTENCE_CHARS:
            chunks.append(current)
            current = part
        else:
            current = f"{current} {part}" if current else part
    if current:
        chunks.append(current)
    return chunks


def _split_long(sentence: str) -> list[str]:
    """Split a sentence longer than _MAX_SENTENCE_CHARS at commas, then at spaces up to the limit."""
    if len(sentence) <= _MAX_SENTENCE_CHARS:
        return [sentence]
    clauses = [part.strip() for part in _CLAUSE_BREAK.split(sentence) if part.strip()]
    chunks: list[str] = []
    for chunk in _pack(clauses):
        chunks.extend(_pack(chunk.split()) if len(chunk) > _MAX_SENTENCE_CHARS else [chunk])
    return chunks


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at . : ; ! ?; a sentence over 150 chars is cut at commas, then at spaces."""
    clean = " ".join(text.split())
    parts = [part.strip() for part in _SENTENCE_END.split(clean) if part.strip()]
    return [chunk for part in parts for chunk in _split_long(part)]


def iter_sentences(text: str) -> Iterator[str]:
    """Yield each sentence as soon as its terminator is reached (long sentences stay whole here)."""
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
