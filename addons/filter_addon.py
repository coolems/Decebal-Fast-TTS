"""Keyboard-character filter for Decebal-Fast-TTS.

Supertonic rejects text holding characters its unicode indexer does not know:
typographic quotes („ ”), dashes (– —), bullets (•), emoji and so on raise
``ValueError: Found N unsupported character(s)`` inside synthesize().
FilterAddon keeps what a keyboard can type - a-z A-Z, digits, ASCII
punctuation, Romanian diacritics (comma below: ă â î ș ț, cedilla: ş ţ), the
accented í Í é É from text_conversion_addon (stress mark) and whitespace - and drops everything else:

    un fel de „carte de vizită”  ->  un fel de carte de vizită
"""
from __future__ import annotations

import string
import unicodedata

_KEYBOARD = frozenset(string.ascii_letters + string.digits + string.punctuation)
_ROMANIAN = frozenset("ăâîșțíéĂÂÎȘȚÍÉşţŞŢ")
_ALLOWED = _KEYBOARD | _ROMANIAN


class FilterAddon:
    """Drop every character that is not a keyboard letter, digit, sign or space."""

    def transform(self, text: str) -> str:
        """Return text with only keyboard characters, whitespace collapsed to single spaces."""
        text = unicodedata.normalize("NFC", text)
        kept = "".join(ch for ch in text if ch in _ALLOWED or ch.isspace())
        return " ".join(kept.split())
