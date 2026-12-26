"""Text conversion addon for Decebal-Fast-TTS.

Rewrites abbreviations and other written forms into the plain words the TTS
should say. Candidates live in _REPLACEMENTS (written form -> spoken text):

    etc.      ->  ecetera
    cutie     ->  cutíe     (stress on i)
    demonstra ->  démonstra (stress on de)

Only whole candidates are replaced, so a word that merely contains the letters
is left alone. The match is case-insensitive and keeps a leading capital.
"""
from __future__ import annotations

import re

# Written form (lowercase key) -> spoken text. Add new candidates here.
_REPLACEMENTS = {
    "etc.": "ecetera.",
    "cutie": "cutíe",
    "devii": "devíi",
    "demonstra": "démonstra",
}

_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(key) for key in sorted(_REPLACEMENTS, key=len, reverse=True)) + r")(?!\w)",
    re.IGNORECASE,
)


class TextConversionAddon:
    """Replace known written forms with the words the voice should speak."""

    def transform(self, text: str) -> str:
        """Return text with every candidate replaced by its spoken form."""

        def replace(match: re.Match[str]) -> str:
            source = match.group(0)
            target = _REPLACEMENTS[source.lower()]
            if source[0].isupper():
                return target[0].upper() + target[1:]
            return target

        return _PATTERN.sub(replace, text)
