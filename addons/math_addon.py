"""Romanian math addon for Decebal-Fast-TTS.

Rewrites math blocks in a line into words the TTS can say correctly and leaves
all other text untouched:

    (80-30)*5-4=x  ->  paranteză deschisă optzeci minus treizeci
                       paranteză închisă înmulțit cinci minus patru egal x

A math block is a run of numbers, operators + - * / ^ % = < > and parentheses
( ), with only spaces between them, holding at least one number and at least
one operator. Numbers are read as Romanian words (0-999999, e.g. 21000 ->
"douăzeci și una de mii"); a decimal point is read "punct" (3.14 -> "trei punct
paisprezece"). A block containing a number above 999999 is left untouched.
"""
from __future__ import annotations

import re

_DIGITS = ("zero", "unu", "doi", "trei", "patru", "cinci", "șase", "șapte", "opt", "nouă")
_DIGITS_FEMININE = ("zero", "una", "două", "trei", "patru", "cinci", "șase", "șapte", "opt", "nouă")
_TEENS = {
    10: "zece",
    11: "unsprezece",
    12: "doisprezece",
    13: "treisprezece",
    14: "paisprezece",
    15: "cincisprezece",
    16: "șaisprezece",
    17: "șaptesprezece",
    18: "optsprezece",
    19: "nouăsprezece",
}
_TEENS_FEMININE = {**_TEENS, 12: "douăsprezece"}
_TENS = {
    2: "douăzeci",
    3: "treizeci",
    4: "patruzeci",
    5: "cincizeci",
    6: "șaizeci",
    7: "șaptezeci",
    8: "optzeci",
    9: "nouăzeci",
}
_HUNDREDS = {
    1: "o sută",
    2: "două sute",
    3: "trei sute",
    4: "patru sute",
    5: "cinci sute",
    6: "șase sute",
    7: "șapte sute",
    8: "opt sute",
    9: "nouă sute",
}

_OPERATORS = {
    "+": "plus",
    "-": "minus",
    "*": "înmulțit",
    "/": "împărțit",
    "=": "egal",
    "(": "paranteză deschisă",
    ")": "paranteză închisă",
    "^": "la puterea",
    "%": "procente",
    "<": "mai mic",
    ">": "mai mare",
}

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[+\-*/^%=<>()]")
_MAX_NUMBER = 999_999


def _under_thousand(number: int, feminine: bool = False) -> str:
    """0..999 as Romanian words; feminine gives "una", "două", "douăsprezece" (for "mii")."""
    digits = _DIGITS_FEMININE if feminine else _DIGITS
    teens = _TEENS_FEMININE if feminine else _TEENS
    if number < 10:
        return digits[number]
    if number < 20:
        return teens[number]
    if number < 100:
        tens, unit = divmod(number, 10)
        if unit == 0:
            return _TENS[tens]
        return f"{_TENS[tens]} și {digits[unit]}"
    hundreds, rest = divmod(number, 100)
    if rest == 0:
        return _HUNDREDS[hundreds]
    return f"{_HUNDREDS[hundreds]} {_under_thousand(rest, feminine)}"


def _int_to_words(number: int) -> str:
    """0..999999 as Romanian words; "mii" takes "de" from 20 up and feminine numbers."""
    if number < 1000:
        return _under_thousand(number)
    thousands, rest = divmod(number, 1000)
    if thousands == 1:
        head = "o mie"
    else:
        head = _under_thousand(thousands, feminine=True)
        head += " de mii" if thousands >= 20 else " mii"
    if rest == 0:
        return head
    return f"{head} {_under_thousand(rest)}"


def _number_to_words(token: str) -> str | None:
    """Romanian words for a number token; None if it does not fit 0..999999."""
    whole, dot, fraction = token.partition(".")
    if int(whole) > _MAX_NUMBER:
        return None
    if not dot:
        return _int_to_words(int(whole))
    if fraction.startswith("0") or len(fraction) > 3:
        fraction_words = " ".join(_DIGITS[int(digit)] for digit in fraction)
    else:
        fraction_words = _int_to_words(int(fraction))
    return f"{_int_to_words(int(whole))} punct {fraction_words}"


class MathAddon:
    """Turn the math blocks of a text line into spoken Romanian."""

    def transform(self, text: str) -> str:
        """Return text with every math block rewritten in words."""
        tokens = list(_TOKEN.finditer(text))
        pieces: list[str] = []
        cursor = 0
        index = 0
        while index < len(tokens):
            last = index
            while last + 1 < len(tokens) and text[tokens[last].end():tokens[last + 1].start()].strip() == "":
                last += 1
            block = tokens[index:last + 1]
            words = self._block_words(block)
            if words is not None:
                start, stop = block[0].start(), block[-1].end()
                if start > 0 and text[start - 1].isalnum():
                    words = " " + words
                if stop < len(text) and text[stop].isalnum():
                    words = words + " "
                pieces.append(text[cursor:start])
                pieces.append(words)
                cursor = stop
            index = last + 1
        pieces.append(text[cursor:])
        return "".join(pieces)

    @staticmethod
    def _block_words(block: list[re.Match[str]]) -> str | None:
        tokens = [match.group() for match in block]
        if not any(token[0].isdigit() for token in tokens):
            return None
        if not any(token in _OPERATORS for token in tokens):
            return None
        words: list[str] = []
        for token in tokens:
            if token in _OPERATORS:
                words.append(_OPERATORS[token])
            else:
                converted = _number_to_words(token)
                if converted is None:
                    return None
                words.append(converted)
        return " ".join(words)
