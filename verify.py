"""Whisper check of synthesized sentences: rejects repeats and garbled takes.

faster-whisper transcribes a sentence take and the transcript is aligned with
the sentence that was synthesized. The check is text-only: it flags words the
model repeats ("res ... respectului", "... organizatiei nanizatie natiunilor")
and takes whose word error rate is above MAX_WER.

A whole-sentence transcript can fold a doubled phrase into one word ("in mod
liber, mod liber" was heard as a long "la"), so the take is also scanned in
short clips (Verifier.repeats): adjacent repeated phrases of up to
MAX_REPEAT_N words are flagged there.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

DEFAULT_MODEL = "medium"
LANGUAGE = "ro"
MAX_WER = 0.12
SIMILAR = 0.6
WINDOW_S = 2.8        # short clip length of the repeat scan
WINDOW_HOP_S = 1.4    # hop between the clips
MAX_REPEAT_N = 3      # longest repeated phrase that is checked

_VERIFIER: "Verifier | None" = None


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", text).split()


def _similar(a: str, b: str | None) -> bool:
    """True when a looks like a repeat of b (a prefix or a near copy)."""
    if not a or not b or len(a) < 2 or len(b) < 2:
        return False
    if a == b or a.startswith(b) or b.startswith(a):
        return True
    return SequenceMatcher(None, a, b).ratio() >= SIMILAR


def check_transcript(expected: str, heard: str) -> tuple[bool, float, list[str]]:
    """Compare the expected sentence with the ASR transcript.

    Returns (ok, word-error-rate, problems). Problems are "repeat:<word>" for a
    word inserted that repeats a neighbour (or an adjacent duplicate) and
    "wer:<n>" when too many tokens differ.
    """
    exp, got = tokens(expected), tokens(heard)
    if not exp:
        return True, 0.0, []
    errors, problems = 0, []
    matcher = SequenceMatcher(None, exp, got, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        a, b = exp[i1:i2], got[j1:j2]
        if tag == "replace" and "".join(a) == "".join(b):
            continue  # ASR split or joined one word: not a real error
        if tag == "insert":
            left = exp[i1 - 1] if i1 > 0 else None
            right = exp[i1] if i1 < len(exp) else None
            for word in b:
                if _similar(word, left) or _similar(word, right):
                    problems.append(f"repeat:{word}")
            errors += len(b)
        elif tag == "delete":
            errors += len(a)
        else:
            errors += max(len(a), len(b))
    for k in range(1, len(got)):
        if got[k] == got[k - 1] and f"repeat:{got[k]}" not in problems:
            in_exp = any(exp[x] == exp[x - 1] == got[k] for x in range(1, len(exp)))
            if not in_exp:
                problems.append(f"repeat:{got[k]}")
                errors += 1
    wer = errors / len(exp)
    if wer > MAX_WER:
        problems.append(f"wer:{wer:.2f}")
    return not problems, round(wer, 3), problems


def phrase_repeats(words: list[str], expected: list[str]) -> list[str]:
    """Adjacent repeated phrases of 1..MAX_REPEAT_N words ("mod liber mod liber").

    Repeats that the sentence itself contains are ignored.
    """
    allowed = set()
    for n in range(1, MAX_REPEAT_N + 1):
        for i in range(n, len(expected) - n + 1):
            if expected[i - n:i] == expected[i:i + n]:
                allowed.add(tuple(expected[i:i + n]))
    problems = []
    for n in range(1, MAX_REPEAT_N + 1):
        for i in range(n, len(words) - n + 1):
            phrase = tuple(words[i:i + n])
            if words[i - n:i] == list(phrase) and phrase not in allowed:
                label = "repeat:" + " ".join(phrase)
                if label not in problems:
                    problems.append(label)
    return problems


def _to_16k(samples, sample_rate: int):
    import librosa
    return librosa.resample(samples, orig_sr=sample_rate, target_sr=16000).astype("float32")


class Verifier:
    """faster-whisper wrapper: 44.1 kHz samples -> Romanian transcript."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto"):
        from faster_whisper import WhisperModel
        try:
            self._model = WhisperModel(model, device=device, local_files_only=True)
        except Exception:  # noqa: BLE001 - not in the HF cache yet: let it download
            self._model = WhisperModel(model, device=device)

    def transcribe(self, samples, sample_rate: int) -> str:
        audio = _to_16k(samples, sample_rate)
        segments, _ = self._model.transcribe(audio, language=LANGUAGE, beam_size=5)
        return " ".join(segment.text.strip() for segment in segments).strip()

    def repeats(self, samples, sample_rate: int, expected_text: str) -> list[str]:
        """Short-clip scan for a phrase said twice (word timestamps on)."""
        audio = _to_16k(samples, sample_rate)
        expected = tokens(expected_text)
        window = int(WINDOW_S * 16000)
        hop = int(WINDOW_HOP_S * 16000)
        problems = []
        start = 0
        while True:
            clip = audio[start:start + window]
            if len(clip) < hop:
                break
            segments, _ = self._model.transcribe(clip, language=LANGUAGE, beam_size=5,
                                                 word_timestamps=True)
            words = []
            for segment in segments:
                for word in segment.words or []:
                    words.extend(tokens(word.word))
            for problem in phrase_repeats(words, expected):
                if problem not in problems:
                    problems.append(problem)
            if start + window >= len(audio):
                break
            start += hop
        return problems


def get_verifier() -> Verifier:
    """One shared Verifier per process (loading Whisper costs a few seconds)."""
    global _VERIFIER
    if _VERIFIER is None:
        _VERIFIER = Verifier()
    return _VERIFIER
