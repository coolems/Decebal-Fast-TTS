"""Supertonic-3 runtime for Decebal-Fast-TTS.

There is no voice selector here: the voice comes from voices/voice.wav and is
turned into a style object by voice.py. This module only runs the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from supertonic import TTS
from supertonic.core import Style

MODEL_DIR = Path(__file__).resolve().parent / "model"
LANGUAGE = "ro"

# Micro-pause tightening: the model leaves a 30-80 ms dip around "și" inside
# numbers ("treizeci ... și ... patru"). Gaps inside this window are cut to
# _GAP_KEEP_MS so the number runs in one breath; longer pauses are left alone.
_GAP_LEVEL_DB = -30.0    # a 5 ms frame this far below the loudest frame is silence
_GAP_MIN_MS = 20.0       # shorter dips are ordinary consonants
_GAP_MAX_MS = 100.0      # longer pauses are punctuation, kept
_GAP_SI_MAX_MS = 400.0   # ...unless they sit in front of "și" (a long [ʃ]), then they are cut too
_GAP_KEEP_MS = 28.0      # length a tightened gap is left with
_GAP_KEEP_SI_MS = 14.0   # same, for the gap in front of "și" (long [ʃ] after the gap)
_GAP_FADE_MS = 4.0       # crossfade at the cut
_GAP_FRAME_MS = 5.0
_FRICATIVE_HI = 0.45     # a frame whose spectrum is this much above 2 kHz is a fricative
_FRICATIVE_MIN_MS = 80.0 # a fricative at least this long after a gap is the "ș" of "și"
_FRICATIVE_BEFORE_MIN_MS = 50.0  # a fricative run this long before a gap is the "și" itself: the gap is after it


def _high_ratio(blocks: np.ndarray, sample_rate: int) -> np.ndarray:
    """Per-frame share of the spectrum above 2 kHz (high for ș / ci, low for vowels)."""
    spectrum = np.abs(np.fft.rfft(blocks * np.hanning(blocks.shape[1]), axis=1))
    freqs = np.fft.rfftfreq(blocks.shape[1], 1.0 / sample_rate)
    return spectrum[:, freqs > 2000.0].sum(axis=1) / (spectrum.sum(axis=1) + 1e-9)


def _tighten_gaps(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Shorten short internal silences (e.g. around "și" in "treizeci și patru").

    A gap followed by a long [ʃ] (the start of "și") is cut to _GAP_KEEP_SI_MS.
    When a long fricative run precedes the gap too (the seam "și | șapte") it is
    cut to the ordinary _GAP_KEEP_MS instead, so the next word is not rushed.
    """
    frame = max(1, int(sample_rate * _GAP_FRAME_MS / 1000.0))
    count = len(samples) // frame
    if count < 4:
        return samples
    blocks = samples[: count * frame].astype(np.float64).reshape(count, frame)
    level = 20.0 * np.log10(np.sqrt(np.mean(blocks ** 2, axis=1)) + 1e-9)
    silent = level < level.max() + _GAP_LEVEL_DB
    high = _high_ratio(blocks, sample_rate)

    cuts = []
    i = 0
    while i < count:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < count and silent[j]:
            j += 1
        length_ms = (j - i) * _GAP_FRAME_MS
        if i > 0 and j < count and _GAP_MIN_MS <= length_ms <= _GAP_SI_MAX_MS:
            fricative = j
            while fricative < count and not silent[fricative] and high[fricative] > _FRICATIVE_HI:
                fricative += 1
            before = i - 1
            while before >= 0 and not silent[before] and high[before] > _FRICATIVE_HI:
                before -= 1
            fric_before_ms = (i - 1 - before) * _GAP_FRAME_MS
            if (fricative - j) * _GAP_FRAME_MS >= _FRICATIVE_MIN_MS:
                # gap touching a long [ʃ] of "și" is cut even when long: 14 ms in front of
                # "și", 28 ms on the seam after it ("și | șapte") so the next word is not rushed
                keep_ms = _GAP_KEEP_MS if fric_before_ms >= _FRICATIVE_BEFORE_MIN_MS else _GAP_KEEP_SI_MS
            elif length_ms <= _GAP_MAX_MS:
                keep_ms = _GAP_KEEP_MS             # ordinary short dip
            else:
                keep_ms = 0.0                      # a real pause: leave it alone
            if keep_ms:
                keep = int(sample_rate * keep_ms / 1000.0)
                start, end = i * frame, j * frame
                if end - start > keep:
                    cuts.append((start + keep // 2, end - (keep - keep // 2)))
        i = j

    if not cuts:
        return samples

    fade = int(sample_rate * _GAP_FADE_MS / 1000.0)
    ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    pieces, position = [], 0
    for start, end in cuts:
        if start - fade < position:
            continue
        pieces.append(samples[position:start - fade])
        pieces.append(samples[start - fade:start] * ramp
                      + samples[end:end + fade] * (1.0 - ramp))
        position = end + fade
    pieces.append(samples[position:])
    return np.concatenate(pieces).astype(np.float32)


class DecebalTTS:
    """Supertonic-3 (ONNX, local) driven by one custom voice style."""

    def __init__(self, total_steps: int = 10, speed: float = 1.0, silence_duration: float = 0.3,
                 tighten_gaps: bool = True):
        self.engine = TTS(model="supertonic-3", model_dir=MODEL_DIR, auto_download=False)
        self.sample_rate = self.engine.sample_rate
        self.total_steps = total_steps
        self.speed = speed
        self.silence_duration = silence_duration
        self.tighten_gaps = tighten_gaps

    def style_from_json(self, path: Path) -> Style:
        """Load a Supertonic-3 style JSON produced by voice.py or train_voice.py."""
        return self.engine.get_voice_style_from_path(path)

    def speak(self, text: str, style: Style, steps: int | None = None) -> tuple[np.ndarray, float]:
        """Synthesize one Romanian string. Returns (float32 mono samples, seconds)."""
        wav, _ = self.engine.synthesize(
            text=text,
            voice_style=style,
            lang=LANGUAGE,
            total_steps=self.total_steps if steps is None else steps,
            speed=self.speed,
            silence_duration=self.silence_duration,
        )
        samples = np.asarray(wav, dtype=np.float32).reshape(-1)
        if self.tighten_gaps:
            samples = _tighten_gaps(samples, self.sample_rate)
        return samples, len(samples) / self.sample_rate
