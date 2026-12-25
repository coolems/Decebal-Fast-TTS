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


class DecebalTTS:
    """Supertonic-3 (ONNX, local) driven by one custom voice style."""

    def __init__(self, total_steps: int = 10, speed: float = 1.0, silence_duration: float = 0.3):
        self.engine = TTS(model="supertonic-3", model_dir=MODEL_DIR, auto_download=False)
        self.sample_rate = self.engine.sample_rate
        self.total_steps = total_steps
        self.speed = speed
        self.silence_duration = silence_duration

    def style_from_json(self, path: Path) -> Style:
        """Load a Supertonic-3 style JSON produced by voice.py or train_voice.py."""
        return self.engine.get_voice_style_from_path(path)

    def speak(self, text: str, style: Style, steps: int | None = None) -> tuple[np.ndarray, float]:
        """Synthesize one Romanian string. Returns (float32 mono samples, seconds)."""
        wav, duration = self.engine.synthesize(
            text=text,
            voice_style=style,
            lang=LANGUAGE,
            total_steps=self.total_steps if steps is None else steps,
            speed=self.speed,
            silence_duration=self.silence_duration,
        )
        return np.asarray(wav, dtype=np.float32).reshape(-1), float(duration[0])
