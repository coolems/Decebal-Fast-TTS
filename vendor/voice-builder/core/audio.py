"""Local reference-audio preparation for Supertonic 3 voice experiments."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SUPPORTED_INPUT_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a"}
TARGET_SAMPLE_RATE = 44_100


class AudioPreparationError(ValueError):
    """Raised for unsupported or invalid reference audio."""


@dataclass(frozen=True)
class PreparedAudio:
    samples: np.ndarray
    sample_rate: int
    source_path: Path

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / self.sample_rate


def _decode_with_ffmpeg(source: Path) -> tuple[np.ndarray, int]:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise AudioPreparationError(
            f"{source.suffix} requires ffmpeg on this system; install ffmpeg or provide WAV/FLAC"
        )
    with tempfile.TemporaryDirectory(prefix="supertonic3-audio-") as directory:
        decoded = Path(directory) / "decoded.wav"
        completed = subprocess.run(
            [executable, "-y", "-i", str(source), "-ac", "1", "-f", "wav", str(decoded)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise AudioPreparationError(f"ffmpeg could not decode {source}: {completed.stderr[-500:]}")
        return sf.read(decoded, dtype="float32", always_2d=False)


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    source = Path(path)
    if source.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
        raise AudioPreparationError(f"unsupported input type: {source.suffix}; expected wav/flac/mp3/m4a")
    try:
        samples, sample_rate = sf.read(source, dtype="float32", always_2d=True)
        return samples, int(sample_rate)
    except RuntimeError:
        return _decode_with_ffmpeg(source)


def prepare_audio(path: str | Path, target_sample_rate: int = TARGET_SAMPLE_RATE) -> PreparedAudio:
    """Decode, downmix, resample, remove DC, and peak-normalize locally."""
    source = Path(path)
    samples, source_rate = read_audio(source)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not len(samples):
        raise AudioPreparationError("reference audio is empty")
    if source_rate != target_sample_rate:
        samples = librosa.resample(samples, orig_sr=source_rate, target_sr=target_sample_rate)
    samples = np.asarray(samples, dtype=np.float32)
    samples = samples - float(samples.mean())
    peak = float(np.abs(samples).max())
    if peak <= np.finfo(np.float32).eps:
        raise AudioPreparationError("reference audio is silent")
    samples = np.clip(samples * (0.98 / peak), -1.0, 1.0).astype(np.float32)
    return PreparedAudio(samples=samples, sample_rate=target_sample_rate, source_path=source)


def write_prepared_audio(path: str | Path, audio: PreparedAudio) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, audio.samples, audio.sample_rate, subtype="PCM_16")
    return destination

