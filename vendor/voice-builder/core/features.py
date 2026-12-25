"""Local acoustic feature extraction and comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from .audio import PreparedAudio, prepare_audio


@dataclass(frozen=True)
class AcousticFeatures:
    sample_rate: int
    duration_seconds: float
    f0_hz_median: float | None
    f0_hz_mean: float | None
    voiced_ratio: float
    rms_mean: float
    rms_std: float
    estimated_syllables_per_second: float
    pause_ratio: float
    spectral_centroid_hz_mean: float
    spectral_bandwidth_hz_mean: float
    spectral_rolloff_hz_mean: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_features(audio: PreparedAudio) -> AcousticFeatures:
    """Extract deterministic reference features without uploading audio."""
    samples, rate = audio.samples, audio.sample_rate
    frame = 2048
    hop = 512
    f0, voiced, _ = librosa.pyin(samples, fmin=50.0, fmax=600.0, sr=rate, frame_length=frame, hop_length=hop)
    voiced_values = f0[np.isfinite(f0)]
    rms = librosa.feature.rms(y=samples, frame_length=frame, hop_length=hop).reshape(-1)
    centroid = librosa.feature.spectral_centroid(y=samples, sr=rate, n_fft=frame, hop_length=hop).reshape(-1)
    bandwidth = librosa.feature.spectral_bandwidth(y=samples, sr=rate, n_fft=frame, hop_length=hop).reshape(-1)
    rolloff = librosa.feature.spectral_rolloff(y=samples, sr=rate, n_fft=frame, hop_length=hop).reshape(-1)
    threshold = max(float(np.quantile(rms, 0.15)), 1e-4)
    pause_ratio = float(np.mean(rms <= threshold))
    onset_frames = librosa.onset.onset_detect(y=samples, sr=rate, hop_length=hop, units="frames")
    rate_estimate = float(len(onset_frames) / max(audio.duration_seconds, 1e-6))
    return AcousticFeatures(
        sample_rate=rate,
        duration_seconds=audio.duration_seconds,
        f0_hz_median=float(np.median(voiced_values)) if len(voiced_values) else None,
        f0_hz_mean=float(np.mean(voiced_values)) if len(voiced_values) else None,
        voiced_ratio=float(np.mean(voiced)) if len(voiced) else 0.0,
        rms_mean=float(np.mean(rms)),
        rms_std=float(np.std(rms)),
        estimated_syllables_per_second=rate_estimate,
        pause_ratio=pause_ratio,
        spectral_centroid_hz_mean=float(np.mean(centroid)),
        spectral_bandwidth_hz_mean=float(np.mean(bandwidth)),
        spectral_rolloff_hz_mean=float(np.mean(rolloff)),
    )


def extract_file_features(path: str | Path) -> AcousticFeatures:
    return extract_features(prepare_audio(path))


def feature_similarity(reference: AcousticFeatures, generated: AcousticFeatures) -> dict[str, float]:
    """Scale-independent feature similarities in [0, 1]."""
    def ratio(left: float | None, right: float | None) -> float:
        if left is None or right is None:
            return 0.0
        return float(np.exp(-abs(left - right) / max(abs(left), 1.0)))

    return {
        "f0_similarity": ratio(reference.f0_hz_median, generated.f0_hz_median),
        "energy_similarity": ratio(reference.rms_mean, generated.rms_mean),
        "duration_similarity": ratio(reference.duration_seconds, generated.duration_seconds),
        "pause_similarity": ratio(reference.pause_ratio, generated.pause_ratio),
        "spectral_similarity": float(np.mean((ratio(reference.spectral_centroid_hz_mean, generated.spectral_centroid_hz_mean), ratio(reference.spectral_bandwidth_hz_mean, generated.spectral_bandwidth_hz_mean), ratio(reference.spectral_rolloff_hz_mean, generated.spectral_rolloff_hz_mean)))),
        "rate_similarity": ratio(reference.estimated_syllables_per_second, generated.estimated_syllables_per_second),
    }

