"""Versioned, explicit objective weights for Supertonic 3 experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LossWeights:
    speaker: float = 1.0
    f0: float = 0.0
    energy: float = 0.0
    duration: float = 0.0
    pause: float = 0.0
    spectral: float = 0.0
    style_ttl_drift: float = 0.0
    style_dp_drift: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @property
    def needs_same_text(self) -> bool:
        return any((self.f0, self.energy, self.pause, self.spectral))


def load_weights(path: str | Path | None) -> LossWeights:
    if path is None:
        return LossWeights()
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load a loss configuration") from exc
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("loss configuration must be a mapping")
    unknown = set(payload) - set(LossWeights.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown loss weights: {sorted(unknown)}")
    weights = LossWeights(**{key: float(value) for key, value in payload.items()})
    for name, value in weights.to_dict().items():
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"loss weight {name} must be finite and non-negative")
    return weights


class ProsodyObjective:
    """Differentiable same-text acoustic objectives against a local reference."""

    def __init__(self, reference_waveform: np.ndarray, device: str, sample_rate: int = 44_100) -> None:
        import torch

        self.torch = torch
        self.sample_rate = sample_rate
        self.reference = torch.from_numpy(np.asarray(reference_waveform, dtype=np.float32)).reshape(1, 1, -1).to(device)
        self.frame_length = 2_048
        self.hop_length = 512
        self.window = torch.hann_window(self.frame_length, device=device)

    def _align(self, waveform: Any) -> tuple[Any, Any]:
        import torch.nn.functional as functional

        generated = waveform
        if generated.ndim == 2:
            generated = generated.unsqueeze(1)
        if generated.ndim != 3:
            raise ValueError(f"generated waveform must have 2 or 3 dimensions, got {generated.shape}")
        generated = functional.interpolate(generated, size=self.reference.shape[-1], mode="linear", align_corners=False)
        return generated.squeeze(1), self.reference.squeeze(1)

    def _rms(self, waveform: Any) -> Any:
        import torch.nn.functional as functional

        squared = waveform.unsqueeze(1).square()
        return functional.avg_pool1d(squared, self.frame_length, self.hop_length, ceil_mode=True).sqrt().squeeze(1)

    def _magnitude(self, waveform: Any) -> Any:
        return self.torch.stft(
            waveform,
            n_fft=self.frame_length,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        ).abs().clamp_min(1e-6)

    def component_losses(self, waveform: Any) -> dict[str, Any]:
        """Return differentiable F0-proxy, energy, pause, and spectral losses."""
        generated, reference = self._align(waveform)
        energy_generated, energy_reference = self._rms(generated), self._rms(reference)
        energy_loss = self.torch.nn.functional.l1_loss(self.torch.log1p(energy_generated), self.torch.log1p(energy_reference))
        reference_pause = (energy_reference < self.torch.quantile(energy_reference.detach(), 0.15)).float()
        generated_pause_probability = self.torch.sigmoid((energy_reference.detach() - energy_generated) * 80.0)
        pause_loss = self.torch.nn.functional.binary_cross_entropy(generated_pause_probability, reference_pause)
        generated_magnitude, reference_magnitude = self._magnitude(generated), self._magnitude(reference)
        spectral_loss = self.torch.nn.functional.l1_loss(self.torch.log1p(generated_magnitude), self.torch.log1p(reference_magnitude))
        frequencies = self.torch.fft.rfftfreq(self.frame_length, 1.0 / self.sample_rate).to(generated.device)
        pitch_bins = (frequencies >= 50.0) & (frequencies <= 500.0)
        if int(pitch_bins.sum()) < 2:
            raise RuntimeError("invalid pitch-bin configuration")
        pitch_frequencies = frequencies[pitch_bins].reshape(1, -1, 1)
        def soft_f0(magnitude: Any) -> Any:
            logits = self.torch.log(magnitude[:, pitch_bins, :]) * 4.0
            return (self.torch.softmax(logits, dim=1) * pitch_frequencies).sum(dim=1)
        f0_loss = self.torch.nn.functional.l1_loss(self.torch.log1p(soft_f0(generated_magnitude)), self.torch.log1p(soft_f0(reference_magnitude)))
        return {"f0": f0_loss, "energy": energy_loss, "pause": pause_loss, "spectral": spectral_loss}
