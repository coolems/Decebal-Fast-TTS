"""Optional local ECAPA speaker embeddings used for identity measurement."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import prepare_audio


class SpeakerEmbeddingError(RuntimeError):
    """Raised when the optional local speaker embedding dependency is unavailable."""


class ECAPASpeakerEmbedder:
    """SpeechBrain ECAPA embedding adapter; it never sends reference audio to an API."""

    def __init__(self, device: str = "cpu", savedir: str | Path | None = None) -> None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise SpeakerEmbeddingError("install the optimize extra to use ECAPA speaker embeddings") from exc
        location = str(savedir or Path("models") / "speechbrain-spkrec-ecapa-voxceleb")
        self.device = device
        from speechbrain.utils.fetching import LocalStrategy
        # Decebal-Fast-TTS change: SpeechBrain defaults to SYMLINK, which needs
        # Windows developer mode. COPY works on plain Windows accounts.
        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", savedir=location, run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def embedding(self, path: str | Path) -> np.ndarray:
        import torch
        import torchaudio

        audio = prepare_audio(path, target_sample_rate=16_000)
        waveform = torch.from_numpy(audio.samples).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.encoder.encode_batch(waveform).squeeze().detach().cpu().numpy()
        return np.asarray(embedding, dtype=np.float32)

    def similarity(self, left: str | Path, right: str | Path) -> float:
        first, second = self.embedding(left), self.embedding(right)
        return cosine_similarity(first, second)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= np.finfo(np.float32).eps:
        return 0.0
    return float(np.dot(left, right) / denominator)

