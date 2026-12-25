"""Local Supertonic 3 base-style selection."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from .speaker import ECAPASpeakerEmbedder, cosine_similarity
from .supertonic3 import Supertonic3Runtime


@dataclass(frozen=True)
class BaseVoiceMatch:
    voice_path: Path
    similarity: float


def select_base_voice(runtime: Supertonic3Runtime, reference: str | Path, text: str, language: str = "ko", voices_dir: str | Path | None = None) -> list[BaseVoiceMatch]:
    """Rank only official Supertonic 3 preset styles with ECAPA cosine similarity."""
    directory = Path(voices_dir) if voices_dir else runtime.model_dir / "voice_styles"
    candidates = sorted(directory.glob("[FM][1-5].json"))
    if not candidates:
        raise ValueError(f"no Supertonic 3 presets found in {directory}")
    embedder = ECAPASpeakerEmbedder()
    reference_embedding = embedder.embedding(reference)
    matches: list[BaseVoiceMatch] = []
    with tempfile.TemporaryDirectory(prefix="supertonic3-selection-") as temporary:
        for candidate in candidates:
            waveform, _ = runtime.synthesize(text, candidate, language)
            generated = Path(temporary) / f"{candidate.stem}.wav"
            sf.write(generated, waveform, runtime.sample_rate, subtype="PCM_16")
            matches.append(BaseVoiceMatch(candidate, cosine_similarity(reference_embedding, embedder.embedding(generated))))
    return sorted(matches, key=lambda match: match.similarity, reverse=True)

