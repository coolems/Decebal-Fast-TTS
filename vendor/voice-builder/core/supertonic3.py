"""A Supertonic 3-only ONNX inference adapter."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from unicodedata import normalize

import numpy as np

from .voice_schema import VoiceStyle, load_voice_style

MODEL_ID = "Supertone/supertonic-3"
MODEL_REVISION = "3cadd1ee6394adea1bd021217a0e650ede09a323"
MODEL_FILES = (
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
)
VOICE_PREFIX = "voice_styles/"
LANGUAGES = frozenset("en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi na".split())


class Supertonic3Error(RuntimeError):
    """Raised for missing/incompatible Supertonic 3 model data."""


def default_model_dir() -> Path:
    return Path("models") / "supertonic-3"


def required_model_paths(model_dir: str | Path) -> list[Path]:
    root = Path(model_dir)
    return [root / relative for relative in MODEL_FILES]


def model_is_available(model_dir: str | Path) -> bool:
    return all(path.is_file() for path in required_model_paths(model_dir))


def download_model(model_dir: str | Path) -> Path:
    """Explicitly download only the current public Supertonic 3 model assets."""
    from huggingface_hub import snapshot_download

    destination = Path(model_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="supertonic3-model-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "model"
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=staged,
            allow_patterns=[*MODEL_FILES, "voice_styles/*.json", "LICENSE", "README.md"],
        )
        if not model_is_available(staged):
            raise Supertonic3Error("official download did not contain all required Supertonic 3 assets")
        if destination.exists():
            backup = destination.with_name(destination.name + ".previous")
            if backup.exists():
                shutil.rmtree(backup)
            destination.rename(backup)
            try:
                shutil.move(str(staged), destination)
            except Exception:
                backup.rename(destination)
                raise
            shutil.rmtree(backup)
        else:
            shutil.move(str(staged), destination)
    return destination


def _mask(lengths: np.ndarray) -> np.ndarray:
    width = int(lengths.max())
    return (np.arange(width)[None, :] < lengths[:, None]).astype(np.float32).reshape(-1, 1, width)


def _resolve_speed(style: VoiceStyle, override: float | None) -> float:
    """Use an explicit speed, then voice metadata, then the existing default."""
    value = style.metadata.get("recommended_speed", 1.05) if override is None else override
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Supertonic3Error("voice recommended_speed must be numeric")
    speed = float(value)
    if not np.isfinite(speed):
        raise Supertonic3Error("voice recommended_speed must be finite")
    return speed


def _resolve_seed(style: VoiceStyle, override: int | None) -> int:
    """Use an explicit seed, then voice metadata, then the deterministic default."""
    value = style.metadata.get("recommended_seed", 0) if override is None else override
    if isinstance(value, bool) or not isinstance(value, int):
        raise Supertonic3Error("voice recommended_seed must be an integer")
    if not 0 <= value <= np.iinfo(np.uint32).max:
        raise Supertonic3Error("voice recommended_seed must be between 0 and 2^32-1")
    return value


class UnicodeIndexer:
    """Minimal multilingual text processor for the public Supertonic 3 indexer."""

    _spaces = re.compile(r"\s+")

    def __init__(self, indexer_path: Path) -> None:
        parsed = json.loads(indexer_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, list) or not parsed:
            raise Supertonic3Error("unicode_indexer.json must be a non-empty list")
        self.indexer = parsed

    def encode(self, text: str, language: str) -> tuple[np.ndarray, np.ndarray]:
        if language not in LANGUAGES:
            raise Supertonic3Error(f"unsupported Supertonic 3 language: {language}")
        cleaned = self._spaces.sub(" ", normalize("NFKD", text).strip())
        if not cleaned:
            raise Supertonic3Error("text is empty after normalization")
        if cleaned[-1] not in ".!?;:,\"')]}…。":
            cleaned += "."
        wrapped = f"<{language}>{cleaned}</{language}>"
        values = [ord(character) for character in wrapped]
        if any(value >= len(self.indexer) or self.indexer[value] == -1 for value in values):
            unsupported = sorted({character for character, value in zip(wrapped, values) if value >= len(self.indexer) or self.indexer[value] == -1})
            raise Supertonic3Error(f"text contains unsupported characters: {unsupported!r}")
        ids = np.asarray([[self.indexer[value] for value in values]], dtype=np.int64)
        return ids, _mask(np.asarray([ids.shape[-1]], dtype=np.int64))


class Supertonic3Runtime:
    """Strict public ONNX inference for the one supported model revision."""

    def __init__(self, model_dir: str | Path, providers: list[str] | None = None) -> None:
        root = Path(model_dir)
        missing = [str(path) for path in required_model_paths(root) if not path.is_file()]
        if missing:
            raise Supertonic3Error("missing model files; run doctor --download-model: " + ", ".join(missing))
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise Supertonic3Error("onnxruntime is required for synthesis") from exc
        self.model_dir = root
        self.config = json.loads((root / "onnx/tts.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.config["ae"]["sample_rate"])
        self.indexer = UnicodeIndexer(root / "onnx/unicode_indexer.json")
        available = ort.get_available_providers()
        selected = providers or ["CPUExecutionProvider"]
        selected = [provider for provider in selected if provider in available] or ["CPUExecutionProvider"]
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.providers = selected
        self.dp = ort.InferenceSession(root / "onnx/duration_predictor.onnx", options, providers=selected)
        self.text_encoder = ort.InferenceSession(root / "onnx/text_encoder.onnx", options, providers=selected)
        self.vector_estimator = ort.InferenceSession(root / "onnx/vector_estimator.onnx", options, providers=selected)
        self.vocoder = ort.InferenceSession(root / "onnx/vocoder.onnx", options, providers=selected)

    def load_voice(self, voice: str | Path) -> VoiceStyle:
        candidate = Path(voice)
        if candidate.is_file():
            return load_voice_style(candidate)
        return load_voice_style(self.model_dir / VOICE_PREFIX / f"{voice}.json")

    def prepare_text(self, text: str, language: str) -> tuple[np.ndarray, np.ndarray]:
        return self.indexer.encode(text, language)

    def duration(self, text_ids: np.ndarray, style: VoiceStyle, text_mask: np.ndarray, speed: float) -> np.ndarray:
        if not 0.7 <= speed <= 2.0:
            raise Supertonic3Error("speed must be between 0.7 and 2.0")
        duration, *_ = self.dp.run(None, {"text_ids": text_ids, "style_dp": style.style_dp, "text_mask": text_mask})
        return np.asarray(duration, dtype=np.float32) / speed

    def _noisy_latent(self, duration: np.ndarray, seed: int | None) -> tuple[np.ndarray, np.ndarray]:
        autoencoder = self.config["ae"]
        # The vector estimator consumes compressed TTL channels (24 * 6 = 144),
        # not the autoencoder's uncompressed 24-channel dimension.
        latent_width = int(self.config["ttl"]["latent_dim"]) * int(self.config["ttl"]["chunk_compress_factor"])
        # Match the official Supertonic SDK: temporal latent chunks use the
        # TTL compression factor.  The AE factor describes a different axis;
        # using it here makes the latent roughly 6x too long for Supertonic 3
        # and trimming the vocoder output then keeps only the start of speech.
        chunk = int(autoencoder["base_chunk_size"]) * int(
            self.config["ttl"]["chunk_compress_factor"]
        )
        samples = np.maximum((duration * self.sample_rate).astype(np.int64), 1)
        latent_lengths = (samples + chunk - 1) // chunk
        max_length = int(latent_lengths.max())
        generator = np.random.default_rng(seed)
        latent = generator.standard_normal((len(duration), latent_width, max_length), dtype=np.float32)
        mask = _mask(latent_lengths)
        return latent * mask, mask

    def synthesize(self, text: str, voice: str | Path | VoiceStyle, language: str = "ko", *, steps: int = 8, speed: float | None = None, seed: int | None = None) -> tuple[np.ndarray, float]:
        if steps < 1:
            raise Supertonic3Error("steps must be positive")
        style = voice if isinstance(voice, VoiceStyle) else self.load_voice(voice)
        resolved_speed = _resolve_speed(style, speed)
        resolved_seed = _resolve_seed(style, seed)
        text_ids, text_mask = self.prepare_text(text, language)
        duration = self.duration(text_ids, style, text_mask, resolved_speed)
        noisy, latent_mask = self._noisy_latent(duration, resolved_seed)
        text_embedding, *_ = self.text_encoder.run(None, {"text_ids": text_ids, "style_ttl": style.style_ttl, "text_mask": text_mask})
        total = np.full((1,), steps, dtype=np.float32)
        current = noisy
        for step in range(steps):
            current, *_ = self.vector_estimator.run(None, {"noisy_latent": current, "text_emb": text_embedding, "style_ttl": style.style_ttl, "text_mask": text_mask, "latent_mask": latent_mask, "current_step": np.full((1,), step, dtype=np.float32), "total_step": total})
        waveform, *_ = self.vocoder.run(None, {"latent": current})
        waveform = np.asarray(waveform, dtype=np.float32).squeeze()
        return waveform[: int(self.sample_rate * float(duration[0]))], float(duration[0])
