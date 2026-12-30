"""voices/*.wav -> Supertonic-3 style JSON, one JSON per recording.

The only voice input is a WAV file. The built-in presets are used internally as
starting points for the identity search; they are never exposed to callers.

The standard builder is core/clone_voice.py: the WavLM-gradient clone
(vendor/supertonic-embed), called by resolve_style when a recording has no style
JSON yet. build_style(mode="fast") is the older ECAPA preset-blend search.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "supertonic-3"
VOICE_DIR = ROOT / "voices"
DEFAULT_VOICE_NAME = "F1"
DEFAULT_VOICE = VOICE_DIR / f"{DEFAULT_VOICE_NAME}.wav"
ECAPA_DIR = ROOT / "models" / "speechbrain-ecapa"
EMBED_SR = 16_000
PROBE_TEXT = "Bună ziua, mă numesc Decebal și locuiesc în București."
TTL_DIMS = (1, 50, 256)
DP_DIMS = (1, 8, 16)


class VoiceError(RuntimeError):
    """Raised when the reference WAV cannot be turned into a style."""


def style_path_for(reference: Path) -> Path:
    """Style cache of one recording, kept beside it: F1.wav -> F1.style.json."""
    return reference.with_suffix(".style.json")


def find_voice(name: str | Path) -> Path:
    """Resolve a voice name (F1) to its WAV in voices/; a WAV path is also accepted."""
    path = Path(name)
    if path.is_file():
        return path.resolve()
    if (ROOT / path).is_file():
        return (ROOT / path).resolve()
    candidate = VOICE_DIR / f"{path.stem}.wav"
    if candidate.is_file():
        return candidate.resolve()
    available = ", ".join(p.stem for p in sorted(VOICE_DIR.glob("*.wav")))
    raise VoiceError(f"unknown voice: {name} (available: {available})")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    samples, sample_rate = sf.read(path, dtype="float32")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if len(samples) == 0:
        raise VoiceError(f"empty audio: {path}")
    return samples, int(sample_rate)


def resample(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return samples
    try:
        import torch
        import torchaudio

        wave = torch.from_numpy(samples).unsqueeze(0)
        return torchaudio.functional.resample(wave, source_sr, target_sr).squeeze(0).numpy()
    except ImportError:
        length = int(round(len(samples) * target_sr / source_sr))
        if length <= 0:
            return samples
        source = np.linspace(0.0, len(samples) - 1, len(samples))
        target = np.linspace(0.0, len(samples) - 1, length)
        return np.interp(target, source, samples).astype(np.float32)


class SpeakerEmbedder:
    """SpeechBrain ECAPA-TDNN speaker embedding, downloaded once into models/speechbrain-ecapa/."""

    def __init__(self) -> None:
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise VoiceError(
                "torch, torchaudio and speechbrain are required for voice cloning. "
                f"Use this project's interpreter: {ROOT / '.venv' / 'Scripts' / 'python.exe'}"
            ) from exc
        self.torch = torch
        try:
            from speechbrain.utils.fetching import LocalStrategy
            strategy = {"local_strategy": LocalStrategy.COPY}
        except ImportError:
            strategy = {}
        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(ECAPA_DIR),
            run_opts={"device": "cpu"},
            **strategy,
        )
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def embed(self, samples_16k: np.ndarray) -> np.ndarray:
        wave = self.torch.from_numpy(np.asarray(samples_16k, dtype=np.float32)).unsqueeze(0)
        with self.torch.no_grad():
            embedding = self.encoder.encode_batch(wave).squeeze()
        return np.asarray(embedding, dtype=np.float32)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / denominator)


def preset_paths() -> list[Path]:
    return sorted((MODEL_DIR / "voice_styles").glob("*.json"))


def blend(pairs: list[tuple[np.ndarray, np.ndarray]], weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted blend of (style_ttl, style_dp) pairs; weights are normalized."""
    total = float(sum(weights))
    if total <= 0:
        raise VoiceError("blend weights must sum to a positive value")
    normalized = [w / total for w in weights]
    ttl = sum(w * pair[0] for w, pair in zip(normalized, pairs))
    dp = sum(w * pair[1] for w, pair in zip(normalized, pairs))
    return np.asarray(ttl, dtype=np.float32), np.asarray(dp, dtype=np.float32)


def save_style(path: Path, ttl: np.ndarray, dp: np.ndarray, metadata: dict) -> Path:
    ttl = np.asarray(ttl, dtype=np.float32)
    dp = np.asarray(dp, dtype=np.float32)
    if ttl.shape != TTL_DIMS or dp.shape != DP_DIMS:
        raise VoiceError(f"bad style shape: ttl={ttl.shape} dp={dp.shape}")
    if not np.isfinite(ttl).all() or not np.isfinite(dp).all():
        raise VoiceError("style tensors contain NaN or Inf")
    document = {
        "style_ttl": {"data": ttl.tolist(), "dims": list(TTL_DIMS), "type": "float32"},
        "style_dp": {"data": dp.tolist(), "dims": list(DP_DIMS), "type": "float32"},
        "metadata": metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _similarity(engine, ttl: np.ndarray, dp: np.ndarray, reference_embedding: np.ndarray, steps: int) -> float:
    style = engine.style_from_json(_temp_style(engine, ttl, dp))
    wav, _ = engine.speak(PROBE_TEXT, style, steps=steps)
    embedding = _get_embedder().embed(resample(wav, engine.sample_rate, EMBED_SR))
    return cosine(reference_embedding, embedding)


def _temp_style(engine, ttl: np.ndarray, dp: np.ndarray) -> Path:
    path = ROOT / "voices" / ".candidate.style.json"
    save_style(path, ttl, dp, {"temporary": True})
    return path


_embedder: SpeakerEmbedder | None = None


def _get_embedder() -> SpeakerEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = SpeakerEmbedder()
    return _embedder


def build_style(engine, reference: Path = DEFAULT_VOICE, output: Path | None = None,
                mode: str = "fast", top_k: int = 4, weights=(0.25, 0.5, 0.75),
                probe_steps: int = 8) -> dict:
    """Derive a style from the reference WAV and cache it as JSON (default: beside the WAV)."""
    if not reference.is_file():
        raise VoiceError(f"missing reference voice: {reference}")
    if output is None:
        output = style_path_for(reference)
    started = time.perf_counter()
    embedder = _get_embedder()
    samples, sample_rate = read_mono(reference)
    reference_embedding = embedder.embed(resample(samples, sample_rate, EMBED_SR))

    presets = [(path.stem, engine.style_from_json(path)) for path in preset_paths()]
    if not presets:
        raise VoiceError(f"no preset styles found in {MODEL_DIR / 'voice_styles'}")

    scored = []
    for name, style in presets:
        wav, _ = engine.speak(PROBE_TEXT, style)
        embedding = embedder.embed(resample(wav, engine.sample_rate, EMBED_SR))
        scored.append((cosine(reference_embedding, embedding), name, style.ttl, style.dp))
    scored.sort(key=lambda item: -item[0])
    best = scored[0]

    if mode == "fast":
        pool = scored[:top_k]
        for i, (_, first_name, ttl_a, dp_a) in enumerate(pool):
            for j, (_, second_name, ttl_b, dp_b) in enumerate(pool):
                if i == j:
                    continue
                for weight in weights:
                    ttl, dp = blend([(ttl_a, dp_a), (ttl_b, dp_b)], [weight, 1.0 - weight])
                    similarity = _similarity(engine, ttl, dp, reference_embedding, probe_steps)
                    if similarity > best[0]:
                        best = (similarity, f"{first_name}+{second_name}@{weight}", ttl, dp)
    elif mode != "nearest":
        raise VoiceError(f"unknown mode: {mode}")

    metadata = {
        "source_wav": reference.name,
        "source_sha256": file_sha256(reference),
        "algorithm": mode,
        "recipe": best[1],
        "probe_text": PROBE_TEXT,
        "probe_similarity": round(best[0], 4),
        "preset_ranking": [(name, round(sim, 4)) for sim, name, _, _ in scored],
        "seconds": round(time.perf_counter() - started, 1),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_style(output, best[2], best[3], metadata)
    (ROOT / "voices" / ".candidate.style.json").unlink(missing_ok=True)
    return {"style_path": str(output), "recipe": best[1], "similarity": round(best[0], 4), "metadata": metadata}


def similarity_for_reference(reference: Path, ttl: np.ndarray, dp: np.ndarray, steps: int = 8) -> float:
    """ECAPA cosine similarity between the reference WAV and this style's voice."""
    from core.engine import DecebalTTS

    engine = DecebalTTS(total_steps=steps)
    embedder = _get_embedder()
    samples, sample_rate = read_mono(reference)
    reference_embedding = embedder.embed(resample(samples, sample_rate, EMBED_SR))
    wav, _ = engine.speak(PROBE_TEXT, engine.style_from_json(_temp_style(engine, ttl, dp)), steps=steps)
    return cosine(reference_embedding, embedder.embed(resample(wav, engine.sample_rate, EMBED_SR)))


def stamp_style(path: Path, reference: Path, algorithm: str, extra: dict | None = None) -> dict:
    """Add provenance metadata so resolve_style accepts this JSON as its recording's style."""
    document = json.loads(path.read_text(encoding="utf-8"))
    metadata = dict(document.get("metadata") or {})
    metadata.update({
        "source_wav": reference.name,
        "source_sha256": file_sha256(reference),
        "algorithm": algorithm,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    if extra:
        metadata.update(extra)
    document["metadata"] = metadata
    path.write_text(json.dumps(document), encoding="utf-8")
    return metadata


def nearest_preset(reference: Path = DEFAULT_VOICE, probe_steps: int = 6):
    """Preset JSON whose synthesized voice is closest to the reference recording."""
    from core.engine import DecebalTTS

    engine = DecebalTTS(total_steps=probe_steps)
    embedder = _get_embedder()
    samples, sample_rate = read_mono(reference)
    reference_embedding = embedder.embed(resample(samples, sample_rate, EMBED_SR))
    best: tuple[float, Path] | None = None
    for path in preset_paths():
        wav, _ = engine.speak(PROBE_TEXT, engine.style_from_json(path), steps=probe_steps)
        similarity = cosine(reference_embedding, embedder.embed(resample(wav, engine.sample_rate, EMBED_SR)))
        if best is None or similarity > best[0]:
            best = (similarity, path)
    if best is None:
        raise VoiceError(f"no preset styles found in {MODEL_DIR / 'voice_styles'}")
    return best[1]


def resolve_style(engine, reference: Path = DEFAULT_VOICE, style_path: Path | None = None,
                  verbose: bool = True, gpu: bool = False, quality: str = "high"):
    """Return the style of one recording, cloning it when the cache is missing or stale.

    A clone follows the caller's device (gpu) and training budget (quality).
    """
    if not reference.is_file():
        raise VoiceError(f"missing reference voice: {reference}")
    if style_path is None:
        style_path = style_path_for(reference)
    digest = file_sha256(reference)
    if style_path.is_file():
        try:
            metadata = json.loads(style_path.read_text(encoding="utf-8")).get("metadata", {})
        except (json.JSONDecodeError, OSError):
            metadata = {}
        if metadata.get("source_sha256") == digest:
            return engine.style_from_json(style_path)
    from core.clone_voice import clone_voices

    report = clone_voices([reference], verbose=verbose, gpu=gpu, quality=quality)[0]
    if verbose:
        print(f"voice cloned from {reference.name} (device={report.get('device')}, "
              f"quality={report.get('quality')}): base preset {report['base_preset']} "
              f"loss={report['loss']} steps={report['steps']}")
    return engine.style_from_json(style_path)
