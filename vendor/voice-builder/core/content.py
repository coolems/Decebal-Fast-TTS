"""Transcript-based intelligibility gates for generated speech."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
from unicodedata import normalize


class ContentVerificationError(RuntimeError):
    """Raised when a content gate cannot be evaluated safely."""


def normalize_transcript(text: str) -> str:
    """Normalize text for Korean-friendly, spacing-insensitive character scoring."""
    normalized = normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def edit_distance(left: str, right: str) -> int:
    """Return Levenshtein distance using memory proportional to the shorter input."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(expected: str, recognized: str) -> float:
    expected_normalized = normalize_transcript(expected)
    recognized_normalized = normalize_transcript(recognized)
    if not expected_normalized:
        raise ContentVerificationError("expected transcript is empty after normalization")
    return edit_distance(expected_normalized, recognized_normalized) / len(expected_normalized)


@dataclass(frozen=True)
class ContentGateResult:
    expected: str
    recognized: str
    expected_normalized: str
    recognized_normalized: str
    character_error_rate: float
    maximum_character_error_rate: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def assess_transcript(expected: str, recognized: str, maximum_cer: float) -> ContentGateResult:
    if not 0.0 <= maximum_cer <= 1.0:
        raise ContentVerificationError("maximum CER must be between 0 and 1")
    expected_normalized = normalize_transcript(expected)
    recognized_normalized = normalize_transcript(recognized)
    rate = character_error_rate(expected, recognized)
    return ContentGateResult(
        expected=expected,
        recognized=recognized,
        expected_normalized=expected_normalized,
        recognized_normalized=recognized_normalized,
        character_error_rate=rate,
        maximum_character_error_rate=maximum_cer,
        passed=rate <= maximum_cer,
    )


class Transcriber(Protocol):
    backend: str

    def transcribe(self, audio: str | Path, language: str = "ko") -> str: ...


class WhisperTranscriber:
    """Local OpenAI Whisper adapter with explicit model-download permission."""

    def __init__(
        self,
        model: str = "small",
        *,
        model_cache: str | Path = Path("models") / "whisper",
        device: str = "cpu",
        allow_download: bool = False,
    ) -> None:
        try:
            import whisper
        except ImportError as exc:
            raise ContentVerificationError(
                "install the asr extra before running content verification"
            ) from exc
        if model.endswith(".en"):
            raise ContentVerificationError("English-only Whisper models cannot verify Korean")
        cache = Path(model_cache)
        local_checkpoint = Path(model)
        if local_checkpoint.is_file():
            load_target = str(local_checkpoint)
        else:
            cached_checkpoint = cache / f"{model}.pt"
            if not cached_checkpoint.is_file() and not allow_download:
                raise ContentVerificationError(
                    f"Whisper model {model!r} is not present at {cached_checkpoint}; "
                    "use --download-asr-model for an explicit first download"
                )
            load_target = model
        cache.mkdir(parents=True, exist_ok=True)
        self.model = whisper.load_model(load_target, device=device, download_root=str(cache))
        self.backend = f"openai-whisper/{model}"

    def transcribe(self, audio: str | Path, language: str = "ko") -> str:
        result = self.model.transcribe(
            str(audio),
            language=language,
            task="transcribe",
            fp16=False,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        text = result.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ContentVerificationError(f"{self.backend} returned an empty transcript")
        return text.strip()


def verify_audio_content(
    transcriber: Transcriber,
    audio: str | Path,
    expected: str,
    *,
    language: str = "ko",
    maximum_cer: float = 0.1,
) -> ContentGateResult:
    return assess_transcript(expected, transcriber.transcribe(audio, language), maximum_cer)
