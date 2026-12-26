"""Supertonic-3 runtime for Decebal-Fast-TTS.

There is no voice selector here: the voice comes from voices/voice.wav and is
turned into a style object by voice.py. This module only runs the model.

speak(..., natural=True) is the sentence loop used by speak.py: every sentence
is synthesized with a fixed seed, slowed down when its syllable rate is above
the line's pace, and joined with a 350 ms pause.
natural=False keeps the single-pass call used by the voice.py probes.
DecebalTTS(gpu=True) runs the ONNX sessions on CUDA instead of the CPU.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from supertonic import TTS
from supertonic.core import Style

from text_utils import count_syllables, split_sentences

MODEL_DIR = Path(__file__).resolve().parent / "model"
LANGUAGE = "ro"

# Micro-pause tightening: the model leaves a 30-80 ms dip around "si" inside
# numbers ("treizeci ... si ... patru"). Gaps inside this window are cut to
# _GAP_KEEP_MS so the number runs in one breath; longer pauses are left alone.
_GAP_LEVEL_DB = -30.0    # a 5 ms frame this far below the loudest frame is silence
_GAP_MIN_MS = 20.0       # shorter dips are ordinary consonants
_GAP_MAX_MS = 1.0      # longer pauses are punctuation, kept
_GAP_SI_MAX_MS = 400.0   # ...unless they sit in front of "si" (a long [ʃ]), then they are cut too
_GAP_KEEP_MS = 28.0      # length a tightened gap is left with
_GAP_KEEP_SI_MS = 14.0   # same, for the gap in front of "si" (long [ʃ] after the gap)
_GAP_FADE_MS = 4.0       # crossfade at the cut
_GAP_FRAME_MS = 5.0
_FRICATIVE_HI = 0.45     # a frame whose spectrum is this much above 2 kHz is a fricative
_FRICATIVE_MIN_MS = 80.0 # a fricative at least this long after a gap is the "ș" of "și"
_FRICATIVE_BEFORE_MIN_MS = 50.0  # a fricative run this long before a gap is the "și" itself: the gap is after it
_PAUSE_MIN_MS = 800.0    # a gap this long is a sentence-level pause
_PAUSE_KEEP_MS = 350.0   # ...cut down to this when sentences are joined

# Sentence loop (natural=True)
DEFAULT_SEED = 1000
_SEED_STEP = 100           # seed per sentence inside a line
_RATE_LIMIT = 6.0          # syllables/s above this is too fast, whatever the median
_RATE_MEDIAN_FACTOR = 1.08 # ...or this much faster than the line's median
_RATE_TARGET = 0.97        # slowed sentences aim just below the limit
_MIN_SPEED = 0.70
_TRIM_MARGIN_MS = 15.0
_EDGE_FADE_MS = 5.0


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
    A gap of _PAUSE_MIN_MS or more (a sentence-level pause) is cut to _PAUSE_KEEP_MS.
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
        keep_ms = 0.0
        if i > 0 and j < count and length_ms >= _PAUSE_MIN_MS:
            keep_ms = _PAUSE_KEEP_MS           # long sentence pause: one normal beat
        elif i > 0 and j < count and _GAP_MIN_MS <= length_ms <= _GAP_SI_MAX_MS:
            fricative = j
            while fricative < count and not silent[fricative] and high[fricative] > _FRICATIVE_HI:
                fricative += 1
            before = i - 1
            while before >= 0 and not silent[before] and high[before] > _FRICATIVE_HI:
                before -= 1
            fric_before_ms = (i - 1 - before) * _GAP_FRAME_MS
            if (fricative - j) * _GAP_FRAME_MS >= _FRICATIVE_MIN_MS:
                keep_ms = _GAP_KEEP_MS if fric_before_ms >= _FRICATIVE_BEFORE_MIN_MS else _GAP_KEEP_SI_MS
            elif length_ms <= _GAP_MAX_MS:
                keep_ms = _GAP_KEEP_MS             # ordinary short dip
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


def _trim_silence(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Cut the leading/trailing silence of one sentence take (15 ms margin, 5 ms edge fade)."""
    frame = max(1, int(sample_rate * _GAP_FRAME_MS / 1000.0))
    count = len(samples) // frame
    if count < 2:
        return samples
    blocks = samples[: count * frame].astype(np.float64).reshape(count, frame)
    level = 20.0 * np.log10(np.sqrt(np.mean(blocks ** 2, axis=1)) + 1e-9)
    loud = np.where(level > level.max() + _GAP_LEVEL_DB)[0]
    if loud.size == 0:
        return samples
    margin = int(sample_rate * _TRIM_MARGIN_MS / 1000.0)
    start = max(0, int(loud[0]) * frame - margin)
    end = min(len(samples), (int(loud[-1]) + 1) * frame + margin)
    out = samples[start:end].astype(np.float32).copy()
    fade = min(int(sample_rate * _EDGE_FADE_MS / 1000.0), len(out) // 2)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def _use_gpu() -> list:
    """Check CUDA, preload the nvidia DLLs and return the provider list for the sessions.

    cuDNN is put on its heuristic search (cudnn_conv_algo_search=DEFAULT): the
    EXHAUSTIVE default picks a depthwise-conv kernel that is 3.5x slower on this
    model (480 -> 137 ms per denoising step, measured on the RTX 5090).
    """
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            "--gpu needs the onnxruntime-gpu package: CUDAExecutionProvider is not available"
        )
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        preload()
    return [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}), "CPUExecutionProvider"]


def _cuda_sessions(providers: list) -> tuple:
    """The four supertonic ONNX sessions on CUDA (replaces the CPU ones TTS builds)."""
    import onnxruntime as ort
    from supertonic.config import (DP_ONNX_REL_PATH, TEXT_ENC_ONNX_REL_PATH,
                                   VECTOR_EST_ONNX_REL_PATH, VOCODER_ONNX_REL_PATH)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    paths = (DP_ONNX_REL_PATH, TEXT_ENC_ONNX_REL_PATH, VECTOR_EST_ONNX_REL_PATH, VOCODER_ONNX_REL_PATH)
    return tuple(ort.InferenceSession(str(MODEL_DIR / rel), sess_options=opts, providers=providers)
                 for rel in paths)


class DecebalTTS:
    """Supertonic-3 (ONNX, local) driven by one custom voice style."""

    def __init__(self, total_steps: int = 10, speed: float = 1.0, silence_duration: float = 0.3,
                 tighten_gaps: bool = True, gpu: bool = False):
        providers = _use_gpu() if gpu else None
        self.engine = TTS(model="supertonic-3", model_dir=MODEL_DIR, auto_download=False)
        if providers is not None:
            model = self.engine.model
            (model.dp_ort, model.text_enc_ort,
             model.vector_est_ort, model.vocoder_ort) = _cuda_sessions(providers)
        self.gpu = gpu
        self.sample_rate = self.engine.sample_rate
        self.total_steps = total_steps
        self.speed = speed
        self.silence_duration = silence_duration
        self.tighten_gaps = tighten_gaps
        self.last_report: list[dict] = []

    def style_from_json(self, path: Path) -> Style:
        """Load a Supertonic-3 style JSON produced by voice.py or train_voice.py."""
        return self.engine.get_voice_style_from_path(path)

    def _synth_sentence(self, sentence: str, style: Style, steps: int | None, seed: int,
                        speed: float) -> np.ndarray:
        """One sentence take: fixed seed, no chunk silence, edges trimmed."""
        np.random.seed(seed)
        wav, _ = self.engine.synthesize(
            text=sentence,
            voice_style=style,
            lang=LANGUAGE,
            total_steps=self.total_steps if steps is None else steps,
            speed=speed,
            silence_duration=0.0,
        )
        samples = np.asarray(wav, dtype=np.float32).reshape(-1)
        return _trim_silence(samples, self.sample_rate)

    def speak(self, text: str, style: Style, steps: int | None = None, *, natural: bool = False,
              seed: int | None = None, adapt: bool = False
              ) -> tuple[np.ndarray, float]:
        """Synthesize one Romanian string. Returns (float32 mono samples, seconds).

        natural=True: per-sentence loop with fixed seeds and optional speed
        adaptation (adapt). natural=False: one synthesize() call for the whole
        text (voice.py probes).
        """
        if natural:
            return self._speak_natural(text, style, steps, seed, adapt)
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


    def _speak_natural(self, text: str, style: Style, steps: int | None, seed: int | None,
                       adapt: bool) -> tuple[np.ndarray, float]:
        sentences = split_sentences(text)
        if not sentences:
            raise ValueError("no text to speak")
        base = DEFAULT_SEED if seed is None else int(seed)
        takes = []
        for i, sentence in enumerate(sentences):
            take = {
                "text": sentence,
                "seed": base + i * _SEED_STEP,
                "speed": self.speed,
                "syllables": count_syllables(sentence),
                "attempts": 1,
            }
            take["samples"] = self._synth_sentence(sentence, style, steps, take["seed"], self.speed)
            take["rate"] = take["syllables"] / (len(take["samples"]) / self.sample_rate)
            takes.append(take)

        if adapt:
            self._adapt_speed(takes, style, steps)

        pieces = []
        pad = np.zeros(int(self.sample_rate * _PAUSE_KEEP_MS / 1000.0), dtype=np.float32)
        for i, take in enumerate(takes):
            if i:
                pieces.append(pad)
            samples = take["samples"]
            pieces.append(_tighten_gaps(samples, self.sample_rate) if self.tighten_gaps else samples)
        out = np.concatenate(pieces).astype(np.float32)
        self.last_report = [
            {"text": t["text"], "speed": t["speed"], "rate": round(t["rate"], 2),
             "seconds": round(len(t["samples"]) / self.sample_rate, 2),
             "attempts": t["attempts"]}
            for t in takes
        ]
        return out, len(out) / self.sample_rate

    def _adapt_speed(self, takes: list[dict], style: Style, steps: int | None) -> None:
        """Slow down sentences whose syllable rate is above the line's pace."""
        median = float(np.median([t["rate"] for t in takes]))
        limit = min(median * _RATE_MEDIAN_FACTOR, _RATE_LIMIT)
        target = limit * _RATE_TARGET
        for take in takes:
            if take["rate"] <= limit:
                continue
            speed = self.speed
            for _ in range(2):
                speed = max(_MIN_SPEED, round(speed * target / take["rate"], 3))
                if speed >= self.speed:
                    break
                samples = self._synth_sentence(take["text"], style, steps, take["seed"], speed)
                take["samples"], take["speed"] = samples, speed
                take["rate"] = take["syllables"] / (len(samples) / self.sample_rate)
                take["attempts"] += 1
                if take["rate"] <= limit:
                    break
