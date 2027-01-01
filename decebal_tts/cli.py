"""Decebal Fast TTS command line.

Speak text in a cloned voice. The text is first passed through the
runtime addons (addons/math_addon.py, addons/text_conversion_addon.py,
addons/filter_addon.py, in that order) so math symbols and written
forms become spoken Romanian words, then synthesized with the
zero-shot voice-clone engine.

Two input modes:
  --text "Bună." --output out.wav        one string -> one WAV
  --text-file my_text.txt                sentences -> line_01.wav, line_02.wav
                                         in the folder of the text file
                                         (or --outdir; --no_split = one WAV)

CPU is the default and always uses every available CPU thread (no
--threads option). --gpu switches to CUDA (float16). On first use a
voice is prepared from voices/<VOICE>.wav (trimmed to a 3-10 s
continuous-speech window at 24 kHz mono, -1 dBFS peak, written to
voices/clones/<VOICE>_ref.wav) and cloned, then cached as
voices/<VOICE>_voice_clone.pt; later runs load the cache.

Model: --model picks a Hugging Face id or a local snapshot folder.
Default is k2-fsa/OmniVoice (interim only — its weights are CC-BY-NC;
replace with a locally trained checkpoint, see README). The model is
loaded with load_asr=False, so Whisper is never loaded unless a fresh
clone needs an automatic transcript (supply --ref_text to skip it).
"""
from __future__ import annotations

import argparse
import glob
import logging
import os
import re
import sys
import time

# NOTE: heavy imports (torch, soundfile, decebal_tts) are done lazily
# inside main(), AFTER parse_args() — so `python speak.py --help` is
# instant. Thread env vars are set in main() before torch is imported.

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOICES_DIR = os.path.join(ROOT, "voices")
CLONES_DIR = os.path.join(VOICES_DIR, "clones")
DEFAULT_MODEL_ID = "k2-fsa/OmniVoice"
DEFAULT_LANGUAGE = "ro"
DEFAULT_PAUSE = 0.35  # seconds of silence joined between sentences
_VOICE_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def apply_addons(text: str, enabled: bool = True) -> str:
    """Math -> TextConversion -> Filter, the same order as the old speak.py."""
    if not enabled:
        return text
    from addons.filter_addon import FilterAddon
    from addons.math_addon import MathAddon
    from addons.text_conversion_addon import TextConversionAddon

    return FilterAddon().transform(
        TextConversionAddon().transform(MathAddon().transform(text))
    )


_SENTENCE_END = None


def split_sentences(text: str) -> list[str]:
    """Split into sentences at . : ; ! ? … (keeps the terminator with the part)."""
    import re

    global _SENTENCE_END
    if _SENTENCE_END is None:
        _SENTENCE_END = re.compile(r"(?<=[.:;!?\u2026])\s+")
    clean = " ".join(text.split())
    return [p.strip() for p in _SENTENCE_END.split(clean) if p.strip()]


def _find_local_snapshot(model_id: str) -> str | None:
    """Newest cached HF snapshot dir for model_id, or None (pure stdlib)."""
    if "/" not in model_id or os.path.isdir(model_id):
        return None
    hub_cache = os.path.expanduser(
        os.path.join("~", ".cache", "huggingface", "hub",
                     "models--" + model_id.replace("/", "--"))
    )
    snapshots = glob.glob(os.path.join(hub_cache, "snapshots", "*"))
    if not snapshots:
        return None
    snapshots.sort(key=os.path.getmtime, reverse=True)
    return snapshots[0]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Decebal Fast TTS: generate speech in a cloned voice (Romanian)."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to synthesize (one WAV).")
    source.add_argument("--text-file", help="Text file: one WAV per sentence "
                        "(line_01.wav ... in the text file's folder).")
    parser.add_argument("--output", default=None,
                        help="Output WAV path (required with --text).")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Folder for line_NN.wav when using --text-file "
                             "(default: the folder of --text-file).")
    parser.add_argument("--no_split", action="store_true",
                        help="With --text-file: speak the whole file as one part.")
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE,
                        help="Silence inserted between sentences when a single "
                             "part holds several sentences (default 0.35). "
                             "Per-sentence files are written separately.")
    parser.add_argument("--no-addons", action="store_true",
                        help="Skip the math / text-conversion / filter addons.")
    parser.add_argument("--voice", default="M4", help="Voice id (e.g. M4, F1). Default: M4")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (CUDA). Default: CPU.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Speaking speed factor; >1.0 faster, <1.0 slower. Default: 1.0")
    parser.add_argument("--num_steps", "--num_step", dest="num_steps", type=int,
                        default=18,
                        help="Iterative decoding steps (default 18). Lower = faster "
                             "but lower quality; minimum 2 (super fast, super low "
                             "quality). Use 32 for full quality.")
    parser.add_argument("--guidance_scale", type=float, default=2.0,
                        help="Classifier-free guidance scale (default 2.0).")
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"],
                        help="Attention implementation (default sdpa).")
    parser.add_argument("--dtype", default="auto",
                        choices=["auto", "float32", "float16", "bfloat16"],
                        help="Model precision. 'auto' (default): float16 on GPU, "
                             "float32 on CPU (CPU half precision is far slower).")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID,
                        help="Hugging Face model id or local snapshot folder. "
                             "Default: k2-fsa/OmniVoice (CC-BY-NC, interim). "
                             "Point at a locally trained checkpoint for a "
                             "commercially free setup.")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE,
                        help="Language id (default: ro).")
    parser.add_argument("--ref_text", default=None,
                        help="Transcript of the prepared reference audio (the "
                             "3-10 s clip cut from voices/<VOICE>.wav). Only used "
                             "on a first-time clone; supplying it skips Whisper ASR.")
    parser.add_argument("--rebuild", action="store_true",
                        help="Discard the cached voice prompt and re-clone.")
    parser.add_argument("--verbose", action="store_true",
                        help="Log each sentence as it is generated.")
    return parser.parse_args(argv)


# Reference-prep spec (previously convert_voices.py): mono, 24 kHz,
# 3-10 s of continuous speech, ~100 ms of edge silence, -1 dBFS peak.
REF_MAX_SEC = 10.0
REF_MIN_SEC = 3.0
REF_SR = 24000


def _frame_rms(data, sr, frame=0.1):
    import numpy as np

    n = int(sr * frame)
    m = len(data) // n
    return np.array([np.sqrt(np.mean(data[i * n:(i + 1) * n] ** 2)) for i in range(m)])


def _nonsilent_ranges(data, sr, thresh=0.006, min_sil=0.3):
    """Return [(start_s, end_s)] speech ranges split on >=min_sil silence."""
    rms = _frame_rms(data, sr)
    ranges, start = [], None
    for i, v in enumerate(rms):
        if v >= thresh and start is None:
            start = i
        elif v < thresh and start is not None:
            ranges.append((start * 0.1, i * 0.1))
            start = None
    if start is not None:
        ranges.append((start * 0.1, len(rms) * 0.1))
    return ranges


def _pick_window(data, sr):
    """Longest speech range that is >=REF_MIN_SEC and <=REF_MAX_SEC (first 10 s fallback)."""
    if len(data) / sr <= REF_MAX_SEC:
        return 0.0, len(data) / sr
    ranges = _nonsilent_ranges(data, sr)
    best = None
    for start, end in ranges:
        if REF_MIN_SEC <= end - start <= REF_MAX_SEC and (best is None or end - start > best[1] - best[0]):
            best = (start, end)
    if best:
        return best
    if ranges and ranges[0][1] - ranges[0][0] >= REF_MIN_SEC:
        return ranges[0][0], min(ranges[0][0] + REF_MAX_SEC, ranges[0][1])
    return 0.0, REF_MAX_SEC


def _trim_edges(data, sr, keep=0.1):
    import numpy as np

    rms = _frame_rms(data, sr)
    idx = np.where(rms >= 0.006)[0]
    if len(idx) == 0:
        return data
    k = int(keep * 10)
    start = max(0, (idx[0] - k) * int(sr * 0.1))
    end = min(len(data), (idx[-1] + 1 + k) * int(sr * 0.1))
    return data[start:end]


def prepare_reference(voice: str) -> str:
    """Prepare voices/<VOICE>.wav into a clone-ready voices/clones/<VOICE>_ref.wav.

    Trims to a <=10 s continuous-speech window, trims edge silence,
    resamples to 24 kHz mono and normalizes the peak to -1 dBFS.
    Returns the prepared reference path; raises ValueError if the
    source has less than REF_MIN_SEC of speech.
    """
    import numpy as np
    import soundfile as sf

    src = os.path.join(VOICES_DIR, voice + ".wav")
    data, sr = sf.read(src, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    start, end = _pick_window(data, sr)
    clip = _trim_edges(data[int(start * sr):int(end * sr)], sr)
    if sr != REF_SR:  # actually resample (numpy linear interp; engine re-loads at 24 kHz anyway)
        x_old = np.arange(len(clip))
        x_new = np.linspace(0, len(clip) - 1, int(round(len(clip) * REF_SR / sr)))
        clip = np.interp(x_new, x_old, clip).astype(np.float32)
    if len(clip) / REF_SR < REF_MIN_SEC:
        raise ValueError(
            f"reference for voice '{voice}' has less than {REF_MIN_SEC:.0f} s of speech "
            f"({len(clip) / REF_SR:.2f} s after trimming) — use a longer recording."
        )
    peak = np.abs(clip).max()
    if peak > 0:
        clip = clip * (10 ** (-1.0 / 20.0) / peak)  # -1 dBFS peak
    os.makedirs(CLONES_DIR, exist_ok=True)
    out = os.path.join(CLONES_DIR, voice + "_ref.wav")
    sf.write(out, clip, REF_SR, subtype="PCM_16")
    logging.info("Prepared reference for voice '%s': %s (%.2f s @ %d Hz, "
                 "window %.1f-%.1f s) -> %s",
                 voice, src, len(clip) / REF_SR, REF_SR, start, end, out)
    return out


def _fail(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 1


def _resolve_ref_path(voice: str, prompt_path: str) -> str:
    """Resolve the reference WAV to clone from.

    Cached prompts are handled by the caller. Otherwise: prepare from
    voices/<VOICE>.wav when it exists, else fall back to an existing
    voices/clones/<VOICE>_ref.wav. Returns the ref path; raises
    FileNotFoundError (or ValueError from prepare_reference) when no
    source exists.
    """
    raw_path = os.path.join(VOICES_DIR, voice + ".wav")
    if os.path.exists(raw_path):
        return prepare_reference(voice)
    ref_path = os.path.join(CLONES_DIR, voice + "_ref.wav")
    if os.path.exists(ref_path):
        logging.info("Using existing prepared reference: %s", ref_path)
        return ref_path
    raise FileNotFoundError(
        f"no cloned voice prompt ({prompt_path}), no raw recording "
        f"({raw_path}) and no prepared reference ({ref_path}) found "
        f"for voice '{voice}'."
    )


def _load_prompt(model, voice: str, args, prompt_path: str, rebuild: bool):
    """Cached prompt, or a fresh clone (preparing the reference if needed)."""
    import decebal_tts as _pkg

    VoiceClonePrompt = _pkg.VoiceClonePrompt
    if not rebuild and os.path.exists(prompt_path):
        logging.info("Loading cached voice clone prompt: %s", prompt_path)
        return VoiceClonePrompt.load(prompt_path)
    ref_path = _resolve_ref_path(voice, prompt_path)
    logging.info("Cloning voice '%s' from %s ...", voice, ref_path)
    if args.ref_text:
        prompt = model.create_voice_clone_prompt(ref_audio=ref_path, ref_text=args.ref_text)
        logging.info("Using provided --ref_text, ASR skipped.")
    else:
        prompt = model.create_voice_clone_prompt(ref_audio=ref_path)
        logging.info("Auto-transcribed ref_text: %s", prompt.ref_text)
    prompt.save(prompt_path)
    logging.info("Saved voice clone prompt -> %s", prompt_path)
    return prompt


def _generate_one(model, prompt, text: str, args):
    """One utterance. Returns (samples, sample_rate)."""
    audio = model.generate(
        text=text,
        language=args.language,
        voice_clone_prompt=prompt,
        speed=args.speed,
        num_step=args.num_steps,
        guidance_scale=args.guidance_scale,
    )
    return audio[0], model.sampling_rate


def main(argv=None) -> int:
    start_time = time.time()
    args = parse_args(argv)

    # Lazy heavy imports — only after --help / validation. (The
    # `from decebal_tts import ...` import of this module itself is
    # guarded in __init__ below, so importing this module stays cheap.)
    # Thread env vars must be set BEFORE torch is imported.
    if not args.gpu:
        n_threads = os.cpu_count() or 1
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, str(n_threads))

    # Fail fast, before any heavy import.
    if args.text is not None and not args.output:
        return _fail("--output is required. Nothing was saved.")
    if args.speed <= 0:
        return _fail("--speed must be greater than 0.")
    if args.num_steps < 2:
        return _fail("--num_steps must be at least 2.")
    if args.guidance_scale < 0:
        return _fail("--guidance_scale must be >= 0.")
    if args.pause < 0:
        return _fail("--pause must be >= 0.")
    if not _VOICE_RE.match(args.voice):
        return _fail(f"invalid --voice '{args.voice}': use letters, digits, '-' or '_' only.")

    if args.text is not None:
        raw_texts = [args.text]
        out_paths = [args.output]
    else:
        if not os.path.isfile(args.text_file):
            return _fail(f"missing text file: {args.text_file}")
        with open(args.text_file, encoding="utf-8") as fh:
            whole = " ".join(fh.read().split())
        if not whole:
            return _fail(f"no text to speak in {args.text_file}")
        outdir = args.outdir or os.path.dirname(os.path.abspath(args.text_file))
        if args.no_split:
            raw_texts = [whole]
            out_paths = [os.path.join(outdir, "line_01.wav")]
        else:
            raw_texts = split_sentences(whole)
            out_paths = [os.path.join(outdir, f"line_{i + 1:02d}.wav")
                         for i in range(len(raw_texts))]

    texts = [apply_addons(t, enabled=not args.no_addons) for t in raw_texts]
    if any(not t for t in texts):
        return _fail("nothing left to speak after text processing.")

    prompt_path = os.path.join(VOICES_DIR, f"{args.voice}_voice_clone.pt")
    raw_path = os.path.join(VOICES_DIR, f"{args.voice}.wav")
    ref_path = os.path.join(CLONES_DIR, f"{args.voice}_ref.wav")
    if (not os.path.exists(prompt_path) or args.rebuild) \
            and not os.path.exists(raw_path) and not os.path.exists(ref_path):
        return _fail(
            f"no cloned voice prompt ({prompt_path}), no raw recording "
            f"({raw_path}) and no prepared reference ({ref_path}) found "
            f"for voice '{args.voice}'."
        )

    # Local snapshot first: no hub metadata / network check per run.
    # Do NOT force HF_HUB_OFFLINE=1 here: it breaks first-time downloads
    # of sub-models (e.g. the Higgs audio tokenizer) that are not cached
    # yet. from_pretrained uses local_files_only only when a local
    # snapshot is found, so cached runs stay offline-capable and first
    # runs can still download what is missing.
    local_snapshot = args.model if os.path.isdir(args.model) else _find_local_snapshot(args.model)

    # Thread env vars BEFORE torch is imported. CPU always uses ALL threads.
    if not args.gpu:
        n_threads = os.cpu_count() or 1
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, str(n_threads))

    # Lazy heavy imports — only after --help / validation, so --help is instant.
    import_start = time.time()
    import soundfile as sf
    import torch
    import decebal_tts as _pkg  # lazy __getattr__ pulls in the model module

    import_end = time.time()
    DecebalTTS = _pkg.DecebalTTS

    if not args.gpu:
        n_threads = os.cpu_count() or 1
        torch.set_num_threads(n_threads)
        torch.set_num_interop_threads(max(1, min(n_threads, 8)))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if args.gpu:
        if not torch.cuda.is_available():
            return _fail("--gpu requested but no CUDA GPU is available.")
        device_map = "cuda:0"
        dtype = dtype_map[args.dtype] if args.dtype != "auto" else torch.float16
    else:
        device_map = "cpu"
        dtype = dtype_map[args.dtype] if args.dtype != "auto" else torch.float32

    logging.info("Loading Decebal TTS on %s (dtype=%s, attn=%s, model=%s) ...",
                 device_map, dtype, args.attn, local_snapshot or args.model)
    model_load_start = time.time()
    model = DecebalTTS.from_pretrained(
        local_snapshot or args.model,
        device_map=device_map,
        dtype=dtype,
        attn_implementation=args.attn,
        load_asr=False,
        local_files_only=local_snapshot is not None,
    )
    model_load_end = time.time()

    prompt_start = time.time()
    try:
        prompt = _load_prompt(model, args.voice, args, prompt_path, args.rebuild)
    except (FileNotFoundError, ValueError) as exc:
        return _fail(str(exc))
    prompt_end = time.time()

    # GPU warmup: the first generate() after load is slow (CUDA module
    # loading / kernel JIT); a tiny throwaway run warms the full path.
    warmup_time = 0.0
    if args.gpu:
        warmup_start = time.time()
        try:
            model.generate(text="Bună.", language=args.language, voice_clone_prompt=prompt,
                           num_step=2, guidance_scale=args.guidance_scale)
        except Exception as exc:  # warmup must never block a real run
            logging.warning("GPU warmup failed (%s) — continuing.", exc)
        warmup_time = time.time() - warmup_start

    generation_start = time.time()
    written = []
    if len(texts) == 1 and len(split_sentences(texts[0])) > 1:
        # A single part holding several sentences (e.g. --no_split):
        # generate each sentence and join them with --pause of silence.
        import numpy as np

        takes = []
        for text in split_sentences(texts[0]):
            samples, sample_rate = _generate_one(model, prompt, text, args)
            takes.append(np.asarray(samples, dtype=np.float32))
        if args.pause > 0 and len(takes) > 1:
            pad = np.zeros(int(sample_rate * args.pause), dtype=np.float32)
            pieces = []
            for i, take in enumerate(takes):
                if i:
                    pieces.append(pad)
                pieces.append(take)
            samples = np.concatenate(pieces)
        else:
            samples = takes[0]
        written = [(out_paths[0], samples, sample_rate)]
    elif len(texts) == 1:
        samples, sample_rate = _generate_one(model, prompt, texts[0], args)
        written = [(out_paths[0], samples, sample_rate)]
    else:
        # One file per sentence (like the old speak.py).
        for i, (text, out_path) in enumerate(zip(texts, out_paths), start=1):
            if args.verbose:
                logging.info("Sentence %d/%d: %s", i, len(texts), text[:72])
            samples, sample_rate = _generate_one(model, prompt, text, args)
            written.append((out_path, samples, sample_rate))
    generation_end = time.time()

    write_start = time.time()
    for out_path, samples, sample_rate in written:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        sf.write(out_path, samples, sample_rate, subtype="PCM_16")
        logging.info("Saved %s (%.2f s @ %d Hz)", out_path,
                     len(samples) / sample_rate, sample_rate)
    write_end = time.time()

    print(f"\n=== Timing report ===")
    print(f"  Imports:             {import_end - import_start:8.2f} s")
    print(f"  Model load:          {model_load_end - model_load_start:8.2f} s")
    if args.gpu:
        print(f"  GPU warmup:          {warmup_time:8.2f} s")
    print(f"  Prompt (cache/clone): {prompt_end - prompt_start:8.2f} s")
    print(f"  Generation:          {generation_end - generation_start:8.2f} s")
    print(f"  Write file:          {write_end - write_start:8.2f} s")
    print(f"  TOTAL (task received -> file saved): {time.time() - start_time:8.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
