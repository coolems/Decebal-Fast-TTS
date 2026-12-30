"""Speak test/text_sample.txt with a voice from voices/ (default voices/F1.wav).

The text is split into sentences at . : ; ! ? and every sentence gets its own
WAV, named by number, written in the folder of the text file:
  test/line_01.wav, test/line_02.wav, ...
Empty parts are dropped. With --no_split the whole text is spoken into one WAV
file (line_01.wav).
Every part runs through addons/math_addon.py, addons/text_conversion_addon.py
and addons/filter_addon.py before synthesis.

Every sentence is synthesized on its own with a fixed seed. --adapt slows a
sentence whose syllable rate is above the line's pace (off by default).
Sentences are joined with a 350 ms pause. --gpu runs the synthesis on CUDA.
Sentences are streamed: a sentence is sent to the synthesizer as soon as the
parser yields it, while the wav of the previous sentence is being written.

Run from the project folder:
  .venv\\Scripts\\python speak.py
Silent by default; --verbose prints the progress report.
Options: --voice F1 --steps 10 --speed 1.3 --seed 1000 --text test/text_sample.txt --outdir . --no_split --adapt --gpu --rebuild --verbose
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import soundfile as sf

from addons.filter_addon import FilterAddon
from addons.math_addon import MathAddon
from addons.text_conversion_addon import TextConversionAddon
from core.engine import DecebalTTS
from core.text_utils import iter_sentences
from core.clone_voice import clone_voices
from core.voice import (DEFAULT_VOICE_NAME, VoiceError, find_voice, resolve_style,
                        style_path_for)

ROOT = Path(__file__).resolve().parent
DEFAULT_TEXT = ROOT / "test" / "text_sample.txt"


def iter_parts(path: Path, no_split: bool) -> Iterator[str]:
    """Yield the parts to speak as soon as they are parsed: sentences, or the whole text."""
    text = " ".join(path.read_text(encoding="utf-8").split())
    if not text:
        return
    if no_split:
        yield text
        return
    yield from iter_sentences(text)


def _speak_part(engine: DecebalTTS, text: str, style, seed: int, adapt: bool):
    """Worker thread: synthesize one part and snapshot its report."""
    samples, duration = engine.speak(text, style, seed=seed, natural=True, adapt=adapt)
    return samples, duration, list(engine.last_report)


def print_report(report: list[dict], base_speed: float) -> None:
    """One line per sentence: speed, rate, retries."""
    for index, item in enumerate(report, start=1):
        detail = f"speed {item['speed']:.3f}  {item['rate']:.2f} syll/s"
        if item["attempts"] > 1:
            detail += f"  takes {item['attempts']}"
        if abs(item["speed"] - base_speed) < 1e-9:
            detail = detail.replace(f"speed {item['speed']:.3f}  ", "")
        print(f"  sentence {index:02d}: {detail}  | {item['text'][:52]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Romanian TTS driven by a recording in voices/")
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--voice", default=DEFAULT_VOICE_NAME,
                        help="voice name in voices/ (F1..F5, M1..M5) or a WAV path")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default: the folder of --text")
    parser.add_argument("--steps", type=int, default=10, help="denoising steps (5 low - 12 high)")
    parser.add_argument("--speed", type=float, default=1.3, help="0.7 slow - 2.0 fast")
    parser.add_argument("--silence", type=float, default=0.3, help="silence between chunks, seconds")
    parser.add_argument("--seed", type=int, default=1000,
                        help="base seed: line N starts at seed + (N-1)*1000, sentences +100 each")
    parser.add_argument("--adapt", action="store_true", help="slow sentences that are spoken too fast")
    parser.add_argument("--gpu", action="store_true", help="run the synthesis on the GPU (CUDA)")
    parser.add_argument("--no_split", action="store_true",
                        help="speak the whole text as one part -> one wav file")
    parser.add_argument("--rebuild", action="store_true", help="force a fresh voice clone")
    parser.add_argument("--quality", choices=("low", "standard", "high", "best"), default="high",
                        help="voice-clone training budget when a style is built (default: high)")
    parser.add_argument("--verbose", action="store_true", help="print progress output")
    args = parser.parse_args(argv)

    if not args.text.is_file():
        print(f"missing text file: {args.text}", file=sys.stderr)
        return 2
    try:
        voice = find_voice(args.voice)
    except VoiceError as exc:
        print(exc, file=sys.stderr)
        return 2

    engine = DecebalTTS(total_steps=args.steps, speed=args.speed, silence_duration=args.silence,
                        gpu=args.gpu)
    style_path = style_path_for(voice)
    if args.rebuild:
        report = clone_voices([voice], verbose=args.verbose, gpu=args.gpu,
                              quality=args.quality)[0]
        if args.verbose:
            print(f"style rebuilt: base preset {report['base_preset']} "
                  f"loss={report['loss']} steps={report['steps']} "
                  f"(device={report.get('device')}, quality={report.get('quality')})")
    style = resolve_style(engine, reference=voice, style_path=style_path, verbose=args.verbose,
                          gpu=args.gpu, quality=args.quality)

    addon = MathAddon()
    text_conversion = TextConversionAddon()
    text_filter = FilterAddon()
    outdir = args.outdir or args.text.parent
    outdir.mkdir(parents=True, exist_ok=True)
    if args.verbose:
        print(f"voice: {voice.name}   steps={args.steps} speed={args.speed} "
              f"seed={args.seed} adapt={args.adapt} gpu={args.gpu} no_split={args.no_split} "
              f"clone quality={args.quality} (device={'CUDA' if args.gpu else 'CPU'})")

    def finish(number: int, future, started: float) -> None:
        samples, duration, report = future.result()
        destination = outdir / f"line_{number:02d}.wav"
        sf.write(destination, samples, engine.sample_rate, subtype="PCM_16")
        if args.verbose:
            print_report(report, args.speed)
            print(f"line {number:02d}: {duration:.2f}s audio in {time.perf_counter() - started:.1f}s "
                  f"-> {destination.name}")

    # Streaming: each sentence goes to the worker as soon as the parser yields it
    # and the wav of the previous one is written while the next one is synthesized.
    count = 0
    pending = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for number, part in enumerate(iter_parts(args.text, args.no_split), start=1):
            text = text_filter.transform(text_conversion.transform(addon.transform(part)))
            future = pool.submit(_speak_part, engine, text, style,
                                 args.seed + (number - 1) * 1000, args.adapt)
            if pending is not None:
                finish(*pending)
            pending = (number, future, time.perf_counter())
            count = number
        if pending is not None:
            finish(*pending)

    if count == 0:
        print(f"no text to speak in {args.text}", file=sys.stderr)
        return 2
    if args.verbose:
        print(f"done: {count} wav files at {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
