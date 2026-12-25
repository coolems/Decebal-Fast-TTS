"""Speak test/text_sample.txt with the voice in voices/voice.wav.

One WAV per line, named by line number, written in the folder of the text file:
  test/line_01.wav, test/line_02.wav, ...

Run from the project folder:
  .venv\\Scripts\\python speak.py
Options: --steps 10 --speed 0.95 --text test/text_sample.txt --outdir . --rebuild
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import soundfile as sf

from addons.math_addon import MathAddon
from engine import DecebalTTS
from voice import STYLE_JSON, VOICE_WAV, build_style, resolve_style

ROOT = Path(__file__).resolve().parent
DEFAULT_TEXT = ROOT / "test" / "text_sample.txt"


def read_lines(path: Path) -> list[str]:
    """One sentence per line; blank lines are ignored and keep no number."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Romanian TTS driven by voices/voice.wav")
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--voice", type=Path, default=VOICE_WAV)
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default: the folder of --text")
    parser.add_argument("--steps", type=int, default=10, help="denoising steps (5 low - 12 high)")
    parser.add_argument("--speed", type=float, default=0.95, help="0.7 slow - 2.0 fast")
    parser.add_argument("--silence", type=float, default=0.3, help="silence between chunks, seconds")
    parser.add_argument("--rebuild", action="store_true", help="force a fresh style build")
    args = parser.parse_args(argv)

    if not args.text.is_file():
        print(f"missing text file: {args.text}", file=sys.stderr)
        return 2
    if not args.voice.is_file():
        print(f"missing voice file: {args.voice}", file=sys.stderr)
        return 2

    engine = DecebalTTS(total_steps=args.steps, speed=args.speed, silence_duration=args.silence)
    if args.rebuild:
        report = build_style(engine, reference=args.voice, output=STYLE_JSON, mode="fast")
        print(f"style rebuilt: recipe={report['recipe']} similarity={report['similarity']}")
    style = resolve_style(engine, reference=args.voice, style_path=STYLE_JSON)

    addon = MathAddon()
    outdir = args.outdir or args.text.parent
    outdir.mkdir(parents=True, exist_ok=True)
    lines = read_lines(args.text)
    print(f"voice: {args.voice.name}   lines: {len(lines)}   steps={args.steps} speed={args.speed}")

    for number, line in enumerate(lines, start=1):
        started = time.perf_counter()
        line = addon.transform(line)
        samples, duration = engine.speak(line, style)
        destination = outdir / f"line_{number:02d}.wav"
        sf.write(destination, samples, engine.sample_rate, subtype="PCM_16")
        print(f"line {number:02d}: {duration:.2f}s audio in {time.perf_counter() - started:.1f}s "
              f"-> {destination.name}")
    print(f"done: {len(lines)} wav files at {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
