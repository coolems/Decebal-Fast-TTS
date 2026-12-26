"""Speak test/text_sample.txt with the voice in voices/voice.wav.

The text is split into sentences at . : ; ! ? and every sentence gets its own
WAV, named by number, written in the folder of the text file:
  test/line_01.wav, test/line_02.wav, ...
Empty parts are dropped. With --no_split the whole text is spoken into one WAV
file (line_01.wav).

Every sentence is synthesized on its own with a fixed seed. Two optional steps
are off by default: --adapt slows a sentence whose syllable rate is above the
line's pace, --verify runs a Whisper check and retries a sentence when a word
is repeated or missing. Sentences are joined with a 350 ms pause.

Run from the project folder:
  .venv\\Scripts\\python speak.py
Silent by default; --verbose prints the progress report.
Options: --steps 10 --speed 0.95 --seed 1000 --text test/text_sample.txt --outdir . --no_split --verify --adapt --rebuild --verbose
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import soundfile as sf

from addons.math_addon import MathAddon
from engine import DecebalTTS
from text_utils import split_sentences
from voice import STYLE_JSON, VOICE_WAV, build_style, resolve_style

ROOT = Path(__file__).resolve().parent
DEFAULT_TEXT = ROOT / "test" / "text_sample.txt"


def read_parts(path: Path, no_split: bool) -> list[str]:
    """Sentences of the whole text file, or the whole text with no_split; empty parts dropped."""
    text = " ".join(path.read_text(encoding="utf-8").split())
    if not text:
        return []
    if no_split:
        return [text]
    return [part.strip() for part in split_sentences(text) if part.strip()]


def print_report(report: list[dict], base_speed: float) -> None:
    """One line per sentence: speed, rate, ASR verdict, retries."""
    for index, item in enumerate(report, start=1):
        detail = f"speed {item['speed']:.3f}  {item['rate']:.2f} syll/s"
        if item["wer"] is not None:
            verdict = "ok" if not item["problems"] else "FAIL"
            detail += f"  asr {verdict} wer {item['wer']:.2f}"
        if item["attempts"] > 1:
            detail += f"  takes {item['attempts']}"
        if item["problems"]:
            detail += "  " + ", ".join(item["problems"])
        for problems in item.get("rejected", []):
            detail += f"  rejected [{', '.join(problems)}]"
        if abs(item["speed"] - base_speed) < 1e-9:
            detail = detail.replace(f"speed {item['speed']:.3f}  ", "")
        print(f"  sentence {index:02d}: {detail}  | {item['text'][:52]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Romanian TTS driven by voices/voice.wav")
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--voice", type=Path, default=VOICE_WAV)
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default: the folder of --text")
    parser.add_argument("--steps", type=int, default=10, help="denoising steps (5 low - 12 high)")
    parser.add_argument("--speed", type=float, default=0.95, help="0.7 slow - 2.0 fast")
    parser.add_argument("--silence", type=float, default=0.3, help="silence between chunks, seconds")
    parser.add_argument("--seed", type=int, default=1000,
                        help="base seed: line N starts at seed + (N-1)*1000, sentences +100 each")
    parser.add_argument("--verify", action="store_true", help="run the Whisper ASR check")
    parser.add_argument("--adapt", action="store_true", help="slow sentences that are spoken too fast")
    parser.add_argument("--no_split", action="store_true",
                        help="speak the whole text as one part -> one wav file")
    parser.add_argument("--rebuild", action="store_true", help="force a fresh style build")
    parser.add_argument("--verbose", action="store_true", help="print progress output")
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
        if args.verbose:
            print(f"style rebuilt: recipe={report['recipe']} similarity={report['similarity']}")
    style = resolve_style(engine, reference=args.voice, style_path=STYLE_JSON, verbose=args.verbose)

    addon = MathAddon()
    outdir = args.outdir or args.text.parent
    outdir.mkdir(parents=True, exist_ok=True)
    parts = read_parts(args.text, args.no_split)
    if not parts:
        print(f"no text to speak in {args.text}", file=sys.stderr)
        return 2
    if args.verbose:
        print(f"voice: {args.voice.name}   parts: {len(parts)}   steps={args.steps} speed={args.speed} "
              f"seed={args.seed} verify={args.verify} adapt={args.adapt} no_split={args.no_split}")

    for number, part in enumerate(parts, start=1):
        started = time.perf_counter()
        part = addon.transform(part)
        samples, duration = engine.speak(
            part, style, seed=args.seed + (number - 1) * 1000, natural=True,
            verify=args.verify, adapt=args.adapt, verbose=args.verbose,
        )
        destination = outdir / f"line_{number:02d}.wav"
        sf.write(destination, samples, engine.sample_rate, subtype="PCM_16")
        if args.verbose:
            print_report(engine.last_report, args.speed)
            print(f"line {number:02d}: {duration:.2f}s audio in {time.perf_counter() - started:.1f}s "
                  f"-> {destination.name}")
    if args.verbose:
        print(f"done: {len(parts)} wav files at {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
