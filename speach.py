#!/usr/bin/env python3
"""Decebal Fast TTS entry point.

Speak text in a cloned voice. The text runs through the addons
(addons/math_addon.py, addons/text_conversion_addon.py,
addons/filter_addon.py) before synthesis, so math symbols are spoken
in letters.

Examples:
  .venv/Scripts/python speak.py --text "Bună." --voice M4 --output out.wav
  .venv/Scripts/python speak.py --text-file my_text.txt --voice M4 --gpu
  .venv/Scripts/python speak.py --text-file my_text.txt --no_split --gpu

Run from the project folder, with this project's interpreter.
"""
import sys

# Lazy import: keep `python speak.py --help` instant (no torch at import).
if __name__ == "__main__":
    from decebal_tts.cli import main

    sys.exit(main())
