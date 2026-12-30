"""Standard voice clone: a recording in voices/ -> its Supertonic-3 style JSON.

Runs the vendored supertonic.embed extractor (vendor/supertonic-embed) in the
trainer interpreter (.venv_trainer): style_ttl is gradient-inverted against
WavLM-L4 statistics and style_dp is fitted to the recording's speaking rate.

The device follows the caller's --gpu flag: gpu=True trains on CUDA, gpu=False
trains on CPU (the trainer venv only needs torch, not a GPU, for CPU training).
quality picks the timbre/duration budget in vendor/supertonic-embed/src/config.yaml
(low / standard / high / best; default high).

core.voice.resolve_style calls clone_voices() whenever a recording has no style
JSON yet or its WAV changed, so a new WAV in voices/ is cloned by its first
request. The JSON is stamped with the recording's SHA-256 (reused while the WAV
is unchanged) and copied to models/supertonic-3/voice_styles/<name>.json, the
same naming the shipped presets use (F1..F5 female, M1..M5 male).

Run from the project folder to clone a voice explicitly:
  .venv\\Scripts\\python core\\clone_voice.py F2
  .venv\\Scripts\\python core\\clone_voice.py M4 --quality best --gpu
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.voice import MODEL_DIR, VoiceError, find_voice, stamp_style, style_path_for  # noqa: E402

TRAINER_PYTHON = ROOT / ".venv_trainer" / "Scripts" / "python.exe"
CLONER_SRC = ROOT / "vendor" / "supertonic-embed" / "src"
CLONER_SCRIPT = CLONER_SRC / "run_extract_style_batch.py"
PRESET_DIR = MODEL_DIR / "voice_styles"
HF_HOME = ROOT / ".hf_cache"
WORK_DIR = ROOT / ".temp" / "clone"


QUALITIES = ("low", "standard", "high", "best")


def _trainer_env(gpu: bool, quality: str) -> dict[str, str]:
    env = os.environ.copy()
    env["HF_HOME"] = str(HF_HOME)
    env["PYTHONUTF8"] = "1"
    env["SUPERTONIC_EMBED_DEVICE"] = "cuda" if gpu else "cpu"
    env["SUPERTONIC_EMBED_QUALITY"] = quality
    return env


def clone_voices(references: list[Path], verbose: bool = True, gpu: bool = False,
                 quality: str = "high") -> list[dict]:
    """Clone recordings with the WavLM extractor; write and mirror their style JSONs.

    All recordings go through one extractor batch (the device shares the step),
    so cloning several voices together costs little more than one. gpu=False
    trains on CPU; quality picks the timbre/duration budget (see config.yaml).
    """
    if quality not in QUALITIES:
        raise VoiceError(f"unknown quality: {quality} (available: {', '.join(QUALITIES)})")
    references = [Path(reference).resolve() for reference in references]
    for reference in references:
        if not reference.is_file():
            raise VoiceError(f"missing reference voice: {reference}")
    if not TRAINER_PYTHON.is_file():
        raise VoiceError(
            "voice cloning needs the trainer interpreter "
            f"{TRAINER_PYTHON} - run init_trainer.bat (see README: Voice cloning)")
    if not CLONER_SCRIPT.is_file():
        raise VoiceError(f"missing clone extractor: {CLONER_SCRIPT}")

    batch = WORK_DIR / time.strftime("batch_%Y%m%d_%H%M%S", time.gmtime())
    if batch.exists():
        shutil.rmtree(batch)
    batch.mkdir(parents=True)
    wavlist = batch / "wavlist.txt"
    wavlist.write_text(
        "".join(f"{reference}|{reference.stem}\n" for reference in references), encoding="utf-8")

    started = time.perf_counter()
    device = "CUDA" if gpu else "CPU"
    if verbose:
        names = ", ".join(reference.stem for reference in references)
        print(f"voice clone: {names}  device={device}  quality={quality}  "
              f"(WavLM-gradient timbre + speaking-rate fit; "
              f"CPU takes much longer than GPU)", flush=True)
    result = subprocess.run(
        [str(TRAINER_PYTHON), str(CLONER_SCRIPT), str(wavlist), "--out", str(batch)],
        cwd=str(CLONER_SRC), env=_trainer_env(gpu, quality))
    if result.returncode != 0:
        raise VoiceError(f"voice clone failed: extractor exit code {result.returncode}")

    report = json.loads((batch / "extraction_report.json").read_text(encoding="utf-8"))
    entries = {item["id"]: item for item in report["styles"]}
    outputs = []
    for reference in references:
        item = entries[reference.stem]
        style_file = batch / f"{reference.stem}.json"
        if not style_file.is_file():
            raise VoiceError(f"cloner wrote no style file: {style_file}")
        duration = item.get("duration") or {}
        stamp_style(style_file, reference, "wavlm-gradient", {
            "recipe": "WavLM-L4 + duration rate fit (kdrkdrkdr/supertonic.embed)",
            "base_preset": item.get("preset"),
            "wavlm_layer": 4,
            "wavlm_loss": item.get("loss"),
            "steps": item.get("steps"),
            "converged": item.get("converged", True),
            "rate_ref": duration.get("rate_ref"),
            "rate_final": duration.get("rate_final"),
            "device": "cuda" if gpu else "cpu",
            "quality": quality,
        })
        output = style_path_for(reference)
        shutil.copyfile(style_file, output)
        mirror = PRESET_DIR / f"{reference.stem}.json"
        shutil.copyfile(style_file, mirror)
        outputs.append({
            "style_path": str(output), "preset_path": str(mirror),
            "base_preset": item.get("preset"), "loss": item.get("loss"),
            "steps": item.get("steps"), "converged": item.get("converged", True),
            "rate_ref": duration.get("rate_ref"), "rate_final": duration.get("rate_final"),
            "duration_status": duration.get("status"), "device": device, "quality": quality,
        })
    shutil.rmtree(batch, ignore_errors=True)
    seconds = round(time.perf_counter() - started, 1)
    if verbose:
        for reference, output in zip(references, outputs):
            print(f"voice cloned: {reference.name} on {output['device']} quality={output['quality']} "
                  f"base preset {output['base_preset']} loss={output['loss']} steps={output['steps']} "
                  f"rate {output.get('rate_final')} vs ref {output.get('rate_ref')} "
                  f"({output.get('duration_status')}) ({seconds}s) "
                  f"-> {Path(output['style_path']).name} + {Path(output['preset_path']).name}", flush=True)
    return outputs


def clone_style(reference: Path, verbose: bool = True, gpu: bool = False,
                quality: str = "high") -> dict:
    """Clone one recording (see clone_voices)."""
    return clone_voices([reference], verbose=verbose, gpu=gpu, quality=quality)[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clone a voice recording into a Supertonic style JSON")
    parser.add_argument("voice", nargs="?", default=None,
                        help="voice name in voices/ (F1..F5, M1..M5) or a WAV path")
    parser.add_argument("--gpu", action="store_true",
                        help="train on CUDA (default: CPU)")
    parser.add_argument("--quality", choices=QUALITIES, default="high",
                        help="training budget: low / standard / high / best (default: high)")
    args = parser.parse_args(argv)
    from core.voice import DEFAULT_VOICE_NAME
    target = args.voice or DEFAULT_VOICE_NAME
    try:
        reference = find_voice(target)
    except VoiceError as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        clone_voices([reference], verbose=True, gpu=args.gpu, quality=args.quality)
    except VoiceError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
