"""Gradient voice clone: a recording in voices/ -> its Supertonic-3 style JSON.

Uses the vendored MIT voice-builder optimizer (vendor/voice-builder/core), loaded
as the package voice_builder_core so it does not clash with this core/ package.
Only style_ttl is trained; style_dp stays frozen and every model weight is frozen.
CPU cost is roughly 5s per step on a desktop CPU, so start with a small --steps value.

Run from the project folder:
  .venv\\Scripts\\python core\\train_voice.py --steps 60
  .venv\\Scripts\\python core\\train_voice.py --steps 200 --reference-text voices/voice.txt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_vendor_core():
    """Load vendor/voice-builder/core as voice_builder_core (the name core belongs to this package)."""
    vendor = ROOT / "vendor" / "voice-builder" / "core"
    spec = importlib.util.spec_from_file_location(
        "voice_builder_core", vendor / "__init__.py", submodule_search_locations=[str(vendor)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["voice_builder_core"] = module
    spec.loader.exec_module(module)
    return module


_load_vendor_core()

from voice_builder_core.losses import LossWeights  # noqa: E402
from voice_builder_core.optimizer import optimize_style  # noqa: E402

from core.engine import MODEL_DIR  # noqa: E402
from core.voice import (  # noqa: E402
    DEFAULT_VOICE, nearest_preset, similarity_for_reference, stamp_style, style_path_for)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a custom voice style from a WAV reference")
    parser.add_argument("--reference", type=Path, default=DEFAULT_VOICE)
    parser.add_argument("--reference-text", type=Path,
                        help="transcript of the reference recording (recommended)")
    parser.add_argument("--output", type=Path, default=None,
                        help="default: <reference>.style.json beside the recording")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="default: <reference>.checkpoint.pt beside the recording")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--max-ttl-delta", type=float, default=0.1, help="trust region around the base style")
    parser.add_argument("--vocoder-steps", type=int, default=8)
    parser.add_argument("--progress-interval", type=int, default=20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)

    if not args.reference.is_file():
        print(f"missing reference voice: {args.reference}", file=sys.stderr)
        return 2
    output = args.output or style_path_for(args.reference)
    checkpoint = args.checkpoint or args.reference.with_suffix(".checkpoint.pt")

    transcript = None
    if args.reference_text:
        transcript = args.reference_text.read_text(encoding="utf-8").strip()

    base = nearest_preset(args.reference)
    print(f"base preset: {base.name}   steps={args.steps}   lr={args.lr}   device={args.device}")

    result = optimize_style(
        model_dir=MODEL_DIR,
        reference=args.reference,
        base_voice=base,
        output=output,
        reference_text=transcript,
        language="ro",
        steps=args.steps,
        learning_rate=args.lr,
        vocoder_steps=args.vocoder_steps,
        optimize_dp=False,
        loss_weights=LossWeights(speaker=1.0, style_ttl_drift=0.5),
        checkpoint_path=checkpoint,
        progress_interval=10,
        device_preference=args.device,
        max_ttl_delta=args.max_ttl_delta,
    )
    print(f"voice style: {result.voice_path}")
    print(f"checkpoint:  {result.checkpoint_path}")
    print(f"device={result.device} steps={result.steps_completed} best_loss={result.best_loss:.6f}")

    document = json.loads(output.read_text(encoding="utf-8"))
    similarity = similarity_for_reference(
        args.reference,
        np.asarray(document["style_ttl"]["data"], dtype=np.float32),
        np.asarray(document["style_dp"]["data"], dtype=np.float32),
    )
    stamp_style(output, args.reference, "gradient", {
        "recipe": base.name,
        "probe_similarity": round(similarity, 4),
        "steps": result.steps_completed,
        "best_loss": round(result.best_loss, 6),
    })
    print(f"voice similarity to {args.reference.name}: {similarity:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
