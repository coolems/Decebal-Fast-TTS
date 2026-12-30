"""Settings. Tunables come from config.yaml; only structural constants live here.

Device and quality are chosen by the caller through the environment, so
speak.py's --gpu / --quality flags travel into this subprocess unchanged:

  SUPERTONIC_EMBED_DEVICE=cpu|cuda   (default: cuda when available, else cpu)
  SUPERTONIC_EMBED_QUALITY=low|standard|high|best   (default: high)

A quality preset only overrides timbre/duration values in config.yaml; the
objective, layer and sphere projection never change.
"""
import os

import torch
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))   # src -> supertonic-embed -> vendor -> repo root

with open(os.path.join(_HERE, "config.yaml"), encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

QUALITY = os.environ.get("SUPERTONIC_EMBED_QUALITY", "high").strip().lower()
presets = CFG.get("quality") or {}
if QUALITY not in presets:
    raise ValueError(f"unknown quality {QUALITY!r} (available: {', '.join(sorted(presets))})")
for section, overrides in (presets[QUALITY] or {}).items():
    CFG.setdefault(section, {}).update(overrides)

device_name = os.environ.get("SUPERTONIC_EMBED_DEVICE", "").strip().lower()
if device_name in ("", "auto"):
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
if device_name not in ("cpu", "cuda"):
    raise ValueError(f"unknown device {device_name!r} (use 'cpu' or 'cuda')")
if device_name == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("SUPERTONIC_EMBED_DEVICE=cuda but torch.cuda.is_available() is False "
                       "- use --gpu only on a machine with an NVIDIA GPU")
DEVICE = torch.device(device_name)

SR = 44100                 # SupertonicTTS output rate
WAVLM_SR = 16000           # what WavLM expects
TTL_SHAPE = (1, 50, 256)   # timbre style: 50 token rows, each on the unit sphere
DP_SHAPE = (1, 8, 16)      # duration style: 8 rows, likewise

# config.yaml paths are relative to the repo root (absolute paths still work)
ONNX_DIR = os.path.normpath(os.path.join(_REPO, CFG["model"]["onnx_dir"]))
PRESET_DIR = os.path.normpath(os.path.join(_REPO, CFG["model"]["presets"]))
TOTAL_STEP = CFG["model"]["total_step"]
SPEED = CFG["model"]["speed"]
SEED = CFG["model"]["seed"]
LAYER = CFG["timbre"]["layer"]
TEXTS = list(CFG["prompts"])
