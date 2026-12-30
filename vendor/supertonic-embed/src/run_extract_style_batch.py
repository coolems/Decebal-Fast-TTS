"""Extract a complete voice style from every recording in a list.

One JSON per recording, with style_ttl (timbre, from WavLM layer 4) and style_dp
(duration, from the reference speaking rate) both filled in, in the format the
shipped presets use.

The list has one recording per line; "path|id" names the output, otherwise the
file's name is used. Blank lines and # comments are skipped.

    python src/run_extract_style_batch.py                     # src/wavlist.txt -> styles/
    python src/run_extract_style_batch.py my_list.txt --out styles

Timbre runs first for the whole list, several recordings at a time on the GPU.
Duration follows one at a time, because it changes the audio length. Settings
live in src/config.yaml.
"""
import argparse
import json
import os
import sys
import time

import librosa
import torch

from config import CFG, DEVICE, QUALITY, WAVLM_SR
from frozen_tts import FrozenTTS, build_prompts
from invert_dp import recover
from invert_ttl import invert, nearest_preset
from style_file import preset_name, read_style, write_style
from wavlm_loss import load_wavlm, target_from_file

DEFAULT_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wavlist.txt")


def read_list(path):
    """-> [{'id', 'wav'}] in file order; a bad line stops the run and names itself."""
    entries, seen = [], {}
    with open(path, encoding="utf-8") as f:
        for number, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            wav, _, given = line.partition("|")
            wav, given = wav.strip(), given.strip()
            name = given or os.path.splitext(os.path.basename(wav))[0]
            if not os.path.exists(wav):
                raise SystemExit(f"{path}:{number}: no such file: {wav}")
            if name in seen:
                raise SystemExit(f"{path}:{number}: id {name!r} already used on line {seen[name]}")
            seen[name] = number
            entries.append({"id": name, "wav": wav})
    if not entries:
        raise SystemExit(f"{path}: no recordings listed")
    return entries


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Extract style_ttl and style_dp for every recording in a list.")
    ap.add_argument("wavlist", nargs="?", default=DEFAULT_LIST,
                    help="one recording per line, optionally 'path|id' (default: src/wavlist.txt)")
    ap.add_argument("--out", default="styles", help="directory for the style JSONs (default: styles)")
    args = ap.parse_args()

    entries = read_list(args.wavlist)
    os.makedirs(args.out, exist_ok=True)
    started = time.time()

    def elapsed():
        return f"({(time.time() - started) / 60:.1f} min)"

    # ---- the plan: device, quality and the targets before any training ----
    t = CFG["timbre"]
    d = CFG["duration"]
    device_label = str(DEVICE)
    if device_label.startswith("cuda"):
        device_label += f" ({torch.cuda.get_device_name(0)})"
    print(f"voice clone: {len(entries)} recording(s) from {args.wavlist}\n"
          f"  device:   {device_label}\n"
          f"  quality:  {QUALITY}  (timbre stop loss <= {t['threshold']}, "
          f"max {t['max_steps']} steps, lr {t['lr']}; duration tolerance "
          f"+/-{d['tolerance']*100:.0f}%, max {d['max_iters']} iters, "
          f"{d['invert_steps']} fit steps)\n"
          f"  target:   WavLM layer {t['layer']} mean/std match + speaking-rate fit "
          f"on {len(CFG['prompts'])} prompts (flow steps {CFG['model']['total_step']})",
          flush=True)

    tts = FrozenTTS()
    wavlm = load_wavlm()
    prompts = build_prompts(tts)

    # ---- where each recording starts from --------------------------------
    for e in entries:
        e["target"] = target_from_file(wavlm, e["wav"])
    chosen = nearest_preset([e["target"] for e in entries], prompts[0], tts, wavlm)
    for e, (path, distance) in zip(entries, chosen, strict=True):
        e["preset"] = preset_name(path)
        e["distance"] = round(distance, 4)
        e["ttl"], e["dp"] = read_style(path)
    for e in entries:
        print(f"  start {e['id']:<20} from preset {e['preset']} "
              f"(WavLM distance {e['distance']:.4f}, target loss {t['threshold']})",
              flush=True)
    print(f"presets chosen {elapsed()}", flush=True)

    # ---- timbre, several at a time ---------------------------------------
    finished = []

    def reached(e):
        finished.append(e)
        note = "" if e.get("converged", True) else "  (max steps, loss above threshold)"
        print(f"  timbre  [{len(finished):>4}/{len(entries)}] {e['id']:<20} {e['preset']}  "
              f"loss {e['loss']:.4f} at {e['steps']} steps{note} {elapsed()}", flush=True)

    def progress(step, active):
        detail = "  ".join(
            f"{s['id']}: {s['loss']:.4f} (step {s['taken']})" for s in active)
        print(f"  ... timbre step {step:>5}  [{len(finished)}/{len(entries)} done]  {detail} "
              f"(target <={t['threshold']}) {elapsed()}", flush=True)

    print(f"timbre: descending from the presets, target loss <= {t['threshold']} "
          f"(max {t['max_steps']} steps, {len(prompts)} prompts per step)...", flush=True)
    invert(entries, prompts, tts, wavlm, on_reached=reached, on_progress=progress)

    # ---- duration, one at a time, then the finished style -----------------
    report = []
    print(f"duration: fitting style_dp to each recording's speaking rate "
          f"(target within +/-{d['tolerance']*100:.0f}%)...", flush=True)
    for n, e in enumerate(entries, 1):

        def duration_progress(iteration, rate, reference_rate, tolerance, _id=e["id"]):
            mark = "  <-- within tolerance" if abs(rate / reference_rate - 1) < tolerance else ""
            print(f"    duration {_id}: iteration {iteration} rate {rate:.2f}/s "
                  f"vs reference {reference_rate:.2f}/s{mark} {elapsed()}", flush=True)

        reference = librosa.load(e["wav"], sr=WAVLM_SR)[0]
        e["dp"], duration = recover(reference, e["ttl"], e["dp"], prompts, tts,
                                    on_progress=duration_progress)
        print(f"  duration[{n:>4}/{len(entries)}] {e['id']:<20} "
              f"{duration['rate_start']:.2f} -> {duration['rate_final']:.2f} per second "
              f"against {duration['rate_ref']:.2f}, x{duration['rho']:.2f}, {duration['status']} "
              f"{elapsed()}", flush=True)
        style = os.path.join(args.out, f"{e['id']}.json")
        write_style(style, e["ttl"], e["dp"], source_file=e["wav"])
        report.append({"id": e["id"], "wav": e["wav"], "style": style,
                       "preset": e["preset"], "preset_distance": e["distance"],
                       "loss": round(e["loss"], 4), "steps": e["steps"],
                       "converged": e.get("converged", True), "duration": duration})

    report_path = os.path.join(args.out, "extraction_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"config": CFG, "wavlist": args.wavlist, "styles": report}, f, indent=2)
    minutes = (time.time() - started) / 60
    print(f"\n{len(report)} styles -> {args.out}   {minutes:.1f} min, "
          f"{minutes / len(report):.2f} min per recording (device {device_label}, "
          f"quality {QUALITY})\nreport -> {report_path}")


if __name__ == "__main__":
    main()
