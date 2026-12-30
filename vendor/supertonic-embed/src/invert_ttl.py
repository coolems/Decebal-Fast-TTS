"""Recover the timbre style by gradient descent on the WavLM objective.

Start at the nearest shipped preset, descend, and after every step put all 50
rows back on the unit sphere. Stop the moment the loss reaches the threshold.

Every step scores all prompts in one batched forward pass (same shape, see
build_prompts) and takes the mean loss per style: one style already fills the
GPU, so the other sentences cost no extra time. Styles descend together: each
reaches only its own output, so summing their losses gives every vector the
gradient it would get alone. A style that reaches the threshold leaves the
batch at once and a waiting one takes its place.
"""
import math

import torch

from config import CFG
from style_file import preset_paths, project_to_sphere, read_style
from wavlm_loss import layer_stats, style_loss, to_wavlm_rate

C = CFG["timbre"]
MAX_STEPS = C.get("max_steps") or 0      # 0 = the loss threshold is the only stop
WARMUP = C.get("warmup_steps", 0) or 0
MIN_LR_FACTOR = C.get("min_lr_factor", 0.01)
HORIZON = MAX_STEPS if MAX_STEPS > WARMUP else max(3000, WARMUP + 1)
_PROGRESS_EVERY = 25                     # global steps between on_progress reports


def _lr_factor(step):
    """Warmup, then cosine decay to the floor over the step budget.

    At step 0 the factor is 1/warmup (not 0, so the first step moves); it
    reaches 1.0 at warmup, then decays as a cosine toward min_lr_factor by
    HORIZON and stays there. The threshold stop usually fires before the
    cosine finishes, so the decay mainly keeps the tail fine-grained.
    """
    if WARMUP and step < WARMUP:
        return (step + 1) / WARMUP
    progress = min(1.0, (step - WARMUP) / max(1, HORIZON - WARMUP))
    return MIN_LR_FACTOR + 0.5 * (1.0 - MIN_LR_FACTOR) * (1.0 + math.cos(math.pi * progress))


def _make_schedule(optimizer):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)


def nearest_preset(targets, prompt, tts, wavlm):
    """For each target, (preset path, distance) of the closest preset under the objective."""
    reachable = {}
    for path in preset_paths():
        ttl, dp = read_style(path)
        wav = tts.synthesize(prompt, ttl, dp)
        with torch.no_grad():
            reachable[path] = layer_stats(wavlm, to_wavlm_rate(wav.reshape(1, -1)))
    return [min(((path, style_loss(stats, target).item())
                 for path, stats in reachable.items()), key=lambda pair: pair[1])
            for target in targets]


def invert(styles, prompts, tts, wavlm, on_reached=None, on_progress=None):
    """Recover style_ttl for every entry, keeping the batch full as entries finish.

    Each entry carries "target" (reference statistics), "ttl" (starting vector)
    and "dp" (duration style to synthesize with). On reaching the threshold its
    "ttl" becomes the recovered vector, "loss" and "steps" are filled in, and
    on_reached(entry) is called. on_progress(step, active) is called every
    _PROGRESS_EVERY global steps with the still-active entries, so a caller can
    print a live loss table instead of going silent for the whole descent.
    """
    waiting, active = list(styles), []
    n_prompts = len(prompts)
    ids = torch.cat([p.ids for p in prompts], dim=0)
    mask = torch.cat([p.mask for p in prompts], dim=0)
    latent = torch.cat([p.latent for p in prompts], dim=0)
    latent_mask = torch.cat([p.latent_mask for p in prompts], dim=0)
    per_step = max(1, C["batch"] // n_prompts)   # styles per forward; rows = styles * prompts

    def admit():
        while len(active) < per_step and waiting:
            s = waiting.pop(0)
            s["ttl"] = s["ttl"].clone().requires_grad_(True)
            s["optimizer"] = torch.optim.Adam([s["ttl"]], lr=C["lr"])
            s["schedule"] = _make_schedule(s["optimizer"])
            s["schedule"].step()  # land on the first warmup factor, not the peak lr
            s["loss"], s["best"] = float("inf"), None
            s["steps"], s["taken"] = 0, 0          # steps to the best loss, steps taken
            active.append(s)

    admit()
    step = 0
    while active:
        step += 1
        n = len(active)
        ttl = torch.cat([s["ttl"].repeat(n_prompts, 1, 1) for s in active], dim=0)
        dp = torch.cat([s["dp"].repeat(n_prompts, 1, 1) for s in active], dim=0)

        wav, _ = tts.forward(ids.repeat(n, 1), mask.repeat(n, 1, 1), ttl, dp,
                             latent.repeat(n, 1, 1), latent_mask.repeat(n, 1, 1))
        mean, std = layer_stats(wavlm, to_wavlm_rate(wav))
        losses = []
        for i, s in enumerate(active):
            rows = slice(i * n_prompts, (i + 1) * n_prompts)
            target = (s["target"][0][0].expand(n_prompts, -1),
                      s["target"][1][0].expand(n_prompts, -1))
            losses.append(style_loss((mean[rows], std[rows]), target))
        for s in active:
            s["optimizer"].zero_grad()
        torch.stack(losses).sum().backward()

        reached = []
        for s, loss in zip(active, losses, strict=True):
            value = loss.item()
            s["taken"] += 1
            if value < s["loss"]:
                s["loss"], s["steps"] = value, s["taken"]
                # the loss was measured on the projected vector from the previous
                # step, so keep a projected clone rather than the half-stepped one
                s["best"] = s["ttl"].detach().clone()
                with torch.no_grad():
                    project_to_sphere(s["best"])
            torch.nn.utils.clip_grad_norm_([s["ttl"]], C["grad_clip"])
            s["optimizer"].step()
            with torch.no_grad():
                project_to_sphere(s["ttl"].data)
            s["schedule"].step()  # step, not value: the schedule is on steps, not on loss
            if s["loss"] <= C["threshold"] or (MAX_STEPS and s["taken"] >= MAX_STEPS):
                reached.append(s)

        for s in reached:
            active.remove(s)
            s["ttl"] = s.pop("best")
            s["converged"] = s["loss"] <= C["threshold"]
            for key in ("optimizer", "schedule", "taken"):
                del s[key]
            if on_reached:
                on_reached(s)
        if reached:
            admit()
        if on_progress and step % _PROGRESS_EVERY == 0 and active:
            on_progress(step, active)
    return styles
