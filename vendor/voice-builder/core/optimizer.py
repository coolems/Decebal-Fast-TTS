"""Experimental, verified-gradient Supertonic 3 style optimization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from collections.abc import Sequence
from typing import Any

import numpy as np

from .audio import prepare_audio
from .losses import LossWeights
from .onnx2torch_compat import install_slice_indexing_compatibility
from .supertonic3 import Supertonic3Runtime
from .voice_schema import VoiceStyle, load_voice_style, save_voice_style


class OptimizationError(RuntimeError):
    """Raised when the differentiable experiment cannot be safely run."""


def _training_schedule(example_count: int, seeds: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Return a deterministic Cartesian schedule for multi-reference training."""
    if example_count < 1:
        raise OptimizationError("at least one reference example is required")
    normalized_seeds = tuple(int(seed) for seed in seeds)
    if not normalized_seeds:
        raise OptimizationError("at least one training seed is required")
    return tuple(
        (example_index, seed)
        for seed in normalized_seeds
        for example_index in range(example_count)
    )


def select_device(preference: str = "auto") -> str:
    try:
        import torch
    except ImportError as exc:
        raise OptimizationError("install the optimize extra before running voice optimization") from exc
    if preference not in {"auto", "cpu", "mps", "cuda"}:
        raise OptimizationError(f"unsupported device preference: {preference}")
    if preference == "cpu":
        return "cpu"
    if preference == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        raise OptimizationError("MPS was requested but is not available")
    if preference == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        raise OptimizationError("CUDA was requested but is not available")
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_torch_modules(model_dir: Path, device: str) -> tuple[Any, Any, Any, Any]:
    """Convert and freeze the public four-graph Supertonic 3 ONNX pipeline."""
    try:
        import onnx
        import onnxslim
        from onnx2torch import convert
    except ImportError as exc:
        raise OptimizationError("install onnx and onnx2torch via the optimize extra") from exc

    # See core.onnx2torch_compat: avoid the converter's deprecated list-based
    # indexing before any converted module begins executing on MPS.
    install_slice_indexing_compatibility()

    def convert_graph(filename: str) -> Any:
        model = onnxslim.slim(onnx.load(model_dir / "onnx" / filename))
        if isinstance(model, tuple):
            model = model[0]
        if not isinstance(model, onnx.ModelProto):
            raise OptimizationError(f"onnxslim did not return a model for {filename}")
        # onnx2torch 1.5 supports the converter set used by opset 17, while
        # the release artifacts declare newer Shape operator versions.
        for opset in model.opset_import:
            if opset.domain in ("", "ai.onnx"):
                opset.version = 17
        # Public graphs contain optional empty Clip inputs which some converters reject.
        for node in model.graph.node:
            if node.op_type == "Clip":
                while node.input and not node.input[-1]:
                    del node.input[-1]
        converted = convert(model).to(device).eval()
        for parameter in converted.parameters():
            parameter.requires_grad_(False)
        return converted

    return tuple(convert_graph(name) for name in ("duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx", "vocoder.onnx"))


def _first_tensor(value: Any) -> Any:
    return value[0] if isinstance(value, (tuple, list)) else value


def _project_style_delta(style: Any, baseline: Any, maximum_l2_delta: float) -> None:
    """Project a style tensor into an L2 trust region without a host readback."""
    if maximum_l2_delta <= 0:
        raise OptimizationError("maximum style delta must be positive")
    import torch

    with torch.no_grad():
        delta = style - baseline
        scale = torch.clamp(torch.as_tensor(maximum_l2_delta, device=style.device) / delta.norm().clamp_min(1e-12), max=1.0)
        style.copy_(baseline + delta * scale)


class DifferentiableSupertonic3:
    """Frozen converted TTS graphs, leaving style vectors as optimization parameters."""

    def __init__(self, model_dir: Path, device: str) -> None:
        self.device = device
        self.duration_predictor, self.text_encoder, self.vector_estimator, self.vocoder = _load_torch_modules(model_dir, device)

    def waveform(self, text_ids: Any, text_mask: Any, style_ttl: Any, noisy_latent: Any, latent_mask: Any, steps: int) -> Any:
        import torch

        text_embedding = _first_tensor(self.text_encoder(text_ids, style_ttl, text_mask))
        latent = noisy_latent * latent_mask
        total_step = torch.full((text_ids.shape[0],), float(steps), device=self.device)
        for step in range(steps):
            current = torch.full((text_ids.shape[0],), float(step), device=self.device)
            latent = _first_tensor(self.vector_estimator(latent, text_embedding, style_ttl, latent_mask, text_mask, current, total_step))
        return _first_tensor(self.vocoder(latent))

    def duration_seconds(self, text_ids: Any, text_mask: Any, style_dp: Any) -> Any:
        prediction = _first_tensor(self.duration_predictor(text_ids, style_dp, text_mask))
        return prediction.reshape(prediction.shape[0], -1).sum(dim=1)


class SpeakerObjective:
    """Differentiable cosine loss against one reference or a speaker centroid."""

    def __init__(self, references: Sequence[str | Path], device: str) -> None:
        try:
            import torch
            import torchaudio
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as exc:
            raise OptimizationError("install speechbrain, torch, and torchaudio via the optimize extra") from exc
        self.torch = torch
        self.torchaudio = torchaudio
        self.device = device
        # Keep the speaker objective on the optimization device.  Running this
        # frozen model on CPU copied the complete generated waveform from MPS
        # every iteration and forced a Metal command-buffer synchronisation.
        # SpeechBrain 1.x recognizes only CPU/CUDA during Pretrained
        # construction and raises AttributeError for ``run_opts={"device":
        # "mps"}``.  Load through its CPU-only setup, then move its frozen
        # modules to MPS ourselves; EncoderClassifier.encode_batch consults
        # ``self.device`` for inputs and length tensors.
        from speechbrain.utils.fetching import LocalStrategy
        # Decebal-Fast-TTS change: SpeechBrain defaults to SYMLINK, which needs
        # Windows developer mode. COPY works on plain Windows accounts.
        self.encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(Path("models") / "speechbrain-ecapa"),  # Decebal-Fast-TTS: renamed folder
            run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY,
        ).eval()
        if device != "cpu":
            self.encoder.to(device)
            self.encoder.device = device
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        reference_paths = tuple(Path(reference) for reference in references)
        if not reference_paths:
            raise OptimizationError("speaker objective requires at least one reference")
        with torch.no_grad():
            embeddings = []
            for reference in reference_paths:
                reference_audio = prepare_audio(reference, target_sample_rate=16_000)
                target = torch.from_numpy(reference_audio.samples).unsqueeze(0).to(device)
                embeddings.append(torch.nn.functional.normalize(self._embed(target), dim=-1))
            self.references = tuple(embeddings)
            centroid = torch.stack(embeddings).mean(dim=0)
            self.reference = torch.nn.functional.normalize(centroid, dim=-1)

    def _embed(self, wave: Any) -> Any:
        return self.encoder.encode_batch(wave).squeeze(1)

    def loss(
        self,
        generated_44k: Any,
        reference_index: int | None = None,
        paired_weight: float = 0.0,
    ) -> Any:
        if not 0.0 <= paired_weight <= 1.0:
            raise OptimizationError("paired speaker weight must be between 0 and 1")
        if paired_weight and reference_index is None:
            raise OptimizationError("paired speaker loss requires a reference index")
        if reference_index is not None and not 0 <= reference_index < len(self.references):
            raise OptimizationError("paired speaker reference index is out of range")
        waveform = generated_44k.squeeze(1) if generated_44k.ndim == 3 else generated_44k
        at_16k = self.torchaudio.functional.resample(waveform, 44_100, 16_000)
        generated = self._embed(at_16k)
        left = self.torch.nn.functional.normalize(generated, dim=-1)
        right = self.torch.nn.functional.normalize(self.reference, dim=-1)
        centroid_loss = (1.0 - (left * right).sum(dim=-1)).mean()
        if not paired_weight:
            return centroid_loss
        paired = self.torch.nn.functional.normalize(
            self.references[reference_index], dim=-1
        )
        paired_loss = (1.0 - (left * paired).sum(dim=-1)).mean()
        return (1.0 - paired_weight) * centroid_loss + paired_weight * paired_loss


@dataclass(frozen=True)
class OptimizationResult:
    voice_path: Path
    checkpoint_path: Path
    device: str
    best_loss: float
    steps_completed: int
    optimized_dp: bool
    algorithm_version: str


def optimize_style(
    *,
    model_dir: str | Path,
    reference: str | Path,
    base_voice: str | Path,
    output: str | Path,
    reference_text: str | None = None,
    language: str = "ko",
    steps: int = 10,
    learning_rate: float = 0.0002,
    vocoder_steps: int = 8,
    optimize_dp: bool = False,
    loss_weights: LossWeights | None = None,
    checkpoint_path: str | Path | None = None,
    seed: int = 0,
    progress_interval: int = 25,
    allow_mps_cpu_fallback: bool = False,
    device_preference: str = "auto",
    max_ttl_delta: float = 0.1,
    max_dp_delta: float = 0.01,
    references: Sequence[str | Path] | None = None,
    reference_texts: Sequence[str] | None = None,
    training_seeds: Sequence[int] | None = None,
    paired_speaker_weight: float = 0.0,
    training_speed: float = 1.05,
) -> OptimizationResult:
    """Run the V2 TTL optimizer on the preferred accelerator."""
    if optimize_dp:
        raise OptimizationError(
            "style_dp optimization is disabled in V2 because it is disconnected from the "
            "differentiable waveform length; keep DP frozen until that path is redesigned"
        )
    if loss_weights and loss_weights.needs_same_text:
        raise OptimizationError(
            "unaligned F0/energy/pause/spectral waveform losses are disabled in V2; "
            "use ASR content verification and a TTL-only objective"
        )
    device = select_device(device_preference)
    try:
        return _optimize_style_on_device(
            model_dir=model_dir, reference=reference, base_voice=base_voice, output=output,
            reference_text=reference_text, language=language, steps=steps,
            learning_rate=learning_rate, vocoder_steps=vocoder_steps, optimize_dp=optimize_dp,
            loss_weights=loss_weights, checkpoint_path=checkpoint_path, seed=seed,
            progress_interval=progress_interval, max_ttl_delta=max_ttl_delta,
            max_dp_delta=max_dp_delta, references=references,
            reference_texts=reference_texts, training_seeds=training_seeds,
            paired_speaker_weight=paired_speaker_weight, training_speed=training_speed,
            device=device,
        )
    except Exception as exc:
        if device != "mps":
            raise
        if not allow_mps_cpu_fallback:
            raise OptimizationError(
                f"MPS optimization failed ({type(exc).__name__}: {exc}). "
                "No CPU fallback was started; rerun with --allow-mps-cpu-fallback to opt in."
            ) from exc
        print(f"MPS optimization failed ({type(exc).__name__}: {exc}); restarting on CPU.", flush=True)
        return _optimize_style_on_device(
            model_dir=model_dir, reference=reference, base_voice=base_voice, output=output,
            reference_text=reference_text, language=language, steps=steps,
            learning_rate=learning_rate, vocoder_steps=vocoder_steps, optimize_dp=optimize_dp,
            loss_weights=loss_weights, checkpoint_path=checkpoint_path, seed=seed,
            progress_interval=progress_interval, max_ttl_delta=max_ttl_delta,
            max_dp_delta=max_dp_delta, references=references,
            reference_texts=reference_texts, training_seeds=training_seeds,
            paired_speaker_weight=paired_speaker_weight, training_speed=training_speed,
            device="cpu",
        )


def _optimize_style_on_device(
    *,
    model_dir: str | Path,
    reference: str | Path,
    base_voice: str | Path,
    output: str | Path,
    reference_text: str | None = None,
    language: str = "ko",
    steps: int = 10,
    learning_rate: float = 0.0002,
    vocoder_steps: int = 8,
    optimize_dp: bool = False,
    loss_weights: LossWeights | None = None,
    checkpoint_path: str | Path | None = None,
    seed: int = 0,
    progress_interval: int = 25,
    max_ttl_delta: float = 0.1,
    max_dp_delta: float = 0.01,
    references: Sequence[str | Path] | None = None,
    reference_texts: Sequence[str] | None = None,
    training_seeds: Sequence[int] | None = None,
    paired_speaker_weight: float = 0.0,
    training_speed: float = 1.05,
    device: str,
) -> OptimizationResult:
    """Optimize TTL while DP remains frozen, after a real finite-gradient proof."""
    if steps < 1 or learning_rate <= 0 or progress_interval < 1 or max_ttl_delta <= 0 or max_dp_delta <= 0:
        raise OptimizationError("steps, learning rate, progress interval, and maximum style deltas must be positive")
    if not 0.0 <= paired_speaker_weight <= 1.0:
        raise OptimizationError("paired speaker weight must be between 0 and 1")
    if not np.isfinite(training_speed) or training_speed <= 0.0:
        raise OptimizationError("training speed must be finite and positive")
    import torch

    weights = loss_weights or LossWeights()
    weight_values = weights.to_dict()
    if any(not np.isfinite(value) or value < 0.0 for value in weight_values.values()):
        raise OptimizationError("loss weights must be finite and non-negative")
    if not any(weight_values.values()):
        raise OptimizationError("at least one loss weight must be positive")
    if weights.duration > 0.0 or weights.style_dp_drift > 0.0:
        raise OptimizationError("duration and DP drift losses are disabled while style_dp is frozen")
    if weights.needs_same_text:
        raise OptimizationError("unaligned waveform losses are disabled in V2")

    root = Path(model_dir)
    base = load_voice_style(base_voice)
    runtime = Supertonic3Runtime(root)
    reference_paths = tuple(Path(path) for path in references) if references else (Path(reference),)
    default_text = reference_text or "안녕하세요. 이것은 Supertonic 3 음성 스타일 최적화를 위한 테스트 문장입니다."
    texts = tuple(reference_texts) if reference_texts else (default_text,)
    if len(reference_paths) != len(texts):
        raise OptimizationError("references and reference_texts must contain the same number of items")
    if any(not text.strip() for text in texts):
        raise OptimizationError("reference texts must not be empty")
    seeds = tuple(training_seeds) if training_seeds is not None else (seed,)
    schedule = _training_schedule(len(texts), seeds)
    multi_training = len(reference_paths) > 1 or len(seeds) > 1
    differentiable = DifferentiableSupertonic3(root, device)
    objective = SpeakerObjective(reference_paths, device) if weights.speaker else None
    prepared_examples: list[tuple[Any, Any, np.ndarray]] = []
    for text in texts:
        text_ids_np, text_mask_np = runtime.prepare_text(text, language)
        duration = runtime.duration(text_ids_np, base, text_mask_np, training_speed)
        prepared_examples.append(
            (
                torch.from_numpy(text_ids_np).to(device),
                torch.from_numpy(text_mask_np).to(device),
                duration,
            )
        )
    training_cases: list[tuple[int, int, Any, Any, Any, Any]] = []
    for example_index, training_seed in schedule:
        text_ids, text_mask, duration = prepared_examples[example_index]
        noisy_np, latent_mask_np = runtime._noisy_latent(duration, training_seed)
        training_cases.append(
            (
                example_index,
                training_seed,
                text_ids,
                text_mask,
                torch.from_numpy(noisy_np).to(device),
                torch.from_numpy(latent_mask_np).to(device),
            )
        )
    ttl = torch.tensor(base.style_ttl, dtype=torch.float32, device=device, requires_grad=True)
    dp = torch.tensor(base.style_dp, dtype=torch.float32, device=device)
    base_ttl = ttl.detach().clone()
    parameters = [ttl]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    # A host scheduler consumes a Python float.  On MPS, only feed it at the
    # reporting cadence so it cannot synchronise every device iteration.
    scheduler_interval = progress_interval
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=max(1, max(25, steps // 20) // scheduler_interval),
        factor=0.5,
        min_lr=learning_rate * 0.01,
    )
    best_loss_tensor = torch.tensor(float("inf"), dtype=torch.float32, device=device)
    best_ttl, best_dp = ttl.detach().clone(), dp.detach().clone()
    best_component_tensors: dict[str, Any] = {}
    gradient_proven = False
    completed = 0
    last_components: dict[str, float] = {}
    started_at = monotonic()
    print(f"Optimization started on {device}: {steps} steps (progress every {progress_interval} steps).", flush=True)
    # Evaluate state 0 and every updated state through state N.  The extra final
    # forward pass ensures the Nth update can become the measured best result.
    for state_index in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        example_index, active_seed, text_ids, text_mask, noisy, latent_mask = training_cases[
            state_index % len(training_cases)
        ]
        generated = differentiable.waveform(text_ids, text_mask, ttl, noisy, latent_mask, vocoder_steps)
        component_losses: dict[str, Any] = {}
        if objective:
            component_losses["speaker"] = objective.loss(
                generated,
                reference_index=example_index,
                paired_weight=paired_speaker_weight,
            )
        if weights.style_ttl_drift:
            component_losses["style_ttl_drift"] = torch.sum((ttl - base_ttl) ** 2)
        total_loss = sum(
            (getattr(weights, name) * value for name, value in component_losses.items()),
            torch.zeros((), dtype=torch.float32, device=device),
        )
        # Checking a device scalar in Python forces an MPS synchronisation.  A
        # CPU run retains per-step validation; MPS validates at each reported
        # step together with its single intentional host readback below.
        if device != "mps" and not torch.isfinite(total_loss):
            raise OptimizationError(f"non-finite loss at state {state_index}")
        # The loss above describes the current tensors, so snapshot the current
        # tensors before applying the optimizer update.  This keeps best_loss
        # and the exported best style in the same state.
        # Losses from different reference/seed pairs are not directly
        # comparable. V3 therefore exports the final state after a complete
        # stochastic schedule; V2 retains minimum-loss checkpoint selection.
        if multi_training:
            is_best = torch.as_tensor(state_index == steps, device=device)
        else:
            is_best = total_loss.detach() < best_loss_tensor
        best_loss_tensor = torch.where(is_best, total_loss.detach(), best_loss_tensor)
        best_ttl = torch.where(is_best, ttl.detach(), best_ttl)
        best_dp = torch.where(is_best, dp.detach(), best_dp)
        for name, value in component_losses.items():
            previous = best_component_tensors.get(name, value.detach())
            best_component_tensors[name] = torch.where(is_best, value.detach(), previous)

        should_report = (
            state_index == 0
            or state_index == steps
            or state_index % progress_interval == 0
        )
        if should_report:
            loss_value = float(total_loss.detach().cpu())
            if not np.isfinite(loss_value):
                raise OptimizationError(f"non-finite loss at state {state_index}")
            stacked_components = torch.stack(tuple(component_losses.values())).detach().cpu().tolist()
            last_components = dict(zip(component_losses, stacked_components, strict=True))
            if not multi_training:
                scheduler.step(loss_value)
            elapsed = monotonic() - started_at
            if state_index == 0:
                print(f"state 0/{steps} | initial loss: {loss_value:.6f}", flush=True)
            else:
                remaining = (elapsed / state_index) * (steps - state_index)
                print(
                    f"state {state_index}/{steps} | loss: {loss_value:.6f} | "
                    f"example: {example_index + 1}/{len(texts)} | seed: {active_seed} | "
                    f"elapsed: {elapsed:.1f}s | ETA: {remaining:.1f}s",
                    flush=True,
                )
        if state_index == steps:
            break

        total_loss.backward()
        if not gradient_proven:
            gradient = ttl.grad
            if gradient is None or not torch.isfinite(gradient).all() or float(gradient.abs().sum()) == 0.0:
                raise OptimizationError("gradient gate failed: style_ttl did not receive a finite nonzero gradient")
            gradient_proven = True
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        optimizer.step()
        _project_style_delta(ttl, base_ttl, max_ttl_delta)
        completed = state_index + 1
    best_loss = float(best_loss_tensor.detach().cpu())
    if paired_speaker_weight:
        algorithm_version = "V4-PAIRED-TTL"
    else:
        algorithm_version = "V3-MULTI-TTL" if multi_training else "V2-TTL"
    metadata = {
        "source_file": str(reference),
        "source_files": [str(path) for path in reference_paths],
        "reference_texts": list(texts),
        "training_seeds": list(seeds),
        "training_speed": training_speed,
        "paired_speaker_weight": paired_speaker_weight,
        "vocoder_steps": vocoder_steps,
        "checkpoint_selection": "final_state" if multi_training else "minimum_loss",
        "target_sample_rate": 44_100,
        "algorithm_version": algorithm_version,
        "optimized_dp": optimize_dp,
        "steps": completed,
        "best_loss": best_loss,
        "loss_weights": weights.to_dict(),
        "max_ttl_delta": max_ttl_delta,
        "max_dp_delta": max_dp_delta if optimize_dp else None,
        "best_loss_components": {
            name: float(value.detach().cpu()) for name, value in best_component_tensors.items()
        },
        "last_loss_components": last_components,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    # Keep runtime defaults chosen during human listening review when a voice
    # is refined further. Training provenance is rebuilt above, so stale
    # optimization metadata is not inherited.
    for key in (
        "recommended_speed",
        "recommended_seed",
        "timing_reference",
        "timing_reference_text",
        "timing_reference_duration_seconds",
        "excluded_reference",
    ):
        if key in base.metadata:
            metadata[key] = base.metadata[key]
    metadata["parent_voice"] = str(base_voice)
    destination = save_voice_style(output, VoiceStyle(best_ttl.cpu().numpy().astype(np.float32), best_dp.cpu().numpy().astype(np.float32), metadata))
    checkpoint = Path(checkpoint_path or Path("checkpoints") / f"{destination.stem}.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"style_ttl": best_ttl.cpu(), "style_dp": best_dp.cpu(), "reference": str(reference), "references": [str(path) for path in reference_paths], "algorithm_version": metadata["algorithm_version"], "best_loss": best_loss}, checkpoint)
    # Export gate: schema reload plus final baseline synthesis.
    exported = load_voice_style(destination)
    verification_wav, _ = runtime.synthesize("안녕하세요.", exported, language, steps=vocoder_steps, seed=seed)
    if not len(verification_wav):
        raise OptimizationError("export gate failed: reloaded style synthesized empty audio")
    return OptimizationResult(destination, checkpoint, device, best_loss, completed, optimize_dp, algorithm_version)
