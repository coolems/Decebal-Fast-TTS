# Third-party notices

## Engine code — derived from OmniVoice (Apache-2.0)

The synthesis engine in `decebal_tts/` (model, generation loop, utils)
was ported from **OmniVoice** by k2-fsa
(https://github.com/k2-fsa/OmniVoice), released under the Apache
License 2.0. The package was renamed (`omnivoice` -> `decebal_tts`,
`OmniVoice` -> `DecebalTTS`) and trimmed to the inference path only
(no training, eval, demo or FlashInfer code). The full Apache-2.0
license text is in `LICENSE`; this file preserves the required
attribution. Modifications are the Decebal-Fast-TTS project's own work.

Only **inference** code was taken. Training/eval/demo modules from
upstream were not copied.

## Model weights — NOT in this repository

This repository contains **no pretrained weights**. By default
`speak.py` downloads `k2-fsa/OmniVoice` from Hugging Face, whose
weights are licensed **CC-BY-NC** (non-commercial) by their authors —
interim only. For a commercially free setup, train a checkpoint on
data you have rights to and pass it with `--model <local-folder>`.
See `LICENSES.md`.

## Voice recordings

`voices/*.wav` are recordings of real people. No license is granted
for a speaker's voice or identity — clone only voices you own or have
explicit permission to use, and label generated audio as synthetic
where that matters.

## Addons

`addons/` (math, text conversion, filter) is original code written
for this project, MIT.
