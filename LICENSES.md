# License inventory — Decebal-Fast-TTS

This is an inventory, not legal advice.

## This project's own code

`speach.py`, `decebal_tts/cli.py`,
`addons/` (math, text conversion, filter), `core/text_utils.py`,
`pyproject.toml`, `requirements.txt` and the docs:
**MIT** (see `LICENSE`).

## Engine code — derived from OmniVoice (Apache-2.0)

`decebal_tts/` (model, generation loop, utils) was ported from
**OmniVoice** by k2-fsa (https://github.com/k2-fsa/OmniVoice), released
under the **Apache License 2.0**. The package was renamed
(`omnivoice` → `decebal_tts`, `OmniVoice` → `DecebalTTS`) and trimmed
to the inference path only (no training, eval, demo or FlashInfer
code). The full Apache-2.0 text is in `LICENSE`; attribution is
preserved in `THIRD_PARTY_NOTICES.md`. Modifications are this
project's own work.

## Model weights — NOT in this repository

No pretrained weights are shipped. By default `speak.py` downloads
`k2-fsa/OmniVoice` from Hugging Face, whose weights are licensed
**CC-BY-NC** (non-commercial) by their authors — interim only. For a
commercially free setup, train a checkpoint on data you have rights
to and pass it with `--model <local-folder>`. The weights also depend
on a pretrained base LLM (Qwen3) and the Higgs audio tokenizer, so
check those licenses for your own checkpoint too.

## Voice recordings

`voices/*.wav` are recordings of real people. No license is granted
for a speaker's voice or identity — clone only voices you own or have
explicit permission to use, and label generated audio as synthetic
where that matters.
