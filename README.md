# Decebal-Fast-TTS

Local Romanian text-to-speech with **zero-shot voice cloning**. The
voice comes from a short reference recording in `voices/` (3–10 s,
mono, 24 kHz) — the engine clones it in seconds and speaks in it.
No API calls; everything runs on your machine (CPU by default, `--gpu`
for CUDA).

The synthesis engine is `decebal_tts/` — our own renamed port of the
OmniVoice inference path (Apache-2.0, see `THIRD_PARTY_NOTICES.md`).
**No pretrained weights are in this repo.** By default `speak.py`
uses the `k2-fsa/OmniVoice` checkpoint from Hugging Face (CC-BY-NC,
interim only); pass `--model <local-folder>` to use a checkpoint you
trained yourself.

## Quick start

```bat
git clone https://github.com/coolems/Decebal-Fast-TTS
cd Decebal-Fast-TTS
init.bat
```

On Linux/macOS create the venv and install manually:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
```

Then:

```bat
.venv\Scripts\python speak.py --text "Bună, acesta este un test." --voice M4 --output out.wav
.venv\Scripts\python speak.py --text-file my_text.txt --voice M4 --gpu
```

Always run with **this project's interpreter**. The first run
downloads the model (~3.3 GB) into the Hugging Face cache; later runs
use the local snapshot directly (no hub check).

## What it does

1. The text runs through the **addons** (see below) — math symbols
   and written forms become spoken Romanian words.
2. On first use, the voice is prepared from `voices/<VOICE>.wav`
   (trimmed to a 3–10 s continuous-speech window, 24 kHz mono,
   −1 dBFS peak, saved as `voices/clones/<VOICE>_ref.wav`) and cloned,
   then cached as `voices/<VOICE>_voice_clone.pt`; later runs load the
   cache. A fresh clone auto-transcribes the prepared reference with
   Whisper unless `--ref_text` is given.
3. `--text` writes one WAV. `--text-file` writes one `line_01.wav`,
   `line_02.wav`, … per sentence in the text file's folder
   (`--no_split` speaks the whole file as one part, sentences joined
   with `--pause` seconds of silence).
4. Every run prints a timing report (imports, model load, prompt,
   generation, write, total).

## Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--text` | — | Text to synthesize (one WAV; needs `--output`) |
| `--text-file` | — | Text file: one WAV per sentence |
| `--output` | required with `--text` | Output WAV path; missing = error, nothing saved |
| `--outdir` | folder of `--text-file` | Where `line_NN.wav` are written |
| `--no_split` | off | Speak the whole `--text-file` as one part |
| `--pause` | 0.35 | Silence between sentences of a single part |
| `--no-addons` | off | Skip math / text-conversion / filter addons |
| `--voice` | `M4` | Voice id (`M4`, `F1`, `F2`, `M1`, `M3`, `M5`) |
| `--gpu` | off (CPU) | Use CUDA; CPU always uses all available threads |
| `--speed` | 1.0 | Speaking speed factor (>1 faster, <1 slower) |
| `--num_steps` | 18 | Decoding steps: 2 super fast/low quality, 32 full quality |
| `--guidance_scale` | 2.0 | Classifier-free guidance scale |
| `--attn` | `sdpa` | Attention implementation |
| `--dtype` | `auto` | `auto` = float16 on GPU, float32 on CPU |
| `--model` | `k2-fsa/OmniVoice` | HF id or local snapshot folder (own checkpoint) |
| `--language` | `ro` | Language id |
| `--ref_text` | — | Reference transcript; skips Whisper on first clone |
| `--rebuild` | off | Discard the cached voice prompt and re-clone |
| `--verbose` | off | Log each sentence as it is generated |

## Math text (addons)

`addons/math_addon.py` rewrites math blocks (numbers, `+ - * / ^ % = < > ( )`
and spaces, with at least one number and one operator) into Romanian
words; the rest of the line is left untouched:

    (80-30)*5-4=x  ->  paranteză deschisă optzeci minus treizeci paranteză
                       închisă înmulțit cinci minus patru egal x

Numbers up to 999999 become words (`21000` → "douăzeci și una de mii");
a decimal point is read `punct` (`3.14` → "trei punct paisprezece");
numbers above 999999, leading-zero codes (`0001`, `07.12`) and
letter-attached numbers (`RO51` → "RO cinci unu") are read digit by
digit.

`addons/text_conversion_addon.py` replaces written forms with the
words the voice should say (`etc.` → `ecetera`, `cutie` → `cutíe`).
`addons/filter_addon.py` drops characters a keyboard cannot type
(typographic quotes „ ”, dashes, bullets, emoji), keeping Romanian
diacritics. `speak.py` applies them in the order
Math → TextConversion → Filter.

## Voice cloning

Drop a reference recording in `voices/` (e.g. `M6.wav`) and just run —
it is prepared (trimmed to a 3–10 s window, 24 kHz mono, −1 dBFS
peak) and cloned automatically on first use, whatever the name:

```bat
.venv\Scripts\python speak.py --text "..." --voice M6 --output out.wav --ref_text "transcrierea referinței"
```

Supplying `--ref_text` skips Whisper ASR entirely on the first clone.

## Layout

```
speak.py              entry point (thin wrapper over decebal_tts.cli)
decebal_tts/          synthesis engine (renamed OmniVoice inference path)
  cli.py              argument parsing, addons, model load, timing report
  models/decebal_tts.py   DecebalTTS model + generation loop
  utils/              audio, duration, lang_map, text, voice_design, common
addons/               math / text-conversion / filter (applied before synthesis)
core/text_utils.py    sentence splitting
voices/               reference recordings + clone prompts + clones/ (prepared refs)
pyproject.toml        packaging (uv / hatchling, CUDA torch index)
```

## License and attribution

- This project's own code: **MIT**.
- Engine code (`decebal_tts/`): derived from **OmniVoice** by k2-fsa,
  **Apache-2.0** (`LICENSE` + `THIRD_PARTY_NOTICES.md`).
- Model weights: **not included**. The default `k2-fsa/OmniVoice`
  checkpoint is **CC-BY-NC** — interim only; train your own
  checkpoint for commercial use.
- `voices/*.wav`: recordings of real people — no license is granted
  for a speaker's voice or identity.

Full inventory: `LICENSES.md`. Not affiliated with k2-fsa.
