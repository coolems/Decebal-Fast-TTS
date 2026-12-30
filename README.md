# Decebal-Fast-TTS

Local Romanian text-to-speech on **Supertonic 3** (ONNX, on-device, no API calls).
The voice is a WAV recording in `voices/` - `voices/F1.wav` by default. Voices are named
like the Supertonic presets: `F1`..`F5` female, `M1`..`M5` male. Pick one with `--voice`
(`F2` or a path to a WAV).

## What it does

1. Reads a text file and splits it into sentences at `.` `:` `;` `!` `?` (`test/text_sample.txt` by default); empty parts are dropped.
   A sentence over 150 characters is cut at commas (at spaces when a chunk is still too long) before synthesis.
2. Clones the recording into a Supertonic voice style (the WavLM-gradient clone of
   `core/clone_voice.py`) and caches it beside the recording as `voices/<name>.style.json`,
   rebuilt when the WAV changes. A recording with no style JSON is cloned on its first
   request; the clone is also copied to `models/supertonic-3/voice_styles/<name>.json`.
3. Synthesizes each sentence in Romanian and writes `line_01.wav`, `line_02.wav`, ...
   **in the same folder as the text file** (44.1 kHz, mono, PCM 16).
   With `--no_split` the whole text is spoken into one `line_01.wav`.
4. Sentences are streamed: the parser yields a sentence as soon as its terminator is
   seen and it is handed to the synthesizer at once; the wav of the previous sentence
   is written while the next sentence is being synthesized (one worker thread).

## Requirements

- Python 3.12 (3.11+ works). CPU works out of the box; `--gpu` needs an NVIDIA GPU
  and the CUDA build of ONNX Runtime (see GPU below).
- **Git LFS**: the model weights and voice recordings are LFS objects.
- ~1 GB free disk (weights ~392 MB, speaker checkpoint ~89 MB, venv ~1.2 GB).
- Voice cloning runs in the CUDA trainer venv `.venv_trainer` (PyTorch cu128, ~6 GB;
  `init_trainer.bat`) and needs an NVIDIA GPU.

## Install

```bat
git lfs install
git clone https://github.com/coolems/Decebal-Fast-TTS
cd Decebal-Fast-TTS
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On Linux/macOS use `.venv/bin/python` everywhere instead of `.venv\Scripts\python`.

Always run the scripts with **this project's interpreter**. A system Python has no
`speechbrain` and `speak.py` will fail with `ModuleNotFoundError`.

## Run

```bat
.venv\Scripts\python speak.py
.venv\Scripts\python speak.py --voice F2
```

`--voice` accepts a recording in `voices/` by name (`F1`..`F5`, `M1`..`M5`) or a
WAV path; the default is `F1` (`voices/F1.wav`). Each recording has its own style cache
beside it (`F1.wav` -> `F1.style.json`): cloned on the first request and
reused on the following ones until the WAV changes. A new recording without a style
JSON is cloned automatically on its first request (the same JSON is mirrored to
`models/supertonic-3/voice_styles/<name>.json`).

Options:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--text` | `test/text_sample.txt` | text file, split into sentences at `.` `:` `;` `!` `?` |
| `--no_split` | off | speak the whole text as one part -> one wav file |
| `--voice` | `F1` | recording in `voices/`: a name (`F1`..`F5`, `M1`..`M5`) or a WAV path |
| `--outdir` | folder of `--text` | where `line_NN.wav` are written |
| `--steps` | `10` | denoising steps: 5 fast, 12 highest quality |
| `--speed` | `1.3` | 0.7 slow - 2.0 fast (base speed of the sentence loop) |
| `--silence` | `0.3` | single-pass path only (voice probes); the sentence loop joins with 350 ms |
| `--seed` | `1000` | base seed: line N starts at seed + (N-1)*1000, each sentence +100 |
| `--adapt` | off | slow a sentence that is spoken too fast |
| `--gpu` | off | run the synthesis on the GPU (CUDAExecutionProvider) |
| `--rebuild` | off | force a fresh voice clone |
| `--verbose` | off | print the progress report; without it `speak.py` prints nothing |

## GPU

`--gpu` points the Supertonic ONNX sessions at CUDA (`CUDAExecutionProvider`, with the
CPU provider kept as a fallback). It needs the `onnxruntime-gpu` package, which replaces
`onnxruntime` - both install the same `onnxruntime` module, so keep only one of them:

```bat
.venv\Scripts\python -m pip uninstall -y onnxruntime
.venv\Scripts\python -m pip install "onnxruntime-gpu[cuda,cudnn]>=1.27"
```

The `[cuda,cudnn]` extra brings the NVIDIA CUDA/cuDNN DLLs as pip packages (CUDA 13
for onnxruntime-gpu 1.27+); `onnxruntime.preload_dlls()` loads them at startup before
the sessions are created. Without `--gpu` the CPU provider is used, exactly as before.

`core/engine.py` builds the four CUDA sessions itself with `cudnn_conv_algo_search=DEFAULT`.
The ONNX Runtime default (EXHAUSTIVE) picks a depthwise-conv kernel that is 3.5x slower
on this model: 480 -> 137 ms per denoising step (a 17 s sentence: 6.2 s -> 1.9 s).
The 16-sentence sample takes 50.8 s on CPU and 34.7 s with `--gpu`.
A CUDA graph capture brings one step to 16 ms, but ORT 1.32 keeps a single graph per
session and a new shape needs a fresh capture (~0.7 s) plus a new session (~0.6 s), so
it does not pay off when every sentence has its own shape; it is not used.

## Math text

Every line goes through `addons/math_addon.py` before synthesis. Math blocks
(numbers, `+ - * / ^ % = < > ( )` and spaces, with at least one number and one
operator) become Romanian words; the rest of the line is left untouched:

    (80-30)*5-4=x  ->  paranteză deschisă optzeci minus treizeci paranteză
                       închisă înmulțit cinci minus patru egal x

`+` plus, `-` minus, `*` înmulțit, `/` împărțit, `=` egal, `(` `)` paranteză
deschisă / paranteză închisă, `^` la puterea, `%` procente, `<` mai mic,
`>` mai mare. Numbers up to 999999 are written as words (21000 -> "douăzeci
și una de mii"); a decimal point is read `punct` (3.14 -> "trei punct
paisprezece"); a number above 999999 is read digit by digit.

Numbers outside a math block are spelled out too. Every digit is read on its
own when the number has a leading zero (`0001` -> "zero zero zero unu"), is
above 999999, is attached to letters (`RO51` -> "RO cinci unu") or belongs to
a group of numbers:

    RO51 INGB 0001 0000 0001 8827  ->  RO cinci unu INGB zero zero zero unu
                                       zero zero zero zero zero zero zero unu
                                       opt opt doi șapte

Any other number is read as a number word (27 -> "douăzeci și șapte"). A block
whose numbers have a leading zero (`07.12`) is a code, not a formula: its
numbers are read digit by digit and the symbols stay as written.

## Text conversion

`addons/text_conversion_addon.py` replaces known written forms with the words the
voice should say. Current candidates:

    etc.  ->  ecetera
    cutie ->  cutíe   (stress on i)
    demonstra ->  démonstra   (stress on de)

The match is whole-word and case-insensitive; a leading capital is kept
(`Etc.` -> `Ecetera`). Add new candidates to `_REPLACEMENTS` in the module.
`speak.py` applies it after `MathAddon` and before `FilterAddon`.

## Character filter

Supertonic rejects characters its unicode indexer does not know: a Romanian text with
„ ” or a bullet fails inside synthesize() with
`ValueError: Found 1 unsupported character(s): ['„']`.
`addons/filter_addon.py` keeps what a keyboard can type - a-z A-Z, digits, ASCII
punctuation, Romanian diacritics ă â î ș ț (and the cedilla forms ş ţ), the accented í Í é É
used by text_conversion_addon, and whitespace - and drops everything else. `speak.py` runs every part through
`FilterAddon` after `MathAddon` and `TextConversionAddon`:

    un fel de „carte de vizită”  ->  un fel de carte de vizită

## Natural pacing (sentence loop)

`speak.py` splits the text into sentences (at `.`, `:`, `;`, `!`, `?`) and writes
one WAV per sentence; `--no_split` writes the whole text into one WAV instead.
In both cases the sentence loop works sentence by sentence: every sentence is
synthesized on its own and the takes are joined with a 350 ms pause.

- **Fixed seed.** Each sentence take is rendered after `np.random.seed(seed)`
  with seed = `--seed` (default 1000) + sentence index * 100, and +1000 per line.
  Supertonic's sampler is noisy and an unseeded take can restart a word
  ("res ... respectului"); the fixed seed makes a good take repeatable.
- **Adaptive speed.** The syllable rate is measured per sentence (vowels of the
  text, digits read as numbers, divided by the trimmed take length). A sentence
  above min(1.08 * the line's median rate, 6.0 syllables/s) is re-synthesized
  with speed * target / rate (never below 0.70). Off by default; `--adapt` switches it on.
- **Long sentences.** A sentence over 150 characters is cut at commas into chunks
  (each chunk packed up to 150 chars), and a chunk that is still longer is cut at
  spaces (a spelled-out formula has no commas: the 417-char math line used to be
  one take and lost the end of "împărțit"); every chunk is a take of its own with
  its own seed and the chunks join with the same 350 ms pause. Supertonic repeats
  words on long takes (the 314-char first sentence of the sample glitched on 8 of
  18 seeds); the comma chunks came out clean.
- **Edge trim.** Sentence edges are trimmed (15 ms margin, 5 ms fade) before the join.
- **"și" gaps.** A gap touching the [ʃ] of "și" is cut to 14 ms in front of
  "și" (28 ms on the seam after it, "și | șapte", so the next word is not rushed);
  in front of "și" it is cut even when up to 400 ms long. The [ʃ] counts when it
  lasts at least 80 ms after the gap. Every other dip inside a take is left
  alone: cutting those chopped syllables inside words.

`engine.speak(..., natural=True, ...)` is this path; `natural=False` (default)
keeps the single synthesize() call used by the core/voice.py probes.

## Layout

```
speak.py            entry point: voice WAV + text file -> line_NN.wav
core/engine.py      Supertonic 3 runtime + sentence loop (models/supertonic-3/, lang="ro")
core/text_utils.py  sentence split + Romanian syllable count
core/voice.py       voices/*.wav -> Supertonic style JSON (cache, resolve_style)
core/clone_voice.py standard voice clone: WavLM gradient (vendor/supertonic-embed)
core/train_voice.py older ECAPA gradient trainer (vendor/voice-builder)
addons/math_addon.py  math blocks -> spoken Romanian (applied by speak.py)
addons/text_conversion_addon.py  written forms -> spoken words (applied by speak.py)
requirements.txt    pinned dependencies
models/supertonic-3/       Supertonic 3 ONNX weights + LICENSE (OpenRAIL-M) + voice styles
                           F1..F5, M1..M5: factory presets, replaced by the clone of the voice of the same name
models/speechbrain-ecapa/  SpeechBrain ECAPA checkpoint (Apache-2.0), speaker identity scoring
voices/F1.wav             default voice (F2..F5, M1..M5: the other voices; F=female, M=male)
voices/F1.style.json      its cloned style, cached by the SHA-256 of F1.wav
test/text_sample.txt      10 Romanian sentences with diacritics
vendor/supertonic-embed/  WavLM style extractor used by core/clone_voice.py (see LICENSES.md)
vendor/voice-builder/     MIT voice-style optimizer (see LICENSES.md)
```

## Voice cloning (standard)

Supertonic does not take audio as a voice; a voice is a style JSON
(`style_ttl` 1x50x256 + `style_dp` 1x8x16). `core/clone_voice.py` builds it with the
vendored WavLM extractor (`vendor/supertonic-embed`, kdrkdrkdr/supertonic.embed):

1. `style_ttl` (timbre) is gradient-inverted against the mean/std statistics of WavLM-Large
   layer 4 of the recording (no transcript needed).
2. `style_dp` (duration) is fitted to the recording's speaking rate.
3. The result is stamped with the SHA-256 of the recording and written beside it:
   `voices/F1.wav` -> `voices/F1.style.json`. The same JSON is copied to
   `models/supertonic-3/voice_styles/F1.json` (the voice takes the preset slot of its name).

`core.voice.resolve_style` runs the clone automatically when a recording has no style
JSON yet or its WAV changed; later requests reuse the JSON. A clone takes ~25-40 min on
the GPU (the `timbre` section of `vendor/supertonic-embed/src/config.yaml` holds the
threshold `0.24`, the learning rate and the `max_steps` cap).

Explicit clone (same pipeline):

```bat
.venv\Scripts\python core\clone_voice.py F2
.venv\Scripts\python speak.py --voice F2 --rebuild
```

The clone runs in the CUDA trainer interpreter `.venv_trainer` (PyTorch cu128,
transformers, onnx2torch). Create it once:

```bat
init_trainer.bat
```

WavLM-Large is downloaded once into `.hf_cache/` (about 1.2 GB).

The older ECAPA path is still there: `core/train_voice.py` (vendor/voice-builder) trains
`style_ttl` against the SpeechBrain ECAPA embedding on CPU, and `build_style(mode="fast")`
in `core/voice.py` searches preset blends. Neither is used by `speak.py` any more.

## Romanian

`lang="ro"` is native in Supertonic 3. The diacritics ă â î ș ț are handled by NFKD
decomposition in the model's unicode indexer (verified: `ă -> a + breve`, both indexed, and
`validate_text` reports no unsupported characters for the sample file). Output is 44.1 kHz.

Supertonic **2** has no Romanian diacritics in its indexer - this project uses Supertonic 3.

## Recording tips

Quiet room, 1-3 minutes of natural speech, one speaker, no music or overlap. Ten seconds
works but gives a weaker match. Any sample rate is accepted. Voices are named like the
Supertonic presets: `F1`..`F5` female, `M1`..`M5` male; drop a new WAV in `voices/` and
it is cloned on its first request. `voices/F2.wav` is the other example voice:
`.venv\Scripts\python speak.py --voice F2`.

## License and attribution

- Code in this repo: **MIT** (`LICENSE`).
- Supertonic 3 weights: **OpenRAIL-M** (`models/supertonic-3/LICENSE` ships with them); its use
  restrictions travel with every copy and with derived voice styles.
- SpeechBrain ECAPA checkpoint: **Apache-2.0**.
- `vendor/voice-builder/`: third-party **MIT** code, its LICENSE/NOTICE kept beside it.
- `voices/*.wav`: recordings of real people. No license is granted for a speaker's voice
  or identity - clone only voices you own or have explicit permission to use.

Full inventory: `LICENSES.md`. Not affiliated with Supertone Inc.
