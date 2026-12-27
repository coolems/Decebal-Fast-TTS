# Decebal-Fast-TTS

Local Romanian text-to-speech on **Supertonic 3** (ONNX, on-device, no API calls).
The voice is a WAV recording in `voices/` - `voices/f01.wav` by default. Pick another
with `--voice` (`m01` or a path to a WAV).

## What it does

1. Reads a text file and splits it into sentences at `.` `:` `;` `!` `?` (`test/text_sample.txt` by default); empty parts are dropped.
   A sentence over 150 characters is cut at commas (at spaces when a chunk is still too long) before synthesis.
2. Derives a Supertonic voice style from the recording (cached beside it as `voices/<name>.style.json`,
   rebuilt when the WAV changes).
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
.venv\Scripts\python speak.py --voice m01
```

`--voice` accepts a recording in `voices/` by name (`f01`, `m01`) or a
WAV path; the default is `f01` (`voices/f01.wav`). Each recording has its own style cache
beside it (`f01.wav` -> `f01.style.json`): built on the first request and
reused on the following ones until the WAV changes.

Options:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--text` | `test/text_sample.txt` | text file, split into sentences at `.` `:` `;` `!` `?` |
| `--no_split` | off | speak the whole text as one part -> one wav file |
| `--voice` | `f01` | recording in `voices/`: a name (`f01`, `m01`) or a WAV path |
| `--outdir` | folder of `--text` | where `line_NN.wav` are written |
| `--steps` | `10` | denoising steps: 5 fast, 12 highest quality |
| `--speed` | `0.95` | 0.7 slow - 2.0 fast (base speed of the sentence loop) |
| `--silence` | `0.3` | single-pass path only (voice probes); the sentence loop joins with 350 ms |
| `--seed` | `1000` | base seed: line N starts at seed + (N-1)*1000, each sentence +100 |
| `--adapt` | off | slow a sentence that is spoken too fast |
| `--gpu` | off | run the synthesis on the GPU (CUDAExecutionProvider) |
| `--rebuild` | off | force a fresh style build |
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
core/voice.py       voices/*.wav -> Supertonic style JSON (ECAPA identity match)
core/train_voice.py gradient voice clone (slow, closer match)
addons/math_addon.py  math blocks -> spoken Romanian (applied by speak.py)
addons/text_conversion_addon.py  written forms -> spoken words (applied by speak.py)
requirements.txt    pinned dependencies
models/supertonic-3/       Supertonic 3 ONNX weights + LICENSE (OpenRAIL-M) + preset styles
models/speechbrain-ecapa/  SpeechBrain ECAPA checkpoint (Apache-2.0), speaker identity scoring
voices/f01.wav            default voice (voices/m01.wav: male example)
voices/f01.style.json     its derived style, cached by the SHA-256 of f01.wav
test/text_sample.txt      10 Romanian sentences with diacritics
vendor/voice-builder/     MIT voice-style optimizer (see LICENSES.md)
```

## How a recording becomes a voice

Supertonic does not take audio as a voice; a voice is a style JSON
(`style_ttl` 1x50x256 + `style_dp` 1x8x16). So `core/voice.py` measures identity instead:

1. The recording (e.g. `voices/f01.wav`) is resampled to 16 kHz and embedded with SpeechBrain ECAPA-TDNN.
2. Each built-in preset is synthesized once (a Romanian probe sentence) and embedded the same way.
3. The best preset and blends of the top presets are tried; the highest cosine similarity wins
   and is written beside the recording: `f01.wav` -> `voices/f01.style.json`.

That is a fast identity match, not a full clone. The cache is stamped with the SHA-256 of
the recording, so swapping the WAV rebuilds the style automatically. The JSON name follows
the WAV name, so `--voice m01` opens `voices/m01.style.json` directly - no scanning
when `voices/` holds many styles.

## Closer clone

```bat
.venv\Scripts\python core\train_voice.py --steps 60
.venv\Scripts\python core\train_voice.py --steps 200 --reference-text voices\voice.txt
```

`core/train_voice.py` uses the vendored MIT optimizer: model weights and `style_dp` stay frozen,
only `style_ttl` is trained against the ECAPA embedding of the reference, inside a trust
region (`--max-ttl-delta 0.1`). Roughly 5 s per step on a desktop CPU, so 200 steps is about
15 minutes. `--reference-text` is the transcript of the recording (recommended). The trained
JSON is stamped with the SHA-256 of the recording and named after it (`f01.wav` ->
`f01.style.json`), so `speak.py` keeps using it until the WAV changes.

## Romanian

`lang="ro"` is native in Supertonic 3. The diacritics ă â î ș ț are handled by NFKD
decomposition in the model's unicode indexer (verified: `ă -> a + breve`, both indexed, and
`validate_text` reports no unsupported characters for the sample file). Output is 44.1 kHz.

Supertonic **2** has no Romanian diacritics in its indexer - this project uses Supertonic 3.

## Recording tips

Quiet room, 1-3 minutes of natural speech, one speaker, no music or overlap. Ten seconds
works but gives a weaker match. Any sample rate is accepted (resampled to 16 kHz for the
identity embedding). `voices/m01.wav` is kept as a second example voice:
`.venv\Scripts\python speak.py --voice m01`.

## License and attribution

- Code in this repo: **MIT** (`LICENSE`).
- Supertonic 3 weights: **OpenRAIL-M** (`models/supertonic-3/LICENSE` ships with them); its use
  restrictions travel with every copy and with derived voice styles.
- SpeechBrain ECAPA checkpoint: **Apache-2.0**.
- `vendor/voice-builder/`: third-party **MIT** code, its LICENSE/NOTICE kept beside it.
- `voices/*.wav`: recordings of real people. No license is granted for a speaker's voice
  or identity - clone only voices you own or have explicit permission to use.

Full inventory: `LICENSES.md`. Not affiliated with Supertone Inc.
