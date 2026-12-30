# License inventory - Decebal-Fast-TTS

Verified against the installed packages in `.venv` and the upstream license texts.
This is an inventory, not legal advice.

## This project's own code
`core/engine.py`, `core/voice.py`, `core/train_voice.py`, `core/text_utils.py`, `speak.py`,
`requirements.txt`, the docs and `test/text_sample.txt` written for Decebal-Fast-TTS:
**MIT** (see `LICENSE`).

## Model assets (shipped in `models/`, tracked with Git LFS)
| Component | Source | Revision | License | Handling |
| --- | --- | --- | --- | --- |
| Supertonic 3 weights + preset voice JSONs | https://huggingface.co/Supertone/supertonic-3 | commit `724fb5abbf5502583fb520898d45929e62f02c0b` (the revision pinned by supertonic 1.3.1) | **BigScience OpenRAIL-M** | `models/supertonic-3/LICENSE` ships with the weights. Every recipient of this repo gets a copy of that license, notices are preserved, and the OpenRAIL-M use restrictions (Attachment A) apply to the weights and to anything derived from them, including `voices/voice.style.json`. No model file was modified. |
| SpeechBrain ECAPA-TDNN checkpoint | https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb | files as downloaded | **Apache-2.0** (HF card tag `license:apache-2.0`) | Trained on VoxCeleb, a research dataset - recheck its terms before redistributing the checkpoint further. |

## Python packages
| Package | Version | License |
| --- | --- | --- |
| supertonic | 1.3.1 | **MIT** (Supertone Inc., repo `supertone-oss-archive/supertonic-py`; the repo is archived, no upstream fixes) |
| onnxruntime-gpu | 1.32.0 | MIT |
| nvidia-cublas | 13.11.0.59 | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) |
| nvidia-cuda-nvrtc | 13.5.79 | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) |
| nvidia-cuda-runtime | 13.5.76 | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) |
| nvidia-cudnn-cu13 | 9.29.0.40 | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) |
| nvidia-cufft | 12.5.0.65 | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) |
| nvidia-curand | 10.4.5.76 | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) |
| nvidia-nvjitlink | 13.5.79 | NVIDIA proprietary (`LicenseRef-NVIDIA-Proprietary`) |
| numpy | 2.5.5 | BSD-3-Clause |
| soundfile | 0.14.0 | BSD-3-Clause |
| huggingface-hub | 2.8.0 | Apache-2.0 |
| PyYAML | 6.0.5 | MIT |
| torch | 2.16.0+cpu | BSD-3-Clause |
| torchaudio | 2.11.1+cpu | BSD-3-Clause |
| speechbrain | 1.1.2 | Apache-2.0 |
| librosa | 1.0.1 | ISC |
| onnx | 1.24.0 | Apache-2.0 |
| onnx2torch | 1.5.15 | Apache-2.0 |
| onnxslim | 0.1.101 | MIT (upstream `inisis/OnnxSlim`; the wheel metadata carries no license field) |
| Python | 3.12.8 | PSF |

## Community code vendored in `vendor/voice-builder/`
| Component | Source | License | Files copied |
| --- | --- | --- | --- |
| Supertonic 3 Voice Builder | https://github.com/lahuman/supertonic3-voice-builder | **MIT** (Copyright (c) 2026 Supertonic 3 Voice Builder contributors) | `core/` (12 modules), `configs/losses/` (6 yaml), `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md` |

The MIT notice must stay with any copy of that code, so the three license files are kept
next to it. Their NOTICE states the project is not affiliated with Supertone Inc. and that
it downloads but does not redistribute the model. Their own compliance record states no
third-party source code was copied into that repository as of v0.1.0, so this vendored copy
contains only their code.

## Community code vendored in `vendor/supertonic-embed/`
| Component | Source | License | Files copied |
| --- | --- | --- | --- |
| SupertonicTTS Voice Style Extractor | https://github.com/kdrkdrkdr/supertonic.embed | **MIT** (Copyright (c) 2026 Gyeongmin Kim) | `src/` (9 modules), `requirements.txt`, `README.md`, `LICENSE` |

The MIT notice stays next to the code. `src/text_tokenizer.py` is derived from the
SupertonicTTS release (Supertone Inc., MIT). The extractor downloads `microsoft/wavlm-large`
(WavLM-Large, Microsoft) into `.hf_cache/` at runtime - the weights are not shipped here.
Local edits: repo-relative paths in `src/config.yaml`, a `timbre.max_steps` cap in
`src/invert_ttl.py`, and `converged` in the report.

## Deliberately not used
| Component | Reason |
| --- | --- |
| `Fawzan09/voice-builder-for-supertonic-3` | No license file at the researched revision - code, notebooks and media were not copied. |
| `Saganaki22/supertonic_embeddings_trainer` | MIT but contains Supertonic 2 paths/assets; out of scope for a Supertonic 3 project. |
| Supertonic 2 model | No Romanian diacritics in its unicode indexer; Supertonic 3 is used instead. |
| Official Voice Builder | Paid service; not needed here. |

## Voice recordings
`voices/F1.wav`, `voices/F2.wav`, `voices/M1.wav` and `voices/M2.wav` are recordings of real people, included so
the project works out of the box. **No license is granted for a speaker's voice, likeness or
identity.** Use them only with the speaker's permission. A derived style JSON is a model
derivative and stays under OpenRAIL-M.

## Use restrictions that apply to outputs
OpenRAIL-M restricts harmful use and impersonation without consent, and makes the user
responsible for generated audio. Clone only voices you own or have explicit permission to
use, and keep generated audio labelled as synthetic where it matters.
