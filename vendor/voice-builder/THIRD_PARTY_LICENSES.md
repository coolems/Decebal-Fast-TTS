# Third-party licenses

This inventory is maintained alongside `pyproject.toml`. It records direct dependencies and external model assets used by the project; Python package versions must be finalized in the lockfile before a release.

| Component | Repository / package | Version / revision | License | Usage | Distribution requirements |
| --- | --- | --- | --- | --- | --- |
| Supertonic 3 model | https://huggingface.co/Supertone/supertonic-3 | `3cadd1ee6394adea1bd021217a0e650ede09a323` | BigScience Open RAIL-M | user-downloaded ONNX weights and presets | preserve license/notices; downstream model access/distribution must impose use restrictions |
| Supertonic source | https://github.com/supertone-inc/supertonic | `7e2804f96016a7028cb1ed627353c61c1e9dd281` | MIT | research/reference only | retain notice if copied later |
| ONNX Runtime | `onnxruntime` | lockfile-controlled | MIT | baseline ONNX inference | retain applicable package notices when redistributing |
| Hugging Face Hub | `huggingface-hub` | lockfile-controlled | Apache-2.0 | explicit model download | retain applicable package notices when redistributing |
| NumPy | `numpy` | lockfile-controlled | BSD-3-Clause | tensor/audio arrays | retain applicable package notices when redistributing |
| librosa | `librosa` | lockfile-controlled | ISC | local audio features | retain applicable package notices when redistributing |
| SoundFile | `soundfile` | lockfile-controlled | BSD-3-Clause | local audio I/O | retain applicable package notices when redistributing |
| PyTorch (optional) | `torch` / `torchaudio` | lockfile-controlled | BSD-3-Clause | differentiable optimization | retain applicable package notices when redistributing |
| SpeechBrain + ECAPA model (optional) | `speechbrain`, `speechbrain/spkrec-ecapa-voxceleb` | lockfile/model revision controlled | Apache-2.0 | local speaker embedding | recheck model card before redistributing checkpoint |
| OpenAI Whisper (optional) | `openai-whisper`, official multilingual model checkpoint | `20250625` / locally downloaded named model | MIT | local transcript verification and CER gates | do not commit weights; retain notices if redistributing package or checkpoint |
| ONNX / onnx2torch / OnnxSlim (optional) | package dependencies | lockfile-controlled | Apache-2.0 / Apache-2.0 / MIT | ONNX-to-PyTorch conversion | retain applicable package notices when redistributing |

The model's original Open RAIL-M license text must accompany any release that distributes the model or a derivative. This repository deliberately does not include model weights.
