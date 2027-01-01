import warnings
from importlib.metadata import PackageNotFoundError, version

warnings.filterwarnings("ignore", module="torchaudio")
warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    message="invalid escape sequence",
    module="pydub.utils",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="torch.distributed.algorithms.ddp_comm_hooks",
)

try:
    __version__ = version("decebal_tts")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "DecebalTTS",
    "DecebalConfig",
    "DecebalGenerationConfig",
    "VoiceClonePrompt",
]


def __getattr__(name):  # PEP 562 lazy export: importing `decebal_tts`
    # stays cheap (no torch) until a model symbol is actually used, so
    # `python speak.py --help` is instant.
    if name in __all__:
        from decebal_tts.models import decebal_tts as _model

        return getattr(_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
