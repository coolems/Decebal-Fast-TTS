@echo off
setlocal EnableExtensions

rem Decebal-Fast-TTS - cloning interpreter (.venv_trainer).
rem Recreates .venv_trainer from scratch with CUDA PyTorch and the
rem vendor/supertonic-embed requirements: core/clone_voice.py runs the
rem WavLM voice clone with this interpreter.

cd /d "%~dp0"

echo [1/4] Removing old .venv_trainer ...
if exist ".venv_trainer" rmdir /s /q ".venv_trainer"
if exist ".venv_trainer" (
    echo ERROR: could not remove .venv_trainer - close programs using it and try again.
    pause
    exit /b 1
)

echo [2/4] Creating .venv_trainer with Python 3.12 ...
py -3.12 -m venv .venv_trainer
if errorlevel 1 (
    echo ERROR: could not create .venv_trainer - Python 3.12 is required ^(py -3.12^).
    pause
    exit /b 1
)

set "PY=.venv_trainer\Scripts\python.exe"

echo [3/4] Upgrading pip and installing CUDA PyTorch ...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto :fail

echo [4/4] Installing vendor/supertonic-embed requirements ...
"%PY%" -m pip install -r vendor\supertonic-embed\requirements.txt
if errorlevel 1 goto :fail

"%PY%" -c "import torch; print('cuda:', torch.cuda.is_available()); raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo ERROR: CUDA is not available in .venv_trainer - the voice clone needs an NVIDIA GPU.
    pause
    exit /b 1
)

echo.
echo Done: .venv_trainer is ready. A new WAV in voices\ is cloned on its first request.
exit /b 0

:fail
echo ERROR: install failed.
pause
exit /b 1
