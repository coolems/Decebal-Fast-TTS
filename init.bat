@echo off
setlocal EnableExtensions

rem Decebal-Fast-TTS environment bootstrap.
rem Recreates .venv from scratch and installs every requirement with the
rem CUDA build of ONNX Runtime, so --gpu works right after this script.

cd /d "%~dp0"

echo [1/5] Removing old .venv ...
if exist ".venv" rmdir /s /q ".venv"
if exist ".venv" (
    echo ERROR: could not remove .venv - close programs using it and try again.
    pause
    exit /b 1
)

echo [2/5] Creating .venv with Python 3.12 ...
py -3.12 -m venv .venv
if errorlevel 1 (
    echo ERROR: could not create .venv - Python 3.12 is required ^(py -3.12^).
    pause
    exit /b 1
)

set "PY=.venv\Scripts\python.exe"

echo [3/5] Upgrading pip ...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail

echo [4/5] Installing requirements.txt ...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo [5/5] Installing the GPU build of ONNX Runtime ...
rem supertonic depends on the CPU onnxruntime; both wheels install the same
rem onnxruntime\ module and the CPU files overwrite the GPU ones, which kills
rem CUDAExecutionProvider. Remove both and reinstall onnxruntime-gpu only.
"%PY%" -m pip uninstall -y onnxruntime onnxruntime-gpu
"%PY%" -m pip install "onnxruntime-gpu[cuda,cudnn]>=1.27"
if errorlevel 1 goto :fail

"%PY%" -c "import sys; from onnxruntime import get_available_providers as p; prov = p(); print('onnxruntime providers:', prov); sys.exit(0 if 'CUDAExecutionProvider' in prov else 1)"
if errorlevel 1 (
    echo ERROR: CUDAExecutionProvider is missing - the GPU build of onnxruntime is not active.
    pause
    exit /b 1
)

echo.
echo Done: .venv is ready. Run: .venv\Scripts\python speak.py --adapt --gpu
exit /b 0

:fail
echo ERROR: install failed.
pause
exit /b 1
