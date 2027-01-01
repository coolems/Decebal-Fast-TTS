@echo off
setlocal EnableExtensions
rem Decebal-Fast-TTS environment bootstrap.
rem Recreates .venv from scratch and installs the CUDA build of
rem torch/torchaudio (cu128) so --gpu works right after this script.
cd /d "%~dp0"
echo [1/4] Removing old .venv ...
if exist ".venv" rmdir /s /q ".venv"
if exist ".venv" (
    echo ERROR: could not remove .venv - close programs using it and try again.
    pause
    exit /b 1
)
echo [2/4] Creating .venv with Python 3.12 ...
py -3.12 -m venv .venv
if errorlevel 1 (
    echo ERROR: could not create .venv - Python 3.12 is required ^(py -3.12^).
    pause
    exit /b 1
)
set "PY=.venv\Scripts\python.exe"
echo [3/4] Upgrading pip ...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail
echo [4/4] Installing requirements.txt (CUDA torch from the cu128 index) ...
"%PY%" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
if errorlevel 1 goto :fail
"%PY%" -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"
echo.
echo Done: .venv is ready. Run: .venv\Scripts\python speak.py --help
exit /b 0
:fail
echo ERROR: install failed.
pause
exit /b 1
