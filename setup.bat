@echo off
REM One-time setup: creates a Python environment with PyTorch in .venv
setlocal
cd /d "%~dp0"
set PY=
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY ( echo Python 3.10+ is required. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and run this again. & pause & exit /b 1 )
%PY% -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" || ( echo Python 3.10 or newer is required. & pause & exit /b 1 )
if not exist .venv ( %PY% -m venv .venv || ( echo Could not create the Python environment. & pause & exit /b 1 ) )
.venv\Scripts\python -m pip install --upgrade pip
nvidia-smi >nul 2>&1
if %errorlevel%==0 (
  echo NVIDIA GPU found - installing PyTorch with CUDA ^(about 3 GB^)...
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
) else (
  echo No NVIDIA GPU found - installing CPU PyTorch. Training will work but takes much longer.
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
)
if errorlevel 1 ( echo PyTorch install failed. & pause & exit /b 1 )
.venv\Scripts\python -m pip install -r requirements.txt || ( echo Install failed. & pause & exit /b 1 )
.venv\Scripts\python -c "import torch; print('PyTorch', torch.__version__, '- GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')"
echo.
echo Setup complete. Next: run train.bat
pause
