@echo off
REM Back up current captures, then fine-tune on everything in archive\ and install the result.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run setup.bat first. & pause & exit /b 1 )
call "%~dp0backup_captures.bat" nopause
.venv\Scripts\python train_gaze.py %*
pause
