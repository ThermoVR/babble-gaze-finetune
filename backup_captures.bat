@echo off
REM Archive Baballonia calibration captures BEFORE the next calibration overwrites them.
REM Run this right after every calibration session (train.bat also runs it).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0backup_captures.ps1"
if "%~1"=="" pause
