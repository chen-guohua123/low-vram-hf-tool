@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY=C:\Users\33732\Anaconda3\envs\train_model_310\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" quick_gen.py %*
echo.
pause
