@echo off
setlocal
cd /d "%~dp0"
if not exist "scripts\activate_xpu_env.cmd" cd /d ".."
call scripts\activate_xpu_env.cmd runtime
set "PYTHONDONTWRITEBYTECODE=1"
if defined KREA2_PYTHON (
    "%KREA2_PYTHON%" -u scripts\krea2_session.py %*
) else (
    python -u scripts\krea2_session.py %*
)
if errorlevel 1 exit /b 1
