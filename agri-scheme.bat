@echo off
title Agri Scheme Chatbot - Parallel Launcher
cd /d "%~dp0"

:: Auto-detect your Python virtual environment (project root or parent folders)
set "VENV_ACTIVATE="
if exist "%~dp0venv\Scripts\activate.bat" set "VENV_ACTIVATE=%~dp0venv\Scripts\activate.bat"
if not defined VENV_ACTIVATE if exist "%~dp0..\venv\Scripts\activate.bat" set "VENV_ACTIVATE=%~dp0..\venv\Scripts\activate.bat"
if not defined VENV_ACTIVATE if exist "%~dp0..\..\venv\Scripts\activate.bat" set "VENV_ACTIVATE=%~dp0..\..\venv\Scripts\activate.bat"

if not defined VENV_ACTIVATE (
    echo [ERROR] Could not find venv\Scripts\activate.bat.
    echo Set VENV_ACTIVATE manually inside run_parallel.bat and try again.
    pause
    exit /b 1
)

:: Activate venv once — both parallel windows inherit this environment
call "%VENV_ACTIVATE%"

echo Starting FastAPI Backend and Streamlit Frontend in parallel...

:: Start Backend (port 8000) in parallel
start "Agri Chatbot - Backend (8000)" /D "%~dp0" cmd /c "python backend\api.py || pause"

:: Start Frontend (port 8501) in parallel
start "Agri Chatbot - Frontend (8501)" /D "%~dp0" cmd /c "streamlit run frontend\app.py || pause"

echo Both processes launched in parallel.
timeout /t 2 /nobreak >nul