@echo off
rem ============================================================
rem  AI Article Summarizer - one-click launcher for Windows CMD
rem  Just double-click this file. It will:
rem    1) create .venv if missing (first run only)
rem    2) activate the virtual environment
rem    3) install missing dependencies (first run only)
rem    4) start the Streamlit app in your browser
rem ============================================================
setlocal
cd /d "%~dp0"

echo ============================================
echo   AI Article Summarizer - launcher
echo ============================================
echo.

rem --- 1) virtual environment ---------------------------------
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .venv ...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo      Trying default python launcher...
        py -m venv .venv
        if errorlevel 1 (
            echo      ERROR: could not create .venv. Is Python installed?
            echo      Download it from https://www.python.org/downloads/
            echo      and tick "Add Python to PATH".
            pause
            exit /b 1
        )
    )
) else (
    echo [1/3] Virtual environment found.
)

rem --- 2) activate --------------------------------------------
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo      ERROR: could not activate .venv
    pause
    exit /b 1
)

rem --- 3) dependencies ----------------------------------------
python -c "import streamlit, requests, bs4, transformers, torch, docx" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Installing dependencies - this can take several minutes...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
) else (
    echo [2/3] Dependencies already installed.
)

rem --- 4) run the app -----------------------------------------
echo [3/3] Starting the app...
echo       Browser URL: http://localhost:8501
echo       Press Ctrl+C in this window to stop.
echo.
python -m streamlit run app.py

echo.
echo The app stopped. Press any key to close this window.
pause >nul
