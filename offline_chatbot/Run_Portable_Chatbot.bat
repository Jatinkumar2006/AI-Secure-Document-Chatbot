@echo off
setlocal enabledelayedexpansion
title AI Document Chatbot - Standalone Portable Edition
color 0B

echo =======================================================
echo    AI Document Chatbot - Standalone Portable Edition
echo =======================================================
echo.

cd /d "%~dp0"

:: 1. Start Local Ollama Server from the current folder
echo [1/2] Waking up the AI Brain (Llama 3.2)...
set OLLAMA_MODELS=%~dp0ollama_models
start /b cmd /c "ollama.exe serve >nul 2>nul"
timeout /t 3 >nul
start /b cmd /c "ollama.exe run llama3.2:3b >nul 2>nul"
timeout /t 3 >nul
echo      AI Brain is active!
echo.

:: 2. Launch Chatbot using Bundled Python
echo [2/2] Launching Chatbot...
echo.
echo =======================================================
echo    OPENING CHATBOT IN YOUR BROWSER...
echo =======================================================
echo.
echo Please leave this black window open while chatting!
echo Press Ctrl+C in this window to close everything.
echo.

:: Start Streamlit using the completely isolated Python environment in the folder
start /b cmd /c "timeout /t 4 >nul && start """" ""http://localhost:8501/?host=true"""
.\python_portable\python.exe -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true

:: Kill Ollama on exit
taskkill /F /IM ollama.exe >nul 2>nul
pause
