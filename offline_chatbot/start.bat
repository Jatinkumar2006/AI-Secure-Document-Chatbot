@echo off
cd /d "%~dp0"
title AI Document Chatbot - LAN Server
color 0A
echo.
echo  =====================================================
echo   AI Document Chatbot - LAN Server
echo  =====================================================
echo.
call conda activate torch_env
if %errorlevel% neq 0 (
    echo  [ERROR] Could not activate torch_env.
    pause
    exit /b 1
)

:: Auto-detect current IP - works on any network/hotspot
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /C:"IPv4 Address" ^| findstr /V "192.168.56"') do (
    set "RAW_IP=%%a"
)
for /f "tokens=* delims= " %%b in ("%RAW_IP%") do set "HOST_IP=%%b"

echo.
echo  =====================================================
echo   Share this URL on the SAME Wi-Fi / Hotspot:
echo.
echo     http://%HOST_IP%:8501
echo.
echo  =====================================================
echo.
echo  Starting chatbot... Press Ctrl+C to stop.
echo.
start /b cmd /c "timeout /t 4 >nul && start """" ""http://localhost:8501/?host=true"""
streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
pause
