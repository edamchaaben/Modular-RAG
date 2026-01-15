@echo off
cls
echo ================================================
echo   RAG SYSTEM - COMPLETE STARTUP
echo ================================================
echo.
echo Starting both API and Frontend...
echo.
echo IMPORTANT: Keep both windows open!
echo Close them to stop the system.
echo ================================================
echo.

REM Start API
echo [1/2] Starting API (port 8000)...
start "RAG API" cmd /k "cd /d "%~dp0" && C:\ProgramData\anaconda3.1\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000"

REM Wait for API to initialize
echo Waiting 10 seconds for API to start...
timeout /t 10 /nobreak >nul

REM Start Frontend
echo [2/2] Starting Frontend (port 8502)...
start "RAG Frontend" cmd /k "cd /d "%~dp0" && C:\ProgramData\anaconda3.1\python.exe -m streamlit run src/frontend/app.py --server.port 8502"

echo.
echo ================================================
echo SYSTEM STARTING...
echo.
echo Wait 15-20 seconds then open:
echo   http://localhost:8502
echo.
echo API will be at: http://localhost:8000/docs
echo ================================================

pause
