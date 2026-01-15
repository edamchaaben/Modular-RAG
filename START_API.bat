@echo off
echo ================================================
echo   Starting RAG API with Anaconda Python
echo ================================================

cd /d "%~dp0"
C:\ProgramData\anaconda3.1\python.exe -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

pause
