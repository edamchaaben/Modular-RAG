@echo off
echo ================================================
echo   Starting RAG Frontend with Anaconda Python
echo ================================================

cd /d "%~dp0"
C:\ProgramData\anaconda3.1\python.exe -m streamlit run src/frontend/app.py --server.port 8502

pause
