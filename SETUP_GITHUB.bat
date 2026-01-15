@echo off
echo ========================================================
echo   Auto-Git Deployment (Repair & Push)
echo ========================================================
echo.

echo 1. Initializing Git Repository...
if exist ".git" (
    echo    Repo already exists, re-initializing safe...
) else (
    git init
)

echo.
echo 2. Adding all files...
git add .

echo.
echo 3. Committing files...
git commit -m "Final Release - Perfect Version"

echo.
echo 4. Configuring Remote (https://github.com/edamchaaben/Modular-RAG)...
git branch -M main
:: Remove origin if it exists to avoid errors
git remote remove origin 2>nul
git remote add origin https://github.com/edamchaaben/Modular-RAG.git

echo.
echo 5. PUSHING TO GITHUB...
echo    -------------------------------------------------------
echo    PLEASE LOOK FOR A POP-UP WINDOW TO SIGN IN TO GITHUB!
echo    -------------------------------------------------------
echo.
git push -u origin main --force

echo.
echo ========================================================
echo   DONE! Check your GitHub repository now.
echo ========================================================
pause
