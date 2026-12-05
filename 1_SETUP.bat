@echo off
cd /d "%~dp0backend"
echo Creating virtual environment...
python -m venv venv
call venv\Scripts\activate
python -m pip install -r requirements.txt
echo.
echo SETUP DONE. Now open backend\.env, paste your key, then double-click 2_RUN.bat
pause
