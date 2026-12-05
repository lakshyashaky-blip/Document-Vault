@echo off
cd /d "%~dp0backend"
call venv\Scripts\activate
echo Open http://localhost:5000 in your browser. Keep this window open.
python app.py
pause
