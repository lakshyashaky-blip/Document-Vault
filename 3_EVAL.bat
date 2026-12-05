@echo off
cd /d "%~dp0"
call backend\venv\Scripts\activate
python eval\run_eval.py --quick
pause
