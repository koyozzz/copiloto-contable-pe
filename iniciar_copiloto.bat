@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000/"
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
pause
