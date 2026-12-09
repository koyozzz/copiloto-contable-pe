@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] No se encontro el entorno virtual .venv\Scripts\activate.bat
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

echo Iniciando Copiloto Contable PE en http://127.0.0.1:8000/ ...
start "" "http://127.0.0.1:8000/"
python -m uvicorn src.api.main:app --reload
