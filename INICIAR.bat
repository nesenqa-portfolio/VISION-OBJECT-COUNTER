@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Crea primero el entorno e instala los requisitos siguiendo README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" app.py
pause
