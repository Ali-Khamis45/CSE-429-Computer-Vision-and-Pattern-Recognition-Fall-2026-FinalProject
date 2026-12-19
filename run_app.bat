@echo off
rem Starts the web app: the backend from the project's .venv, then the browser.
rem Double-click this file, or run it from a terminal. Close the window (or press Ctrl+C) to stop.
rem To start without opening the browser:  set NO_BROWSER=1  before running it.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The project's Python environment .venv is missing. See "Setup" in README.md.
    pause
    exit /b 1
)

echo Starting the backend on http://localhost:8000 ...
echo Loading the models takes about 20 seconds. The browser opens when the server is ready.

rem In the background: ask the server every second if it is ready (at most 3 minutes), then open the browser.
if not "%NO_BROWSER%"=="1" (
    start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 180; $i++) { try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health | Out-Null; Start-Process 'http://localhost:8000'; break } catch { Start-Sleep -Seconds 1 } }"
)

".venv\Scripts\python.exe" -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000

echo.
echo The server has stopped.
pause
