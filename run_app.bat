@echo off
rem Starts the web app: builds the frontend if needed, starts the backend from the project's .venv,
rem then opens the browser. Double-click this file, or run it from a terminal.
rem Close the window (or press Ctrl+C) to stop.
rem   set NO_BROWSER=1   before running it: do not open the browser.
rem   set REBUILD=1      before running it: build the frontend again (after a git pull that changed app\frontend).

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The project's Python environment .venv is missing. See "Setup" in README.md.
    pause
    exit /b 1
)

rem ---- 1. The frontend: app\frontend\dist is not in git, so it is built here the first time ----
if "%REBUILD%"=="1" goto build_frontend
if exist "app\frontend\dist\index.html" goto start_backend

:build_frontend
where npm >nul 2>nul
if errorlevel 1 (
    echo The frontend is not built yet and Node.js is not installed.
    echo Install Node.js 20.19 or newer from https://nodejs.org and run this file again.
    pause
    exit /b 1
)
echo Building the frontend into app\frontend\dist ...
pushd "app\frontend"
if not exist "node_modules" call npm install --no-audit --no-fund
if errorlevel 1 goto build_failed
call npm run build
if errorlevel 1 goto build_failed
popd

:start_backend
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
exit /b 0

:build_failed
popd
echo.
echo The frontend build failed. Read the messages above; "npm install" needs the internet the first time.
pause
exit /b 1
