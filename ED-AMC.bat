@echo off
rem Starts ED-AMC, the Elite Dangerous Advanced Mining Computer. The first start creates its own Python environment in .venv (needs Python 3.12 from python.org).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo First start: setting up. This downloads a few hundred MB of packages and is only done once.
    py -3.12 -m venv .venv || (echo Python 3.12 was not found. Install it from python.org and try again. & pause & exit /b 1)
    .venv\Scripts\python -m pip install -r requirements.txt || (rmdir /s /q .venv & echo Setup failed, see above. & pause & exit /b 1)
)
start "" .venv\Scripts\pythonw.exe -m app %*
