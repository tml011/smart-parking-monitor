@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 goto :try_python
py -3 -c "import sys" >nul 2>nul
if errorlevel 1 goto :try_python
set "PY_CMD=py -3"
goto :run

:try_python
where python >nul 2>nul
if errorlevel 1 goto :no_python
python -c "import sys" >nul 2>nul
if errorlevel 1 goto :no_python
set "PY_CMD=python"

:run
%PY_CMD% "%~dp0start.py" %*
if errorlevel 1 pause
exit /b 0

:no_python
echo.
echo Python 3.10 or newer was not found.
echo Install it from https://www.python.org/downloads/
echo During installation enable "Add python.exe to PATH".
echo.
start "" "https://www.python.org/downloads/"
pause
exit /b 1
