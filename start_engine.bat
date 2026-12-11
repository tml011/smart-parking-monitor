@echo off
setlocal
cd /d "%~dp0"
call start.bat --mode engine %*
set "CODE=%ERRORLEVEL%"
exit /b %CODE%
