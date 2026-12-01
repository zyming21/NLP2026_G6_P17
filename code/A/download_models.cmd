@echo off
title GSM8K model downloads
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0download_models.ps1" %*
set "download_exit=%ERRORLEVEL%"
echo.
if not "%download_exit%"=="0" echo Download stopped. Run this file again to resume.
pause
exit /b %download_exit%
