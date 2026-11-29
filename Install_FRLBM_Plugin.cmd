@echo off
rem Install the FRLBM Native Bridge user plugin into the local Dragonfly profile.
setlocal
set "ROOT=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%tools\install_frlbm_plugin.ps1"
set "CODE=%ERRORLEVEL%"
echo.
if not "%CODE%"=="0" (
  echo Plugin installation failed. See the message above.
) else (
  echo Close and restart Dragonfly, then open Utilities - FRLBM Native Bridge.
)
pause
exit /b %CODE%
