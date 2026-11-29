@echo off
rem Double-click launcher for the portable FRLBM / CTPro package.
setlocal
set "ROOT=%~dp0"
if not exist "%ROOT%run_workbench.cmd" (
  echo [ERROR] run_workbench.cmd not found in %ROOT%
  pause
  exit /b 1
)
call "%ROOT%run_workbench.cmd" %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" pause
exit /b %CODE%
