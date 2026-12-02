@echo off
rem Launch the FRReact Workbench GUI with the project-local runtime.
setlocal
set "ROOT=%~dp0"
set "PYTHON_EXE="
if exist "%ROOT%runtime\python.exe" set "PYTHON_EXE=%ROOT%runtime\python.exe"
if not defined PYTHON_EXE if exist "%ROOT%.venv\Scripts\python.exe" set "PYTHON_EXE=%ROOT%.venv\Scripts\python.exe"
if not defined PYTHON_EXE (
  echo [ERROR] No portable runtime found.
  echo Expected: runtime\python.exe or .venv\Scripts\python.exe
  exit /b 1
)
pushd "%ROOT%"
rem Workstation policy: CUDA/OpenGL GPU work must prefer the discrete RTX 4070 Ti.
rem The Python selector verifies this name and refuses to silently use another GPU.
if not defined FRREACT_GPU_PREFERRED_NAME set "FRREACT_GPU_PREFERRED_NAME=%FRLBM_GPU_PREFERRED_NAME%"
if not defined FRREACT_GPU_PREFERRED_NAME set "FRREACT_GPU_PREFERRED_NAME=%CTPRO_GPU_PREFERRED_NAME%"
if not defined FRREACT_GPU_PREFERRED_NAME set "FRREACT_GPU_PREFERRED_NAME=NVIDIA GeForce RTX 4070 Ti"
"%PYTHON_EXE%" -m frreact_workbench %*
set "EXITCODE=%ERRORLEVEL%"
popd
exit /b %EXITCODE%
