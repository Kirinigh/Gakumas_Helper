@echo off
setlocal
set "PYTHONUTF8=1"
if exist "%~dp0tools\idol_road\manage.py" (
  set "ROOT=%~dp0"
) else (
  set "ROOT=%~dp0..\..\"
)
pushd "%ROOT%" || exit /b 1
set "PYTHON=.\python\python.exe"
if not exist "%PYTHON%" set "PYTHON=.\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Missing project Python. Use the project interpreter to run tools\idol_road\manage.py.
  popd
  exit /b 1
)
"%PYTHON%" -B -X utf8 ".\tools\idol_road\manage.py" %*
set "STATUS=%ERRORLEVEL%"
popd
exit /b %STATUS%
