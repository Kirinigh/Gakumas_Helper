@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
".\python\python.exe" -B -X utf8 ".\tools\idol_road\manage.py" %*
if errorlevel 1 pause
endlocal
