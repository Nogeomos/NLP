@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "ROOT="
for %%D in ("%CD%" "%CD%\.." "%CD%\..\.." "%CD%\..\..\..") do if not defined ROOT if exist "%%~fD\data\processed\pilot_test.jsonl" set "ROOT=%%~fD"
if not defined ROOT (
    echo Extract NLP31_Direct into your existing NLP project next to data and outputs.
    echo Do not run the file from the ZIP viewer.
    pause
    exit /b 2
)
set "PYEXE=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=%ROOT%\venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
if defined NLP31_PYTHON set "PYEXE=%NLP31_PYTHON%"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
echo Group 31 - Direct prediction - offline
echo Project: "%ROOT%"
echo Python: "%PYEXE%"
"%PYEXE%" -B -u "%~dp0run.py" --root "%ROOT%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Paused or failed. Keep work and see README.txt.
pause
exit /b %RC%
