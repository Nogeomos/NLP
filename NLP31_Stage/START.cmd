@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "ROOT="
for %%D in ("%CD%" "%CD%\.." "%CD%\..\.." "%CD%\..\..\..") do if not defined ROOT if exist "%%~fD\data\processed\pilot_test.jsonl" set "ROOT=%%~fD"
if not defined ROOT (
    echo Put the extracted NLP31_Stage folder inside your original NLP project next to data and outputs.
    echo Do not run from the zip viewer.
    pause
    exit /b 2
)
set "PYEXE=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=%ROOT%\venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
if defined NLP31_PYTHON set "PYEXE=%NLP31_PYTHON%"
echo Project: "%ROOT%"
echo Python: "%PYEXE%"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
"%PYEXE%" -u "%~dp0run.py" --root "%ROOT%" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo FAILED or paused. See the last message and README.txt.
pause
exit /b %RESULT%
