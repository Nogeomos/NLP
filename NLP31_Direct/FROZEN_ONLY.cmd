@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0START.cmd" --frozen
exit /b %ERRORLEVEL%
