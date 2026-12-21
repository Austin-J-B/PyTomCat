@echo off
setlocal
set "CCC_ROOT=%~dp0..\.."
"%CCC_ROOT%\.venv\Scripts\python.exe" "%CCC_ROOT%\scripts\ccc_autocomplete_demo.py" %*
endlocal
