@echo off
setlocal
cd /d "%~dp0"
py -3 -c "import sys, tkinter; sys.exit(sys.version_info < (3,10))" >nul 2>&1
if not errorlevel 1 goto usepy
python -c "import sys, tkinter; sys.exit(sys.version_info < (3,10))" >nul 2>&1
if not errorlevel 1 goto usepython
echo AutoRig needs Python 3.10 or newer with Tcl/Tk installed.
echo Download Python from https://www.python.org/downloads/windows/ and enable the Python launcher.
pause
exit /b 1
:usepy
py -3 autorig.py --gui %*
goto done
:usepython
python autorig.py --gui %*
:done
if errorlevel 1 pause
