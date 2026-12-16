@echo off
REM Double-click to run all the cases of the PEM paper (Garver and RTS-24).
REM The run can be resumed: if it is interrupted, double-click again and it continues where it stopped.
REM Add --sensitivity to run the sensitivity analysis instead (run_sensitivity.bat).
cd /d "%~dp0"
title PEM vs Monte Carlo runs
REM Prevents the computer from sleeping while running (on AC power)
powercfg /change standby-timeout-ac 0 >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1
REM Find a Python that can import pyomo (the Microsoft Store alias "python" is not a real Python)
set PYEXE=
for %%P in ("%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe" "%ProgramData%\miniconda3\python.exe" "%LOCALAPPDATA%\anaconda3\python.exe") do (
  if not defined PYEXE if exist %%P %%P -c "import pyomo" >nul 2>&1 && set PYEXE=%%P
)
if not defined PYEXE (
  py -3 -c "import pyomo" >nul 2>&1 && set PYEXE=py -3
)
if not defined PYEXE (
  python -c "import pyomo" >nul 2>&1 && set PYEXE=python
)
if not defined PYEXE (
  echo No Python with pyomo was found. Open the terminal where you usually run Python ^(e.g. Anaconda Prompt^),
  echo go to this folder and run:  python run_all.py ARGS
  pause
  exit /b 1
)
%PYEXE% run_all.py %*
echo.
echo Done. The log is in ..\results\main\run.log
pause
