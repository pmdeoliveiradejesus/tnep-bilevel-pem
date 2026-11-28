@echo off
REM Double-click to run the sensitivity analysis of the PEM paper (Garver and RTS-24).
REM The run can be resumed: if it is interrupted, double-click again and it continues where it stopped.
cd /d "%~dp0"
title PEM sensitivity analysis
REM Prevents the computer from sleeping while running (on AC power)
powercfg /change standby-timeout-ac 0 >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1
REM If Python comes from Anaconda and is not in the PATH, activate the base environment
where python >nul 2>&1
if errorlevel 1 (
  if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
  if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" call "%USERPROFILE%\miniconda3\Scripts\activate.bat"
)
python run_all.py --sensitivity %*
echo.
echo Done. The log is in ..\results\sens\run.log
pause
