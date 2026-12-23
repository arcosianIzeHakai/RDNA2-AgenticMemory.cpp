@echo off
setlocal
set "helper=%~dp0scripts\msty\Setup-Msty.ps1"
if not exist "%helper%" set "helper=%~dp0..\..\scripts\msty\Setup-Msty.ps1"
if not exist "%helper%" (
  echo Extract the complete RDNA2 package before running Msty setup.
  pause
  exit /b 1
)
powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%helper%" %*
if errorlevel 1 pause
endlocal
