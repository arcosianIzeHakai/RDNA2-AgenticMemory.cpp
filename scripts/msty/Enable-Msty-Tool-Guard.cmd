@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Enable-Msty-Tool-Guard.ps1"
if errorlevel 1 pause
