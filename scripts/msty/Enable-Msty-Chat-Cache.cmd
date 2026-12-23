@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Enable-Msty-Chat-Cache.ps1"
if errorlevel 1 pause
