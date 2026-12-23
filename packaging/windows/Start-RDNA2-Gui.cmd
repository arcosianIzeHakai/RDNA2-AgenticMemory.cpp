@echo off
rem SPDX-License-Identifier: MIT
rem Double-click entry for the RDNA2 GUI launcher. The VBS shim starts the
rem WinForms window with no console flash; the direct PowerShell call is the
rem fallback when the shim is unavailable.
setlocal
cd /d "%~dp0"
if exist "%~dp0Start-RDNA2-Gui.vbs" (
  wscript.exe //nologo "%~dp0Start-RDNA2-Gui.vbs" %*
) else (
  powershell.exe -NoLogo -NoProfile -WindowStyle Hidden -STA -ExecutionPolicy Bypass -File "%~dp0RDNA2.Gui.ps1" %*
)
endlocal
