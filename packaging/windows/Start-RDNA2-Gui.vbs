' SPDX-License-Identifier: MIT
' Starts the RDNA2 GUI launcher without a console window. Shortcut targets
' point at wscript.exe so double-clicking never flashes a console.
Option Explicit
Dim shell, fso, here, command, index, argument
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
here = fso.GetParentFolderName(WScript.ScriptFullName)
command = "powershell.exe -NoLogo -NoProfile -WindowStyle Hidden -STA -ExecutionPolicy Bypass -File """ & here & "\RDNA2.Gui.ps1"""
For index = 0 To WScript.Arguments.Count - 1
  argument = WScript.Arguments(index)
  If InStr(argument, " ") > 0 Then
    command = command & " """ & argument & """"
  Else
    command = command & " " & argument
  End If
Next
shell.Run command, 0, False
