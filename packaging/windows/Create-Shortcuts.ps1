# SPDX-License-Identifier: MIT
# Creates the desktop shortcuts for the RDNA2 GUI launcher and the optional
# Msty setup. -Desktop and -IconPath make it testable without touching the
# real desktop; a simple multi-size .ico is generated when none exists.
param([string]$Desktop,[string]$IconPath)
Set-StrictMode -Version 2
$script:Rdna2ShortcutRoot=$PSScriptRoot

function New-Rdna2GuiIconBitmap([int]$Size) {
 Add-Type -AssemblyName System.Drawing
 $bitmap=New-Object Drawing.Bitmap($Size,$Size)
 $graphics=[Drawing.Graphics]::FromImage($bitmap)
 try{
  $graphics.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
  $graphics.TextRenderingHint=[Drawing.Text.TextRenderingHint]::AntiAlias
  $background=New-Object Drawing.SolidBrush([Drawing.Color]::FromArgb(255,16,24,32))
  try{$graphics.FillRectangle($background,0,0,$Size,$Size)}finally{$background.Dispose()}
  $accent=[Drawing.Color]::FromArgb(255,232,80,26)
  $pen=New-Object Drawing.Pen($accent,[float][math]::Max(1.0,$Size/32))
  try{$margin=[int]($Size/10);$graphics.DrawRectangle($pen,$margin,$margin,$Size-2*$margin,$Size-2*$margin)}finally{$pen.Dispose()}
  $font=New-Object Drawing.Font('Segoe UI',[float]($Size*0.46),[Drawing.FontStyle]::Bold,[Drawing.GraphicsUnit]::Pixel)
  try{
   $format=New-Object Drawing.StringFormat
   try{
    $format.Alignment=[Drawing.StringAlignment]::Center;$format.LineAlignment=[Drawing.StringAlignment]::Center
    $white=New-Object Drawing.SolidBrush([Drawing.Color]::White)
    try{$graphics.DrawString('R',$font,$white,(New-Object Drawing.RectangleF(0,0,$Size,$Size)),$format)}finally{$white.Dispose()}
   }finally{$format.Dispose()}
  }finally{$font.Dispose()}
  $bar=New-Object Drawing.SolidBrush($accent)
  try{$graphics.FillRectangle($bar,[int]($Size*0.3),[int]($Size*0.74),[int]($Size*0.4),[int][math]::Max(2,$Size/16))}finally{$bar.Dispose()}
 }finally{$graphics.Dispose()}
 return $bitmap
}
function New-Rdna2GuiIconFile([string]$Path) {
 # PNG-compressed entries (Vista+) at the four sizes Explorer asks for.
 Add-Type -AssemblyName System.Drawing
 $sizes=@(16,32,48,256)
 $images=New-Object Collections.Generic.List[byte[]]
 foreach($size in $sizes){
  $bitmap=New-Rdna2GuiIconBitmap $size
  try{$stream=New-Object IO.MemoryStream;try{$bitmap.Save($stream,[Drawing.Imaging.ImageFormat]::Png);$images.Add($stream.ToArray())}finally{$stream.Dispose()}}finally{$bitmap.Dispose()}
 }
 $directory=Split-Path -Parent $Path
 if($directory){New-Item -ItemType Directory -Force -Path $directory|Out-Null}
 $stream=[IO.File]::Open($Path,[IO.FileMode]::Create,[IO.FileAccess]::Write,[IO.FileShare]::None)
 try{
  $writer=New-Object IO.BinaryWriter($stream)
  try{
   $writer.Write([uint16]0);$writer.Write([uint16]1);$writer.Write([uint16]$sizes.Count)
   $offset=6+16*$sizes.Count
   for($index=0;$index -lt $sizes.Count;$index++){
    $size=$sizes[$index];$bytes=$images[$index]
    $dimension=if($size -ge 256){[byte]0}else{[byte]$size}
    $writer.Write($dimension);$writer.Write($dimension)
    $writer.Write([byte]0);$writer.Write([byte]0)
    $writer.Write([uint16]1);$writer.Write([uint16]32)
    $writer.Write([uint32]$bytes.Length);$writer.Write([uint32]$offset)
    $offset+=$bytes.Length
   }
   foreach($bytes in $images){$writer.Write($bytes)}
  }finally{$writer.Dispose()}
 }finally{$stream.Dispose()}
 return $Path
}
function Get-Rdna2ShortcutDefinitions([string]$Root,[string]$Icon) {
 $definitions=New-Object Collections.Generic.List[object]
 $guiScript=Join-Path $Root 'RDNA2.Gui.ps1'
 $vbsShim=Join-Path $Root 'Start-RDNA2-Gui.vbs'
 $wscript=Join-Path $env:WINDIR 'System32\wscript.exe'
 if((Test-Path -LiteralPath $guiScript -PathType Leaf) -and (Test-Path -LiteralPath $vbsShim -PathType Leaf) -and (Test-Path -LiteralPath $wscript -PathType Leaf)){
  $definitions.Add(@{Name='RDNA2 Runtime';TargetPath=$wscript;Arguments=('//nologo "'+$vbsShim+'"');IconLocation=$Icon;WorkingDirectory=$Root;Description='RDNA2 16 GB runtime GUI launcher'})
 }elseif(Test-Path -LiteralPath $guiScript -PathType Leaf){
  $powershell=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
  $definitions.Add(@{Name='RDNA2 Runtime';TargetPath=$powershell;Arguments=('-NoLogo -NoProfile -WindowStyle Hidden -STA -ExecutionPolicy Bypass -File "'+$guiScript+'"');IconLocation=$Icon;WorkingDirectory=$Root;Description='RDNA2 16 GB runtime GUI launcher'})
 }
 $msty=Join-Path $Root 'Setup-Msty.cmd'
 if(Test-Path -LiteralPath $msty -PathType Leaf){
  $definitions.Add(@{Name='RDNA2 - Msty setup';TargetPath=$msty;Arguments='';IconLocation=$Icon;WorkingDirectory=$Root;Description='Optional Msty chat identity, tool guard and model auto-load setup'})
 }
 $hudScript=Join-Path $Root 'RDNA2.Hud.ps1'
 if(Test-Path -LiteralPath $hudScript -PathType Leaf){
  $powershell=Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
  $definitions.Add(@{Name='Argus HUD';TargetPath=$powershell;Arguments=('-NoLogo -NoProfile -WindowStyle Hidden -STA -ExecutionPolicy Bypass -File "'+$hudScript+'"');IconLocation=$Icon;WorkingDirectory=$Root;Description='Standalone Argus HUD floating overlay (for headless llama-server runs)'})
 }
 return $definitions.ToArray()
}
function New-Rdna2Shortcut([string]$Path,[string]$TargetPath,[string]$Arguments,[string]$IconLocation,[string]$WorkingDirectory,[string]$Description) {
 $shell=New-Object -ComObject WScript.Shell
 try{
  $shortcut=$shell.CreateShortcut($Path)
  $shortcut.TargetPath=$TargetPath
  if(![string]::IsNullOrWhiteSpace($Arguments)){$shortcut.Arguments=$Arguments}
  if(![string]::IsNullOrWhiteSpace($IconLocation)){$shortcut.IconLocation=$IconLocation+',0'}
  $shortcut.WorkingDirectory=$WorkingDirectory
  if(![string]::IsNullOrWhiteSpace($Description)){$shortcut.Description=$Description}
  $shortcut.WindowStyle=1
  $shortcut.Save()
 }finally{[void][Runtime.InteropServices.Marshal]::ReleaseComObject($shell)}
 return $Path
}
function New-Rdna2ShortcutSet([string]$Root,[string]$DesktopDirectory,[string]$Icon) {
 New-Item -ItemType Directory -Force -Path $DesktopDirectory|Out-Null
 if(!(Test-Path -LiteralPath $Icon -PathType Leaf)){New-Rdna2GuiIconFile $Icon|Out-Null}
 $created=New-Object Collections.Generic.List[string]
 foreach($definition in @(Get-Rdna2ShortcutDefinitions $Root $Icon)){
  $path=Join-Path $DesktopDirectory ($definition.Name+'.lnk')
  New-Rdna2Shortcut $path $definition.TargetPath $definition.Arguments $definition.IconLocation $definition.WorkingDirectory $definition.Description|Out-Null
  $created.Add($path)
 }
 return $created.ToArray()
}

if($MyInvocation.InvocationName -eq '.'){return}
$root=$script:Rdna2ShortcutRoot
$desktopDirectory=$Desktop
if([string]::IsNullOrWhiteSpace($desktopDirectory)){$desktopDirectory=[Environment]::GetFolderPath('Desktop')}
$iconLocation=$IconPath
if([string]::IsNullOrWhiteSpace($iconLocation)){$iconLocation=Join-Path $root 'RDNA2.ico'}
$shortcuts=@(New-Rdna2ShortcutSet $root ([IO.Path]::GetFullPath($desktopDirectory)) ([IO.Path]::GetFullPath($iconLocation)))
[pscustomobject]@{pass=$true;desktop=[IO.Path]::GetFullPath($desktopDirectory);icon=[IO.Path]::GetFullPath($iconLocation);shortcuts=$shortcuts}|ConvertTo-Json -Depth 4
