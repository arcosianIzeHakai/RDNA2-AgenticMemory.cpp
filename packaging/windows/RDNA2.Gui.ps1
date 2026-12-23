# SPDX-License-Identifier: MIT
# RDNA2 GUI launcher - a WinForms front end over RDNA2.Launcher.ps1.
# Every behavior lives in a function so the headless test can exercise it
# without showing a window; the form builder only wires controls to them.
# -SelfTest builds the form, asserts its controls, prints JSON and exits
# without ever showing the window.
param([switch]$SelfTest,[string]$ConfigFile,[string]$DataDirectory)
Set-StrictMode -Version 2
. (Join-Path $PSScriptRoot 'RDNA2.Launcher.ps1')

$script:Rdna2GuiUtf8 = [Text.UTF8Encoding]::new($false)
# Family badges: known families get a fixed color, anything else a stable one.
$script:Rdna2GuiFamilyColors = @{
 'Qwen'='#7C4DFF';'Qwythos'='#9C27B0';'DeepSeek'='#1565C0';'B1'='#00897B';'Mellum'='#EF6C00'
 'MiMo'='#D81B60';'Ornith'='#2E7D32';'Gliese'='#6D4C41';'Huihui'='#F9A825';'Moon'='#283593'
 'OpenSCAD'='#C62828';'OmniCoder'='#00695C';'Zoom'='#AD1457';'Llama'='#4527A0';'Empero'='#37474F'
 'Custom'='#546E7A'
}
$script:Rdna2GuiPalette = @('#1E88E5','#8E24AA','#43A047','#F4511E','#3949AB','#00897B','#C0CA33','#6D4C41','#D81B60','#546E7A')
$script:Rdna2GuiFamilyRules = @(
 @{Pattern='Qwythos';Family='Qwythos'},@{Pattern='DeepSeek';Family='DeepSeek'},@{Pattern='B1-';Family='B1'}
 @{Pattern='Mellum';Family='Mellum'},@{Pattern='MiMo';Family='MiMo'},@{Pattern='Ornith';Family='Ornith'}
 @{Pattern='Gliese';Family='Gliese'},@{Pattern='Moon-Beam';Family='Moon'},@{Pattern='OpenSCAD';Family='OpenSCAD'}
 @{Pattern='omnicoder';Family='OmniCoder'},@{Pattern='ZoomGain';Family='Zoom'},@{Pattern='llama';Family='Llama'}
 @{Pattern='Qwen';Family='Qwen'},@{Pattern='Huihui';Family='Huihui'},@{Pattern='empero';Family='Empero'}
)

# --- model rows and family badges -------------------------------------------

function Get-Rdna2GuiModelFamily($Preset) {
 if([bool](Get-Rdna2CacheValue $Preset 'custom' $false)){
  $architecture=[string](Get-Rdna2CacheValue $Preset 'gguf_architecture' '')
  if($architecture){return $architecture}
  return 'Custom'
 }
 $id=[string](Get-Rdna2CacheValue $Preset 'model_id' '')
 foreach($rule in $script:Rdna2GuiFamilyRules){if($id -match [regex]::Escape($rule.Pattern)){return [string]$rule.Family}}
 return 'Model'
}
function Get-Rdna2GuiFamilyColor([string]$Family) {
 if($script:Rdna2GuiFamilyColors.ContainsKey($Family)){return $script:Rdna2GuiFamilyColors[$Family]}
 $hash=0
 foreach($character in $Family.ToCharArray()){$hash=(($hash*31)+[int]$character) -band 0x7FFFFFFF}
 return $script:Rdna2GuiPalette[$hash % $script:Rdna2GuiPalette.Count]
}
function Get-Rdna2GuiModelRows($Presets) {
 $rows=New-Object Collections.Generic.List[object]
 $index=0
 foreach($preset in @($Presets)){
  if($null -eq $preset){continue}
  $family=Get-Rdna2GuiModelFamily $preset
  $rows.Add([pscustomobject]@{Index=$index;ModelId=[string](Get-Rdna2CacheValue $preset 'model_id' '');Label=(Get-Rdna2DisplayName $preset);Family=$family;Color=(Get-Rdna2GuiFamilyColor $family);Custom=[bool](Get-Rdna2CacheValue $preset 'custom' $false)})
  $index++
 }
 return $rows.ToArray()
}
function New-Rdna2GuiBadge([string]$Color,[string]$Family) {
 Add-Type -AssemblyName System.Drawing
 $bitmap=New-Object Drawing.Bitmap(16,16)
 $graphics=[Drawing.Graphics]::FromImage($bitmap)
 try{
  $graphics.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
  $brush=New-Object Drawing.SolidBrush([Drawing.ColorTranslator]::FromHtml($Color))
  try{$graphics.FillRectangle($brush,0,0,16,16)}finally{$brush.Dispose()}
  $letter=if([string]::IsNullOrEmpty($Family)){'?'}else{$Family.Substring(0,1).ToUpperInvariant()}
  $font=New-Object Drawing.Font('Segoe UI',8,[Drawing.FontStyle]::Bold,[Drawing.GraphicsUnit]::Pixel)
  try{
   $format=New-Object Drawing.StringFormat
   try{
    $format.Alignment=[Drawing.StringAlignment]::Center;$format.LineAlignment=[Drawing.StringAlignment]::Center
    $graphics.DrawString($letter,$font,[Drawing.Brushes]::White,(New-Object Drawing.RectangleF(0,0,16,16)),$format)
   }finally{$format.Dispose()}
  }finally{$font.Dispose()}
 }finally{$graphics.Dispose()}
 return $bitmap
}

# --- state ------------------------------------------------------------------

function New-Rdna2GuiState([string]$Root,[string]$ConfigFile,[string]$DataDirectory) {
 $state=@{Root=[IO.Path]::GetFullPath($Root);DataDirectory=$DataDirectory;ConfigFile='';Settings=$null;Presets=@();Rows=@();SelectedIndex=0;BindAddress='127.0.0.1';ApiKey='';NoKeyTrusted=$false;ToolsEnabled=$true;HudEnabled=$true;Process=$null;Running=$false;ReadyUri='';Status='Ready.';LogText='';LogOffset=[long]0;ErrorOffset=[long]0;LogFile='';ErrorLogFile='';RunnerPath='';LaunchConfigPath=''}
 if([string]::IsNullOrWhiteSpace($ConfigFile)){$ConfigFile=Join-Path (Get-Rdna2GuiDataDirectory $state) 'settings.json'}
 $state.ConfigFile=[IO.Path]::GetFullPath($ConfigFile)
 $state.Settings=Read-Rdna2Settings $state.ConfigFile
 $state.Presets=@(Get-Rdna2PresetList $state.Root $state.Settings)
 $state.Rows=@(Get-Rdna2GuiModelRows $state.Presets)
 if($state.Rows.Count -eq 0){$state.SelectedIndex=-1}
 return $state
}
function Get-Rdna2GuiDataDirectory($State) {
 if([string]::IsNullOrWhiteSpace([string]$State.DataDirectory)){$State.DataDirectory=Get-Rdna2DataDirectory $State.Root}
 return [string]$State.DataDirectory
}
function Set-Rdna2GuiSelection($State,[int]$Index) {
 if($Index -lt 0 -or $Index -ge $State.Rows.Count){throw "Model selection is out of range: $Index"}
 $State.SelectedIndex=$Index
 return $State.Rows[$Index]
}
function Get-Rdna2GuiSelectedPreset($State) {
 if($State.SelectedIndex -lt 0 -or $State.SelectedIndex -ge $State.Presets.Count){throw 'Select a model from the list first.'}
 return $State.Presets[$State.SelectedIndex]
}
function Set-Rdna2GuiStatus($State,[string]$Text) {$State.Status=[string]$Text;return $State.Status}
function Get-Rdna2GuiSavedPaths($State,$Preset) {
 $id=[string]$Preset.model_id
 if($State.Settings.models.ContainsKey($id)){return $State.Settings.models[$id]}
 return $null
}
function Resolve-Rdna2GuiModelPaths($State,$Preset,[switch]$Interactive) {
 $paths=Get-Rdna2GuiSavedPaths $State $Preset
 if($null -ne $paths){return $paths}
 if(!$Interactive){throw 'This preset has no saved model paths yet. Start it once interactively to choose its files.'}
 $paths=Set-Rdna2ModelPaths $Preset $State.Settings
 $State.Settings.lastPreset=[string]$Preset.model_id
 Write-Rdna2Settings $State.ConfigFile $State.Settings
 return $paths
}

# --- bind address / API key -------------------------------------------------

function New-Rdna2GuiApiKey() {
 # Eight characters in two groups, from an alphabet without look-alikes
 # (no 0/O, 1/I/L, U): easy to read and thumb-type on a phone.
 $alphabet='23456789ABCDEFGHJKLMNPQRSTVWXYZ'
 $pick={param($n) -join (1..$n | ForEach-Object { $alphabet[(Get-Random -Maximum $alphabet.Length)] })}
 return ((& $pick 4)+'-'+(& $pick 4))
}
function Set-Rdna2GuiPhoneMode($State,$Controls,[bool]$Enabled,[bool]$NoKey=$false) {
 # One switch for the only decision a user has to make: use it from another
 # device or not. The bind address and the key follow from it.
 if($Enabled){
  $Controls.BindAddressBox.Text='0.0.0.0'
  if($NoKey){$Controls.ApiKeyBox.Text=''}
  elseif([string]::IsNullOrWhiteSpace([string]$Controls.ApiKeyBox.Text)){$Controls.ApiKeyBox.Text=New-Rdna2GuiApiKey}
 }else{
  $Controls.BindAddressBox.Text='127.0.0.1'
  $Controls.ApiKeyBox.Text=''
  $NoKey=$false
 }
 if($Controls.ContainsKey('NoKeyCheckBox')){$Controls.NoKeyCheckBox.Visible=$Enabled;$Controls.NoKeyCheckBox.Checked=$NoKey}
 $Controls.BindAddressBox.Visible=$Enabled
 $Controls.ApiKeyBox.Visible=($Enabled -and -not $NoKey)
 foreach($name in 'BindAddressLabel','ApiKeyLabel'){if($Controls.ContainsKey($name)){$Controls[$name].Visible=($Enabled -and -not $NoKey)}}
 if($Controls.ContainsKey('HintLabel')){
  $Controls.HintLabel.Text=$(if(!$Enabled){'This PC only. Tick the box above to use it from your phone or another device.'}
   elseif($NoKey){'No key: any device on this network can use the runtime and read the archive. Only do this on a network you trust.'}
   else{'On your phone (same wifi): open the address below and type the key in Settings. Away from home: use a VPN first.'})
 }
}
function ConvertTo-Rdna2GuiBindAddress([string]$BindAddress) {
 if([string]::IsNullOrWhiteSpace($BindAddress)){return '127.0.0.1'}
 $value=$BindAddress.Trim()
 $candidate=$value
 if($value -match '^\[(.+)\]$'){$candidate=$Matches[1]}
 [Net.IPAddress]$address=$null
 if([Net.IPAddress]::TryParse($candidate,[ref]$address)){return $address.ToString()}
 if($value -match '^[0-9A-Za-z][0-9A-Za-z\.\-]*$'){return $value}
 throw "Invalid bind address: $BindAddress"
}
function Test-Rdna2GuiLoopback([string]$BindAddress) {
 $value=ConvertTo-Rdna2GuiBindAddress $BindAddress
 return ($value -in @('127.0.0.1','localhost','::1','[::1]'))
}
function Assert-Rdna2GuiBindInput([string]$BindAddress,[string]$ApiKey,[switch]$AllowNoKey) {
 $bind=ConvertTo-Rdna2GuiBindAddress $BindAddress
 if(!(Test-Rdna2GuiLoopback $bind) -and [string]::IsNullOrWhiteSpace($ApiKey) -and !$AllowNoKey){throw 'An API key is required when the server is reachable beyond localhost (or tick "No key - I trust this network").'}
 return $bind
}
function Get-Rdna2GuiServerUri([string]$BindAddress,[int]$Port) {
 if($Port -lt 1 -or $Port -gt 65535){throw 'Invalid port'}
 $bind=ConvertTo-Rdna2GuiBindAddress $BindAddress
 $hostName=$bind
 if($bind -in @('0.0.0.0','::','[::]')){$hostName='127.0.0.1'}elseif($bind -match ':'){$hostName='['+($bind -replace '[\[\]]','')+']'}
 return "http://${hostName}:$Port/"
}
function Test-Rdna2GuiServerReady([string]$Uri,[int]$TimeoutSec=1) {
 if([string]::IsNullOrWhiteSpace($Uri)){return $false}
 try{$response=Invoke-WebRequest -Uri ($Uri.TrimEnd('/')+'/health') -UseBasicParsing -TimeoutSec $TimeoutSec;return ([int]$response.StatusCode -eq 200)}catch{return $false}
}
function Find-Rdna2GuiReadyUrl([string]$Text) {
 if([string]::IsNullOrEmpty($Text)){return ''}
 $match=[regex]::Match($Text,'(?m)^\s*Ready:\s*(http://[^\s]+)\s*$')
 if(!$match.Success){return ''}
 return $match.Groups[1].Value
}

# --- launch configuration and child process ---------------------------------

function Get-Rdna2GuiHostPath {
 $process=[Diagnostics.Process]::GetCurrentProcess()
 try{return $process.MainModule.FileName}finally{$process.Dispose()}
}
function New-Rdna2GuiLaunchConfig($State,$Preset,$Paths) {
 if($null -eq $Preset){throw 'A model preset is required.'}
 if($null -eq $Paths){throw 'Saved model paths are required.'}
 $bind=Assert-Rdna2GuiBindInput ([string]$State.BindAddress) ([string]$State.ApiKey) -AllowNoKey:([bool]$State.NoKeyTrusted)
 return [pscustomobject]@{Root=[IO.Path]::GetFullPath([string]$State.Root);ConfigFile=[IO.Path]::GetFullPath([string]$State.ConfigFile);PresetId=[string]$Preset.model_id;BindAddress=$bind;ApiKey=[string]$State.ApiKey;ToolsEnabled=[bool]$State.ToolsEnabled;HudEnabled=[bool]$State.HudEnabled}
}
function New-Rdna2GuiRunnerText {
 # Runs in a separate hidden host: it re-reads settings, holds the package
 # mutex and blocks inside Start-Rdna2Runtime (the console loop owner).
 return @'
param([string]$ConfigFile)
$ErrorActionPreference = 'Stop'
$config = Get-Content -LiteralPath $ConfigFile -Raw | ConvertFrom-Json
Remove-Item -LiteralPath $ConfigFile -Force -ErrorAction SilentlyContinue
$root = [string]$config.Root
Write-Host ('RDNA2 GUI runtime: ' + $root)
. (Join-Path $root 'RDNA2.Launcher.ps1')
$settings = Read-Rdna2Settings ([string]$config.ConfigFile)
$preset = $null
foreach ($candidate in @(Get-Rdna2PresetList $root $settings)) { if ([string]$candidate.model_id -ceq [string]$config.PresetId) { $preset = $candidate; break } }
if ($null -eq $preset) { throw ('The selected preset is no longer configured: ' + [string]$config.PresetId) }
if (-not $settings.models.ContainsKey([string]$config.PresetId)) { throw 'The selected preset has no saved model paths.' }
$paths = $settings.models[[string]$config.PresetId]
$self = [Diagnostics.Process]::GetCurrentProcess()
try { $allowed = [long]$self.ProcessorAffinity.ToInt64(); $limited = $allowed -band 255; if ($limited -ne 0) { $self.ProcessorAffinity = [IntPtr]::new($limited) } } catch {}
try { $self.PriorityClass = 'BelowNormal' } catch {}
$self.Dispose()
$sha = [Security.Cryptography.SHA256]::Create()
try { $identity = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToLowerInvariant())))).Replace('-', '').Substring(0, 24) } finally { $sha.Dispose() }
$mutex = New-Object Threading.Mutex($false, ('Local\RDNA2Portable-' + $identity))
$held = $false
try {
 try { $held = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $held = $true }
 if (-not $held) { Write-Host 'This package is already running. Use its open launcher window to select or stop a model.'; exit 0 }
 $allowNoKey = [string]::IsNullOrWhiteSpace([string]$config.ApiKey)
 $toolsEnabled = if ($config.PSObject.Properties.Name -contains 'ToolsEnabled') { [bool]$config.ToolsEnabled } else { $true }
 $hudEnabled = if ($config.PSObject.Properties.Name -contains 'HudEnabled') { [bool]$config.HudEnabled } else { $true }
 Start-Rdna2Runtime $root $preset $paths $settings -NoBrowser -BindAddress ([string]$config.BindAddress) -ApiKey ([string]$config.ApiKey) -AllowNoKey:$allowNoKey -NoTools:(-not $toolsEnabled) -NoHud:(-not $hudEnabled)
} finally { if ($held) { $mutex.ReleaseMutex() }; $mutex.Dispose() }
'@
}
function New-Rdna2GuiLaunchSpec($State,$Config,[string]$HostPath) {
 if([string]::IsNullOrWhiteSpace($HostPath)){$HostPath=Get-Rdna2GuiHostPath}
 $dataDirectory=Get-Rdna2GuiDataDirectory $State
 $tmpDirectory=Join-Path $dataDirectory 'tmp';New-Item -ItemType Directory -Force -Path $tmpDirectory|Out-Null
 $logDirectory=Join-Path $dataDirectory 'logs';New-Item -ItemType Directory -Force -Path $logDirectory|Out-Null
 $identity=[Guid]::NewGuid().ToString('N')
 $runnerPath=Join-Path $tmpDirectory "gui-run-$identity.ps1"
 $configPath=Join-Path $tmpDirectory "gui-run-$identity.json"
 [IO.File]::WriteAllText($runnerPath,(New-Rdna2GuiRunnerText),$script:Rdna2GuiUtf8)
 [IO.File]::WriteAllText($configPath,($Config|ConvertTo-Json -Depth 6),$script:Rdna2GuiUtf8)
 $stamp=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')+'-'+$identity.Substring(0,6)
 $logFile=Join-Path $logDirectory "$stamp-gui-runtime.out.log"
 $errorLogFile=Join-Path $logDirectory "$stamp-gui-runtime.err.log"
 $arguments=@('-NoLogo','-NoProfile','-ExecutionPolicy','Bypass','-File',$runnerPath,'-ConfigFile',$configPath)
 return [pscustomobject]@{FilePath=$HostPath;Arguments=$arguments;WorkingDirectory=[string]$State.Root;LogFile=$logFile;ErrorLogFile=$errorLogFile;RunnerPath=$runnerPath;ConfigPath=$configPath;CommandLine=(($arguments|ForEach-Object{ConvertTo-Rdna2Argument ([string]$_)}) -join ' ')}
}
function Start-Rdna2GuiProcess($State,$Spec) {
 if(Test-Rdna2GuiProcessRunning $State){throw 'The runtime is already running.'}
 foreach($file in @([string]$Spec.LogFile,[string]$Spec.ErrorLogFile)){New-Item -ItemType Directory -Force -Path (Split-Path -Parent $file)|Out-Null}
 $arguments=$Spec.Arguments
 if($arguments -is [array]){$arguments=(($arguments|ForEach-Object{ConvertTo-Rdna2Argument ([string]$_)}) -join ' ')}else{$arguments=[string]$arguments}
 try{
  $process=Start-Process -FilePath ([string]$Spec.FilePath) -ArgumentList $arguments -WorkingDirectory ([string]$Spec.WorkingDirectory) -WindowStyle Hidden -PassThru -RedirectStandardOutput ([string]$Spec.LogFile) -RedirectStandardError ([string]$Spec.ErrorLogFile)
 }catch{
  # The transient launch config can carry an API key; never leave it behind.
  $configPath=[string](Get-Rdna2CacheValue $Spec 'ConfigPath' '')
  if($configPath -and (Test-Path -LiteralPath $configPath)){Remove-Item -LiteralPath $configPath -Force -ErrorAction SilentlyContinue}
  throw
 }
 $State.Process=$process;$State.Running=$true;$State.ReadyUri='';$State.LogText='';$State.LogOffset=[long]0;$State.ErrorOffset=[long]0
 $State.LogFile=[string]$Spec.LogFile;$State.ErrorLogFile=[string]$Spec.ErrorLogFile
 $State.RunnerPath=[string](Get-Rdna2CacheValue $Spec 'RunnerPath' '')
 $State.LaunchConfigPath=[string](Get-Rdna2CacheValue $Spec 'ConfigPath' '')
 return $process
}
function Test-Rdna2GuiProcessRunning($State) {
 $process=$State.Process
 if($null -eq $process){return $false}
 try{return !$process.HasExited}catch{return $false}
}
function Update-Rdna2GuiProcessState($State) {
 $process=$State.Process
 if($null -eq $process){$State.Running=$false;return $false}
 if($process.HasExited){$State.Process=$null;$State.Running=$false;return $false}
 $State.Running=$true
 return $true
}
function Stop-Rdna2GuiProcess($State,[int]$TimeoutMs=10000) {
 $process=$State.Process
 if($null -eq $process){$State.Running=$false;return $false}
 try{
  if(!$process.HasExited){
   & taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
   [void]$process.WaitForExit($TimeoutMs)
   if(!$process.HasExited){$process.Kill();[void]$process.WaitForExit(5000)}
  }
 }finally{
  try{$process.Dispose()}catch{}
  $State.Process=$null;$State.Running=$false;$State.ReadyUri=''
 }
 return $true
}

# --- log streaming ----------------------------------------------------------

function Get-Rdna2GuiFileDelta([string]$File,[ref]$Offset) {
 if([string]::IsNullOrWhiteSpace($File) -or !(Test-Path -LiteralPath $File -PathType Leaf)){return ''}
 $stream=[IO.File]::Open($File,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
 try{
  $position=[long]$Offset.Value
  if($position -gt $stream.Length){$position=0}
  $stream.Position=$position
  $length=[int]($stream.Length-$position)
  if($length -le 0){$Offset.Value=$position;return ''}
  $buffer=New-Object byte[] $length
  $read=$stream.Read($buffer,0,$length)
  $Offset.Value=$position+$read
  return [Text.Encoding]::UTF8.GetString($buffer,0,$read)
 }finally{$stream.Dispose()}
}
function Add-Rdna2GuiLogText($State,[string]$Text) {
 if([string]::IsNullOrEmpty($Text)){return ''}
 $State.LogText=[string]$State.LogText+$Text
 if($State.LogText.Length -gt 262144){$State.LogText=$State.LogText.Substring($State.LogText.Length-196608)}
 return $Text
}
function Read-Rdna2GuiLogDelta($State) {
 $offset=[long]$State.LogOffset
 $output=Get-Rdna2GuiFileDelta ([string]$State.LogFile) ([ref]$offset)
 $State.LogOffset=$offset
 $errorOffset=[long]$State.ErrorOffset
 $errors=Get-Rdna2GuiFileDelta ([string]$State.ErrorLogFile) ([ref]$errorOffset)
 $State.ErrorOffset=$errorOffset
 $text=$output
 if(![string]::IsNullOrEmpty($errors)){if(![string]::IsNullOrEmpty($text) -and !$text.EndsWith("`n")){$text+="`n"};$text+=$errors}
 Add-Rdna2GuiLogText $State $text | Out-Null
 return $text
}
function Append-Rdna2GuiLogBox($LogBox,[string]$Text) {
 if($null -eq $LogBox -or [string]::IsNullOrEmpty($Text)){return}
 $LogBox.AppendText($Text)
 if($LogBox.TextLength -gt 262144){$saved=$LogBox.TextLength;$LogBox.Text=$LogBox.Text.Substring($saved-196608)}
 $LogBox.SelectionStart=$LogBox.TextLength
 $LogBox.ScrollToCaret()
}

# --- UI state transitions ---------------------------------------------------

function Update-Rdna2GuiControls($State,$Controls) {
 if($null -eq $Controls){return}
 $Controls.StartButton.Enabled=(-not [bool]$State.Running)
 $Controls.StopButton.Enabled=[bool]$State.Running
 $Controls.OpenUiButton.Enabled=(-not [string]::IsNullOrWhiteSpace([string]$State.ReadyUri))
}
function Invoke-Rdna2GuiStart($State,$Controls) {
 try{
  if($null -ne $Controls){$State.BindAddress=$Controls.BindAddressBox.Text;$State.ApiKey=$Controls.ApiKeyBox.Text;$State.NoKeyTrusted=$(if($Controls.ContainsKey('NoKeyCheckBox')){[bool]$Controls.NoKeyCheckBox.Checked}else{$false});$State.ToolsEnabled=$(if($Controls.ContainsKey('ToolsCheckBox')){[bool]$Controls.ToolsCheckBox.Checked}else{$true});$State.HudEnabled=$(if($Controls.ContainsKey('HudCheckBox')){[bool]$Controls.HudCheckBox.Checked}else{$true})}
  $preset=Get-Rdna2GuiSelectedPreset $State
  $paths=Resolve-Rdna2GuiModelPaths $State $preset -Interactive
  $State.Settings.lastPreset=[string]$preset.model_id
  Write-Rdna2Settings $State.ConfigFile $State.Settings
  $config=New-Rdna2GuiLaunchConfig $State $preset $paths
  $spec=New-Rdna2GuiLaunchSpec $State $config
  Start-Rdna2GuiProcess $State $spec | Out-Null
  if($null -ne $Controls -and $null -ne $Controls.LogBox){$Controls.LogBox.Clear()}
  Set-Rdna2GuiStatus $State ('Running {0} ...' -f $preset.model_id) | Out-Null
 }catch{Set-Rdna2GuiStatus $State $_.Exception.Message | Out-Null}
 Update-Rdna2GuiControls $State $Controls
 if($null -ne $Controls){$Controls.StatusLabel.Text=[string]$State.Status}
 return $State.Status
}
function Invoke-Rdna2GuiStop($State,$Controls) {
 Stop-Rdna2GuiProcess $State | Out-Null
 Set-Rdna2GuiStatus $State 'Stopped.' | Out-Null
 Update-Rdna2GuiControls $State $Controls
 if($null -ne $Controls){$Controls.StatusLabel.Text=[string]$State.Status}
 return $State.Status
}
function Invoke-Rdna2GuiOpenUi($State) {
 if([string]::IsNullOrWhiteSpace([string]$State.ReadyUri)){throw 'The server is not ready yet.'}
 Start-Process ([string]$State.ReadyUri)
 return [string]$State.ReadyUri
}
function Invoke-Rdna2GuiTick($State,$Controls) {
 $wasRunning=[bool]$State.Running
 $running=Update-Rdna2GuiProcessState $State
 $delta=Read-Rdna2GuiLogDelta $State
 if($null -ne $Controls){Append-Rdna2GuiLogBox $Controls.LogBox $delta}
 $url=Find-Rdna2GuiReadyUrl ([string]$State.LogText)
 if($url -and $url -cne [string]$State.ReadyUri){$State.ReadyUri=$url;Set-Rdna2GuiStatus $State ('Ready: '+$url) | Out-Null}
 elseif($wasRunning -and !$running){Set-Rdna2GuiStatus $State 'The runtime process exited. See the log.' | Out-Null}
 Update-Rdna2GuiControls $State $Controls
 if($null -ne $Controls){$Controls.StatusLabel.Text=[string]$State.Status}
 return $delta
}

# --- form construction (thin) -----------------------------------------------

function Get-Rdna2GuiControl($Form,[string]$Name) {
 $found=$Form.Controls.Find($Name,$true)
 if($found.Count -ne 1){throw "GUI control '$Name' is missing or duplicated."}
 return $found[0]
}
function New-Rdna2GuiForm($State) {
 Add-Type -AssemblyName System.Windows.Forms
 Add-Type -AssemblyName System.Drawing
 $form=New-Object Windows.Forms.Form
 $form.Name='Rdna2GuiForm'
 $form.Text='RDNA2 16 GB Runtime'
 $form.ClientSize=New-Object Drawing.Size(960,640)
 $form.MinimumSize=New-Object Drawing.Size(820,560)
 $form.StartPosition=[Windows.Forms.FormStartPosition]::CenterScreen
 $form.Font=New-Object Drawing.Font('Segoe UI',9)
 $iconPath=Join-Path $PSScriptRoot 'RDNA2.ico'
 if(Test-Path -LiteralPath $iconPath -PathType Leaf){try{$form.Icon=New-Object Drawing.Icon($iconPath)}catch{}}
 $layout=New-Object Windows.Forms.TableLayoutPanel
 $layout.Dock=[Windows.Forms.DockStyle]::Fill
 $layout.ColumnCount=2;$layout.RowCount=2
 [void]$layout.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,58)))
 [void]$layout.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,42)))
 [void]$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Percent,64)))
 [void]$layout.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Percent,36)))
 $layout.Padding=New-Object Windows.Forms.Padding(8,8,8,0)

 $list=New-Object Windows.Forms.ListView
 $list.Name='ModelList';$list.Dock=[Windows.Forms.DockStyle]::Fill;$list.View=[Windows.Forms.View]::Details
 $list.FullRowSelect=$true;$list.MultiSelect=$false;$list.HideSelection=$false;$list.ShowItemToolTips=$true
 [void]$list.Columns.Add('Model',420)
 [void]$list.Columns.Add('Family',120)
 [void]$list.Columns.Add('Source',80)
 $images=New-Object Windows.Forms.ImageList
 $images.ImageSize=New-Object Drawing.Size(16,16)
 $images.ColorDepth=[Windows.Forms.ColorDepth]::Depth32Bit
 $imageKeys=@{}
 foreach($row in @($State.Rows)){
  if(!$imageKeys.ContainsKey($row.Family)){$imageKeys[$row.Family]=$imageKeys.Count;[void]$images.Images.Add([string]$row.Family,(New-Rdna2GuiBadge $row.Color $row.Family))}
 }
 $list.SmallImageList=$images
 foreach($row in @($State.Rows)){
  $item=New-Object Windows.Forms.ListViewItem($row.Label)
  [void]$item.SubItems.Add($row.Family)
  [void]$item.SubItems.Add($(if($row.Custom){'custom'}else{'catalog'}))
  $item.ImageIndex=[int]$imageKeys[$row.Family]
  $item.Tag=[int]$row.Index
  $item.ToolTipText=[string]$row.ModelId
  [void]$list.Items.Add($item)
 }
 if($State.SelectedIndex -ge 0 -and $list.Items.Count -gt 0){$list.Items[$State.SelectedIndex].Selected=$true}
 [void]$layout.Controls.Add($list,0,0)

 $options=New-Object Windows.Forms.GroupBox
 $options.Name='OptionsGroup';$options.Text='Launch options';$options.Dock=[Windows.Forms.DockStyle]::Fill
 $grid=New-Object Windows.Forms.TableLayoutPanel
 $grid.Dock=[Windows.Forms.DockStyle]::Fill;$grid.ColumnCount=2;$grid.RowCount=9
 $grid.Padding=New-Object Windows.Forms.Padding(8)
 [void]$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Absolute,110)))
 [void]$grid.ColumnStyles.Add((New-Object Windows.Forms.ColumnStyle([Windows.Forms.SizeType]::Percent,100)))
 foreach($rowHeight in @(26,26,26,26,30,30,28,44,72)){[void]$grid.RowStyles.Add((New-Object Windows.Forms.RowStyle([Windows.Forms.SizeType]::Absolute,$rowHeight)))}
 $phoneCheck=New-Object Windows.Forms.CheckBox
 $phoneCheck.Name='PhoneCheckBox';$phoneCheck.Text='Use from my phone (or another device on my network)';$phoneCheck.AutoSize=$true;$phoneCheck.Anchor='Left'
 $noKeyCheck=New-Object Windows.Forms.CheckBox
 $noKeyCheck.Name='NoKeyCheckBox';$noKeyCheck.Text='No key - I trust this network';$noKeyCheck.AutoSize=$true;$noKeyCheck.Anchor='Left';$noKeyCheck.Visible=$false
 $toolsCheck=New-Object Windows.Forms.CheckBox
 $toolsCheck.Name='ToolsCheckBox';$toolsCheck.Text='Enable tools and skills (shell, Python, file access)';$toolsCheck.AutoSize=$true;$toolsCheck.Anchor='Left';$toolsCheck.Checked=$true
 $hudCheck=New-Object Windows.Forms.CheckBox
 $hudCheck.Name='HudCheckBox';$hudCheck.Text='Show Argus HUD (floating activity bubble)';$hudCheck.AutoSize=$true;$hudCheck.Anchor='Left';$hudCheck.Checked=$true
 $bindLabel=New-Object Windows.Forms.Label;$bindLabel.Name='BindAddressLabel';$bindLabel.Text='Bind address';$bindLabel.AutoSize=$true;$bindLabel.Anchor='Left';$bindLabel.Visible=$false
 $bindBox=New-Object Windows.Forms.TextBox;$bindBox.Name='BindAddressBox';$bindBox.Text=[string]$State.BindAddress;$bindBox.Width=150;$bindBox.Anchor='Left';$bindBox.Visible=$false
 $keyLabel=New-Object Windows.Forms.Label;$keyLabel.Name='ApiKeyLabel';$keyLabel.Text='Key for your phone';$keyLabel.AutoSize=$true;$keyLabel.Anchor='Left';$keyLabel.Visible=$false
 $keyBox=New-Object Windows.Forms.TextBox;$keyBox.Name='ApiKeyBox';$keyBox.UseSystemPasswordChar=$false;$keyBox.Width=220;$keyBox.Anchor='Left';$keyBox.Visible=$false
 $portLabel=New-Object Windows.Forms.Label;$portLabel.Name='PortLabel';$portLabel.Text=('Port: {0} (first free port is used at launch)' -f [int]$State.Settings.Port);$portLabel.AutoSize=$true
 $buttonPanel=New-Object Windows.Forms.FlowLayoutPanel
 $buttonPanel.Dock=[Windows.Forms.DockStyle]::Fill;$buttonPanel.FlowDirection='LeftToRight';$buttonPanel.WrapContents=$false;$buttonPanel.Padding=New-Object Windows.Forms.Padding(0,6,0,0)
 $startButton=New-Object Windows.Forms.Button;$startButton.Name='StartButton';$startButton.Text='Start';$startButton.Width=88;$startButton.Height=28
 $stopButton=New-Object Windows.Forms.Button;$stopButton.Name='StopButton';$stopButton.Text='Stop';$stopButton.Width=88;$stopButton.Height=28;$stopButton.Enabled=$false
 $openButton=New-Object Windows.Forms.Button;$openButton.Name='OpenUiButton';$openButton.Text='Open UI';$openButton.Width=88;$openButton.Height=28;$openButton.Enabled=$false
 [void]$buttonPanel.Controls.Add($startButton);[void]$buttonPanel.Controls.Add($stopButton);[void]$buttonPanel.Controls.Add($openButton)
 $hintLabel=New-Object Windows.Forms.Label
 $hintLabel.Name='HintLabel'
 $hintLabel.Text='This PC only. Tick the box above to use it from your phone or another device.'
 $hintLabel.AutoSize=$false;$hintLabel.Height=72;$hintLabel.Anchor='Left'
 [void]$grid.Controls.Add($phoneCheck,0,0);$grid.SetColumnSpan($phoneCheck,2)
 [void]$grid.Controls.Add($noKeyCheck,0,1);$grid.SetColumnSpan($noKeyCheck,2)
 [void]$grid.Controls.Add($toolsCheck,0,2);$grid.SetColumnSpan($toolsCheck,2)
 [void]$grid.Controls.Add($hudCheck,0,3);$grid.SetColumnSpan($hudCheck,2)
 [void]$grid.Controls.Add($bindLabel,0,4);[void]$grid.Controls.Add($bindBox,1,4)
 [void]$grid.Controls.Add($keyLabel,0,5);[void]$grid.Controls.Add($keyBox,1,5)
 [void]$grid.Controls.Add($portLabel,0,6);$grid.SetColumnSpan($portLabel,2)
 [void]$grid.Controls.Add($buttonPanel,0,7);$grid.SetColumnSpan($buttonPanel,2)
 [void]$grid.Controls.Add($hintLabel,0,8);$grid.SetColumnSpan($hintLabel,2)
 [void]$options.Controls.Add($grid)
 [void]$layout.Controls.Add($options,1,0)

 $bottom=New-Object Windows.Forms.Panel
 $bottom.Dock=[Windows.Forms.DockStyle]::Fill
 $logBox=New-Object Windows.Forms.TextBox
 $logBox.Name='LogBox';$logBox.Multiline=$true;$logBox.ReadOnly=$true;$logBox.ScrollBars='Vertical';$logBox.Dock=[Windows.Forms.DockStyle]::Fill
 $logBox.BackColor=[Drawing.Color]::FromArgb(255,18,24,32);$logBox.ForeColor=[Drawing.Color]::FromArgb(255,214,222,230)
 $logBox.Font=New-Object Drawing.Font('Consolas',9)
 $statusLabel=New-Object Windows.Forms.Label
 $statusLabel.Name='StatusLabel';$statusLabel.Text=[string]$State.Status;$statusLabel.Dock=[Windows.Forms.DockStyle]::Top;$statusLabel.Height=24
 [void]$bottom.Controls.Add($logBox)
 [void]$bottom.Controls.Add($statusLabel)
 [void]$layout.Controls.Add($bottom,0,1)
 $layout.SetColumnSpan($bottom,2)
 [void]$form.Controls.Add($layout)
 return $form
}

# --- self test and entry points ---------------------------------------------

function Invoke-Rdna2GuiSelfTest([string]$Root,[string]$ConfigFile,[string]$DataDirectory) {
 $state=New-Rdna2GuiState -Root $Root -ConfigFile $ConfigFile -DataDirectory $DataDirectory
 $form=New-Rdna2GuiForm $state
 try{
  $names=@('ModelList','PhoneCheckBox','NoKeyCheckBox','ToolsCheckBox','HudCheckBox','BindAddressBox','ApiKeyBox','HintLabel','PortLabel','StartButton','StopButton','OpenUiButton','StatusLabel','LogBox')
  foreach($name in $names){Get-Rdna2GuiControl $form $name | Out-Null}
  $list=Get-Rdna2GuiControl $form 'ModelList'
  if($list.Items.Count -ne $state.Rows.Count){throw 'The model list does not match the preset rows.'}
  if($list.Columns.Count -lt 2){throw 'The model list is missing the family column.'}
  if($null -eq $list.SmallImageList -or $list.SmallImageList.Images.Count -lt 1){throw 'The model list has no family badges.'}
  $start=Get-Rdna2GuiControl $form 'StartButton';$stop=Get-Rdna2GuiControl $form 'StopButton';$open=Get-Rdna2GuiControl $form 'OpenUiButton'
  if(!$start.Enabled -or $stop.Enabled -or $open.Enabled){throw 'Initial button state is wrong.'}
  $toolsDefault=Get-Rdna2GuiControl $form 'ToolsCheckBox'
  if(!$toolsDefault.Checked){throw 'Tools and skills must be enabled by default.'}
  $hudDefault=Get-Rdna2GuiControl $form 'HudCheckBox'
  if(!$hudDefault.Checked){throw 'Argus HUD must be enabled by default.'}
  if($form.Visible){throw 'The self-test form must not be visible.'}
  $hostPath=Get-Rdna2GuiHostPath
  return [pscustomobject]@{pass=$true;script='RDNA2.Gui.ps1';host=[IO.Path]::GetFileName($hostPath);ps_version=$PSVersionTable.PSVersion.ToString();apartment=[string][Threading.Thread]::CurrentThread.GetApartmentState();controls=$names;model_rows=$state.Rows.Count;families=@($state.Rows|ForEach-Object{$_.Family}|Select-Object -Unique);bind_default=$state.BindAddress;tools_default=$toolsDefault.Checked;hud_default=$hudDefault.Checked;config_file=$state.ConfigFile}
 }finally{$form.Dispose()}
}
function Invoke-Rdna2GuiMain([string]$Root,[string]$ConfigFile,[string]$DataDirectory) {
 Add-Type -AssemblyName System.Windows.Forms
 $apartment=[Threading.Thread]::CurrentThread.GetApartmentState()
 if($apartment -ne [Threading.ApartmentState]::STA){
  # WinForms dialogs need STA; relaunch hidden in an STA host instead. The
  # marker prevents an endless relaunch if the host cannot provide STA.
  if($env:RDNA2_GUI_STA_RELAUNCH -eq '1'){throw 'The RDNA2 GUI requires an STA host. Run powershell.exe -STA -File RDNA2.Gui.ps1.'}
  $hostPath=Get-Rdna2GuiHostPath
  $arguments=@('-NoLogo','-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',(ConvertTo-Rdna2Argument $PSCommandPath))
  if($ConfigFile){$arguments+=@('-ConfigFile',(ConvertTo-Rdna2Argument $ConfigFile))}
  if($DataDirectory){$arguments+=@('-DataDirectory',(ConvertTo-Rdna2Argument $DataDirectory))}
  $env:RDNA2_GUI_STA_RELAUNCH='1'
  try{Start-Process -FilePath $hostPath -ArgumentList (($arguments|ForEach-Object{[string]$_}) -join ' ') -WindowStyle Hidden}finally{Remove-Item Env:\RDNA2_GUI_STA_RELAUNCH -ErrorAction SilentlyContinue}
  return
 }
 [Windows.Forms.Application]::EnableVisualStyles()
 $state=New-Rdna2GuiState -Root $Root -ConfigFile $ConfigFile -DataDirectory $DataDirectory
 $form=New-Rdna2GuiForm $state
 $controls=@{}
 foreach($name in @('ModelList','PhoneCheckBox','NoKeyCheckBox','ToolsCheckBox','HudCheckBox','BindAddressBox','ApiKeyBox','HintLabel','PortLabel','StartButton','StopButton','OpenUiButton','StatusLabel','LogBox')){$controls[$name]=Get-Rdna2GuiControl $form $name}
 $script:Rdna2GuiApplyPhoneMode={Set-Rdna2GuiPhoneMode $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls ([bool]$script:Rdna2GuiContext.Controls.PhoneCheckBox.Checked) ([bool]$script:Rdna2GuiContext.Controls.NoKeyCheckBox.Checked)|Out-Null}
 $controls.PhoneCheckBox.Add_CheckedChanged({& $script:Rdna2GuiApplyPhoneMode})
 $controls.NoKeyCheckBox.Add_CheckedChanged({& $script:Rdna2GuiApplyPhoneMode})
 $timer=New-Object Windows.Forms.Timer
 $timer.Interval=500
 $script:Rdna2GuiContext=@{State=$state;Controls=$controls;Form=$form;Timer=$timer}
 $controls.StartButton.Add_Click({Invoke-Rdna2GuiStart $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls|Out-Null})
 $controls.StopButton.Add_Click({Invoke-Rdna2GuiStop $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls|Out-Null})
 $controls.OpenUiButton.Add_Click({try{Invoke-Rdna2GuiOpenUi $script:Rdna2GuiContext.State|Out-Null}catch{Set-Rdna2GuiStatus $script:Rdna2GuiContext.State $_.Exception.Message|Out-Null;$script:Rdna2GuiContext.Controls.StatusLabel.Text=[string]$script:Rdna2GuiContext.State.Status}})
 $controls.ModelList.Add_SelectedIndexChanged({if($script:Rdna2GuiContext.Controls.ModelList.SelectedIndices.Count -gt 0){Set-Rdna2GuiSelection $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls.ModelList.SelectedIndices[0]|Out-Null}})
 $timer.Add_Tick({Invoke-Rdna2GuiTick $script:Rdna2GuiContext.State $script:Rdna2GuiContext.Controls|Out-Null})
 $form.Add_FormClosing({if($script:Rdna2GuiContext.State.Running){Stop-Rdna2GuiProcess $script:Rdna2GuiContext.State|Out-Null}})
 Set-Rdna2GuiStatus $state 'Select a model and press Start.'|Out-Null
 $controls.StatusLabel.Text=[string]$state.Status
 Update-Rdna2GuiControls $state $controls
 $timer.Start()
 try{[void][Windows.Forms.Application]::Run($form)}finally{$timer.Dispose();$form.Dispose()}
}

$rdna2GuiDotSourced=$MyInvocation.InvocationName -eq '.'
if($SelfTest){
 $effectiveData=$DataDirectory
 if([string]::IsNullOrWhiteSpace($effectiveData)){$effectiveData=Join-Path ([IO.Path]::GetTempPath()) ('rdna2-gui-selftest-'+$PID)}
 $result=$null
 try{$result=Invoke-Rdna2GuiSelfTest -Root $PSScriptRoot -ConfigFile $ConfigFile -DataDirectory $effectiveData}catch{$result=[pscustomobject]@{pass=$false;script='RDNA2.Gui.ps1';error=$_.Exception.Message}}
 if($rdna2GuiDotSourced){return $result}
 $result|ConvertTo-Json -Depth 6
 if([bool]$result.pass){exit 0}else{exit 1}
}
if($rdna2GuiDotSourced){return}
Invoke-Rdna2GuiMain -Root $PSScriptRoot -ConfigFile $ConfigFile -DataDirectory $DataDirectory
