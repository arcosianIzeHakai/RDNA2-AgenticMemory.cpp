# SPDX-License-Identifier: MIT
# Headless tests for the RDNA2 GUI launcher, its hidden entry points and the
# desktop shortcut creator. No window is ever shown and no model or server is
# started: the form is only constructed, and process management is exercised
# with a fake child process.
param([string]$WorkDirectory)
$ErrorActionPreference='Stop';$root=Split-Path -Parent $PSScriptRoot
$self=[Diagnostics.Process]::GetCurrentProcess()
try{$allowed=[long]$self.ProcessorAffinity.ToInt64();$limited=$allowed -band 255;if($limited -ne 0){$self.ProcessorAffinity=[IntPtr]::new($limited)}}catch{}
try{$self.PriorityClass='BelowNormal'}catch{}
$self.Dispose()
if(!$WorkDirectory){throw 'Pass a writable temporary WorkDirectory outside the release archive.'}
$work=[IO.Path]::GetFullPath($WorkDirectory);New-Item -ItemType Directory -Force -Path $work|Out-Null
$env:TEMP=$work;$env:TMP=$work
$ProgressPreference='SilentlyContinue'
$guiPath=Join-Path $root 'RDNA2.Gui.ps1'
$shortcutsPath=Join-Path $root 'Create-Shortcuts.ps1'
$hostExe=[Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
# Dot-sourcing defines the GUI functions (and the launcher functions they use)
# and returns before any form is shown.
. $guiPath
$script:checks=0
function Check($value,[string]$label){$script:checks++;if(!$value){throw "FAILED:$label"}}
function Reject([scriptblock]$action,[string]$label){$rejected=$false;try{&$action|Out-Null}catch{$rejected=$true};Check $rejected $label}
function Get-JsonOutput($Output){
 $lines=@($Output|ForEach-Object{[string]$_})
 $start=-1
 for($index=0;$index -lt $lines.Count;$index++){if($lines[$index] -match '^\s*\{'){$start=$index;break}}
 if($start -lt 0){throw 'No JSON output was produced.'}
 $json=($lines[$start..($lines.Count-1)] -join "`n")
 return ($json|ConvertFrom-Json)
}

foreach($file in @('RDNA2.Gui.ps1','Create-Shortcuts.ps1','tests\Test-Gui.ps1')){$tokens=$null;$errors=$null;[Management.Automation.Language.Parser]::ParseFile((Join-Path $root $file),[ref]$tokens,[ref]$errors)|Out-Null;Check ($errors.Count -eq 0) "syntax:$file"}

# -SelfTest runs in a child host of the SAME version as this test, builds the
# form, asserts the controls and exits without showing anything.
$selfTestData=Join-Path $work 'selftest-data'
$selfTestOutput=& $hostExe -NoLogo -NoProfile -STA -ExecutionPolicy Bypass -File $guiPath -SelfTest -DataDirectory $selfTestData 2>&1
Check ($LASTEXITCODE -eq 0) "SelfTest exit code ($LASTEXITCODE)"
$selfTestResult=Get-JsonOutput $selfTestOutput
Check ([bool]$selfTestResult.pass) 'SelfTest reports pass'
foreach($name in @('ModelList','HudCheckBox','BindAddressBox','ApiKeyBox','PortLabel','StartButton','StopButton','OpenUiButton','StatusLabel','LogBox')){Check (@($selfTestResult.controls) -contains $name) "SelfTest control: $name"}
Check ($selfTestResult.script -eq 'RDNA2.Gui.ps1') 'SelfTest reports its script'
Check ($selfTestResult.model_rows -eq 36) 'SelfTest lists the 36 catalog presets'
Check ($selfTestResult.bind_default -eq '127.0.0.1') 'SelfTest default bind address'
Check ([bool]$selfTestResult.hud_default) 'SelfTest reports Argus HUD enabled by default'
Check ($selfTestResult.apartment -eq 'STA') 'SelfTest runs in STA'
$selfTestSettingsPath=Join-Path $selfTestData 'settings.json'
$selfTestLeftover=$false
if(Test-Path -LiteralPath $selfTestSettingsPath){$selfTestSettings=Get-Content -LiteralPath $selfTestSettingsPath -Raw|ConvertFrom-Json;$selfTestModelNames=@($selfTestSettings.models.PSObject.Properties|ForEach-Object{$_.Name});$selfTestLeftover=$selfTestModelNames -contains 'selftest-preset.gguf'}
Check (!$selfTestLeftover) 'SelfTest store round-trip leaves no preset behind in scratch settings'

# Form construction in this process: controls exist, the window stays hidden.
$state=New-Rdna2GuiState -Root $root -ConfigFile (Join-Path $work 'settings.json') -DataDirectory (Join-Path $work 'data')
Check ($state.Rows.Count -eq 36 -and $state.SelectedIndex -eq 0) 'GUI state lists the presets'
Check ($state.Presets.Count -eq $state.Rows.Count) 'One row per preset'
Check ($state.LoadingPresetId -eq '') 'GUI state starts with no loading preset'
Check ($state.HudEnabled) 'GUI state enables Argus HUD by default'
$form=New-Rdna2GuiForm $state
try{
 Check (!$form.Visible) 'The form is constructed but not shown'
 Check ((Get-Rdna2GuiControl $form 'ModelList').Items.Count -eq 36) 'The list shows every preset'
 Check ((Get-Rdna2GuiControl $form 'BindAddressBox').Text -eq '127.0.0.1') 'Bind box defaults to loopback'
 Check ((Get-Rdna2GuiControl $form 'HudCheckBox').Checked) 'Argus HUD checkbox starts checked'
 Check (!(Get-Rdna2GuiControl $form 'StopButton').Enabled -and !(Get-Rdna2GuiControl $form 'OpenUiButton').Enabled) 'Stop and Open UI start disabled'
 Reject {Get-Rdna2GuiControl $form 'NoSuchControl'} 'A missing control is rejected'
}finally{$form.Dispose()}

# Selection and state helpers.
$row=Set-Rdna2GuiSelection $state 5
Check ($row.Index -eq 5 -and $state.SelectedIndex -eq 5) 'Selection is stored'
Check ((Get-Rdna2GuiSelectedPreset $state).model_id -eq $state.Presets[5].model_id) 'Selected preset resolves'
Reject {Set-Rdna2GuiSelection $state 999} 'Out-of-range selection rejected'
Reject {Set-Rdna2GuiSelection $state -1} 'Negative selection rejected'
$noSelection=@{SelectedIndex=-1;Presets=@()}
Reject {Get-Rdna2GuiSelectedPreset $noSelection} 'Missing selection rejected'

# Family badges: known families keep a fixed color, unknown ones are stable.
$qwenRow=@($state.Rows|Where-Object{$_.Family -eq 'Qwen'})[0]
Check ($qwenRow.Color -eq (Get-Rdna2GuiFamilyColor 'Qwen')) 'Known family color is applied'
Check ((Get-Rdna2GuiFamilyColor 'Qwen') -eq (Get-Rdna2GuiFamilyColor 'Qwen')) 'Known family color is stable'
Check ((Get-Rdna2GuiFamilyColor 'brand-new-family') -eq (Get-Rdna2GuiFamilyColor 'brand-new-family')) 'Unknown family color is deterministic'
Check ((Get-Rdna2GuiFamilyColor 'brand-new-family') -match '^#[0-9A-Fa-f]{6}$') 'Family colors are hex values'
$badge=New-Rdna2GuiBadge '#7C4DFF' 'Qwen'
try{Check ($badge.Width -eq 16 -and $badge.Height -eq 16 -and $badge.GetPixel(8,8).A -gt 0) 'Badge bitmap is drawn'}finally{$badge.Dispose()}
$customPreset=New-Rdna2CustomPreset 'D:\virtual\GuiCustom.gguf' @{architecture='qwen2';context_length=[long]4096;vision=$false}
$customRows=@(Get-Rdna2GuiModelRows @($customPreset))
Check ($customRows.Count -eq 1 -and $customRows[0].Custom -and $customRows[0].Family -eq 'qwen2' -and $customRows[0].Label -like '*(custom)*') 'Custom preset row carries its architecture and marker'

# Missing-file badge: a preset whose model file is under neither saved paths
# nor the model roots (env LLAMA_RUNTIME_MODELS_DIR, then D:\models) is
# suffixed in the row label only; model_id stays intact either way.
$badgeDir=Join-Path $work 'badge-models';New-Item -ItemType Directory -Force $badgeDir|Out-Null
[IO.File]::WriteAllBytes((Join-Path $badgeDir 'badge-present.gguf'),[Text.Encoding]::ASCII.GetBytes('GGUF'+('x'*20)))
$previousBadgeDir=$env:LLAMA_RUNTIME_MODELS_DIR
$env:LLAMA_RUNTIME_MODELS_DIR=$badgeDir
try{
 $presentPreset=[pscustomobject]@{model_id='badge-present.gguf';custom=$false;vision=$false;ini=[pscustomobject]@{}}
 $absentPreset=[pscustomobject]@{model_id='badge-absent-9f3k2.gguf';custom=$false;vision=$false;ini=[pscustomobject]@{}}
 $badgeRows=@(Get-Rdna2GuiModelRows @($presentPreset,$absentPreset))
 Check ($badgeRows.Count -eq 2) 'Badge rows are built for present and absent presets'
 Check (!$badgeRows[0].Missing -and $badgeRows[0].Label -notlike '*not on this PC*' -and $badgeRows[0].ModelId -ceq 'badge-present.gguf') 'Present model row is unchanged with model_id intact'
 Check ($badgeRows[1].Missing -and $badgeRows[1].Label -like '*(not on this PC)' -and $badgeRows[1].ModelId -ceq 'badge-absent-9f3k2.gguf') 'Absent model row is badged in the label only'
 $badgeSettings=New-Rdna2Settings
 $badgeSettings.models['badge-absent-9f3k2.gguf']=@{model=(Join-Path $badgeDir 'badge-present.gguf')}
 $savedRows=@(Get-Rdna2GuiModelRows @($absentPreset) @() $badgeSettings)
 Check (!$savedRows[0].Missing -and $savedRows[0].Label -notlike '*not on this PC*') 'Saved model path counts as found without the roots'
}finally{$env:LLAMA_RUNTIME_MODELS_DIR=$previousBadgeDir}

# Model paths: catalog filenames resolve in the model folders (and saved
# paths win) with no file picker anywhere; unknown files refuse plainly.
$settingsFile=Join-Path $work 'paths-settings.json'
Write-Rdna2Settings $settingsFile (New-Rdna2Settings)
$pathState=New-Rdna2GuiState -Root $root -ConfigFile $settingsFile -DataDirectory (Join-Path $work 'data')
$simple=$null;$simpleIndex=-1
for($index=0;$index -lt $pathState.Presets.Count;$index++){
 $candidate=$pathState.Presets[$index]
 if(!$candidate.vision -and $candidate.ini.PSObject.Properties.Name -notcontains 'chat-template-file' -and $candidate.ini.PSObject.Properties.Name -notcontains 'ple'){$simple=$candidate;$simpleIndex=$index;break}
}
Check ($null -ne $simple) 'A preset without extra files exists'
Set-Rdna2GuiSelection $pathState $simpleIndex | Out-Null
$modelDirectory=Join-Path $work 'models';New-Item -ItemType Directory -Force $modelDirectory|Out-Null
$modelPath=Join-Path $modelDirectory $simple.model_id
[IO.File]::WriteAllBytes($modelPath,[Text.Encoding]::ASCII.GetBytes('GGUF'+('x'*20)))
$script:guiModelPick=$modelPath;$script:guiPickCalls=0
function Select-Rdna2File([string]$Title,[string]$Expected,[switch]$Template,[switch]$ConsoleOnly){$script:guiPickCalls++;return $script:guiModelPick}
$previousModelsDir=$env:LLAMA_RUNTIME_MODELS_DIR
$env:LLAMA_RUNTIME_MODELS_DIR=$modelDirectory
try{
 $paths=Resolve-Rdna2GuiModelPaths $pathState $simple
 Check ($paths.model -eq $modelPath) 'Catalog filename resolves in model folders without the picker'
 Check ($script:guiPickCalls -eq 0) 'Known-path resolution never calls the file picker'
 Check ((Read-Rdna2Settings $settingsFile).models.ContainsKey($simple.model_id)) 'Resolved paths are saved for the runner'
 Check ((Resolve-Rdna2GuiModelPaths $pathState $simple).model -eq $modelPath) 'Saved paths resolve on the next load'
 $absent=[pscustomobject]@{model_id='absent-local-model.gguf';custom=$false;vision=$false;ini=[pscustomobject]@{'model'='@MODEL_ROOT@/absent-local-model.gguf';c='4096'}}
 $refused=$false;$message=''
 try{Resolve-Rdna2GuiModelPaths $pathState $absent|Out-Null}catch{$refused=$true;$message=$_.Exception.Message}
 Check $refused 'Unknown preset files are refused'
 Check ($message -match 'Edit preset') 'Refusal explains where to choose the file'
 Check ($script:guiPickCalls -eq 0) 'Unknown-path refusal never calls the file picker'
}finally{$env:LLAMA_RUNTIME_MODELS_DIR=$previousModelsDir}

# Bind address and API key rules (the launcher validates the final arguments).
Check ((Assert-Rdna2GuiBindInput '' '') -eq '127.0.0.1') 'Blank bind defaults to loopback'
Check ((Assert-Rdna2GuiBindInput '127.0.0.1' '') -eq '127.0.0.1') 'Loopback needs no key'
Check ((Assert-Rdna2GuiBindInput 'localhost' '') -eq 'localhost') 'localhost needs no key'
Check (Test-Rdna2GuiLoopback '::1') 'IPv6 loopback is recognized'
Check ((Assert-Rdna2GuiBindInput '0.0.0.0' 'gui-sekret-42') -eq '0.0.0.0') 'LAN bind with a key is accepted'
Check ((Assert-Rdna2GuiBindInput '192.168.1.20' 'gui-sekret-42') -eq '192.168.1.20') 'LAN IP with a key is accepted'
Reject {Assert-Rdna2GuiBindInput '0.0.0.0' ''} 'LAN bind without a key is rejected'
Reject {Assert-Rdna2GuiBindInput 'not a host' ''} 'Invalid bind address is rejected'
Reject {Assert-Rdna2GuiBindInput 'bad;host' ''} 'Shell metacharacters in the bind address are rejected'
Reject {New-Rdna2Arguments $simple $paths 8080 $work (Join-Path $work 'ui.json') $work '0.0.0.0' ''} 'Launcher rejects LAN bind without a key'
$lanArguments=New-Rdna2Arguments $simple $paths 8080 $work (Join-Path $work 'ui.json') $work '0.0.0.0' 'gui-sekret-42'
$hostAt=[array]::IndexOf($lanArguments,'--host')
Check ($hostAt -ge 0 -and $lanArguments[$hostAt+1] -eq '0.0.0.0') 'Launcher passes the LAN bind address'
Check (($lanArguments -join ' ') -notmatch 'gui-sekret-42') 'API key never appears in the launcher arguments'

# Launch configuration and the hidden child spec.
$state.BindAddress='0.0.0.0';$state.ApiKey='gui-sekret-42'
$config=New-Rdna2GuiLaunchConfig $state $simple $paths
Check ($config.BindAddress -eq '0.0.0.0' -and $config.ApiKey -eq 'gui-sekret-42' -and $config.PresetId -eq $simple.model_id) 'Launch config carries preset, bind and key'
Check ($config.HudTrayOff) 'Launch config carries HUD tray-off (GUI owns the tray)'
Check ($config.HudEnabled) 'Launch config enables Argus HUD by default'
$state.HudEnabled=$false
$optOutConfig=New-Rdna2GuiLaunchConfig $state $simple $paths
Check (!$optOutConfig.HudEnabled) 'Launch config carries the HUD opt-out'
$state.HudEnabled=$true
$state.ApiKey=''
Reject {New-Rdna2GuiLaunchConfig $state $simple $paths} 'Launch config refuses LAN bind without a key'
$state.BindAddress='127.0.0.1'
$loopbackConfig=New-Rdna2GuiLaunchConfig $state $simple $paths
Check ($loopbackConfig.ApiKey -eq '' -and $loopbackConfig.BindAddress -eq '127.0.0.1') 'Loopback launch config needs no key'
$spec=New-Rdna2GuiLaunchSpec $state $loopbackConfig $hostExe
Check (Test-Path -LiteralPath $spec.RunnerPath -PathType Leaf) 'Runner script is written'
Check (Test-Path -LiteralPath $spec.ConfigPath -PathType Leaf) 'Launch config file is written'
Check ((Get-Content -LiteralPath $spec.RunnerPath -Raw) -match 'Start-Rdna2Runtime') 'Runner calls Start-Rdna2Runtime'
Check ((Get-Content -LiteralPath $spec.RunnerPath -Raw) -match 'HudTrayOff') 'Runner forwards the HUD tray-off (GUI owns tray)'
Check ((Get-Content -LiteralPath $spec.RunnerPath -Raw) -match 'NoHud') 'Runner forwards the HUD opt-out'
Check ($spec.CommandLine -match '\-File' -and $spec.CommandLine -match 'gui-run-') 'Runner path is on the command line'
$savedConfig=Get-Content -LiteralPath $spec.ConfigPath -Raw|ConvertFrom-Json
Check ($savedConfig.PresetId -eq $simple.model_id -and $savedConfig.BindAddress -eq '127.0.0.1') 'Launch config file carries preset and bind'
Check ($savedConfig.HudTrayOff) 'Launch config file carries HUD tray-off'
Check ($savedConfig.HudEnabled) 'Launch config file carries Argus HUD by default'
Check ($spec.LogFile -like '*\logs\*' -and $spec.ErrorLogFile -like '*\logs\*') 'Runtime logs live under the data directory'
Check ($spec.FilePath -eq $hostExe -and $spec.WorkingDirectory -eq ([IO.Path]::GetFullPath($root))) 'Child spec uses this host and the package root'
$state.BindAddress='0.0.0.0';$state.ApiKey='gui-sekret-42'
$keySpec=New-Rdna2GuiLaunchSpec $state (New-Rdna2GuiLaunchConfig $state $simple $paths) $hostExe
Check ($keySpec.CommandLine -notmatch 'gui-sekret-42') 'API key is not on the child command line'
Check ((Get-Content -LiteralPath $keySpec.ConfigPath -Raw|ConvertFrom-Json).ApiKey -eq 'gui-sekret-42') 'API key travels in the transient config file'
$state.ApiKey='';$state.BindAddress='127.0.0.1'

# Server URI and readiness/port detection.
Check ((Get-Rdna2GuiServerUri '127.0.0.1' 8080) -eq 'http://127.0.0.1:8080/') 'Loopback server URI'
Check ((Get-Rdna2GuiServerUri '0.0.0.0' 8080) -eq 'http://127.0.0.1:8080/') 'Any-address URI probes loopback'
Check ((Get-Rdna2GuiServerUri '192.168.1.20' 9000) -eq 'http://192.168.1.20:9000/') 'LAN server URI'
Check ((Get-Rdna2GuiServerUri '::1' 8080) -eq 'http://[::1]:8080/') 'IPv6 server URI'
Reject {Get-Rdna2GuiServerUri '127.0.0.1' 0} 'Invalid port rejected'
Check ((Find-Rdna2GuiReadyUrl "Loading model...`nReady: http://127.0.0.1:8091/`nAPI base URL: http://127.0.0.1:8091/v1") -eq 'http://127.0.0.1:8091/') 'Ready URL is parsed from the launcher output'
Check ((Find-Rdna2GuiReadyUrl 'Loading model...') -eq '') 'No ready URL before the server is up'
Check (!(Test-Rdna2GuiServerReady '')) 'Empty URI is never ready'
Check (!(Test-Rdna2GuiServerReady 'http://127.0.0.1:1/')) 'Closed port is not ready'

# Incremental log streaming.
$logFile=Join-Path $work 'delta.log'
[IO.File]::WriteAllText($logFile,"line one`nline two`n")
$offset=[long]0
Check ((Get-Rdna2GuiFileDelta $logFile ([ref]$offset)) -eq "line one`nline two`n") 'First log read returns everything'
Check ($offset -eq (Get-Item -LiteralPath $logFile).Length) 'Offset advances to the end'
Check ((Get-Rdna2GuiFileDelta $logFile ([ref]$offset)) -eq '') 'Second log read returns nothing new'
[IO.File]::AppendAllText($logFile,'line three')
Check ((Get-Rdna2GuiFileDelta $logFile ([ref]$offset)) -eq 'line three') 'Only appended text is returned'
$offset=[long]999999
Check ((Get-Rdna2GuiFileDelta $logFile ([ref]$offset)) -eq "line one`nline two`nline three") 'Stale offset restarts from the beginning'
Check ((Get-Rdna2GuiFileDelta (Join-Path $work 'missing.log') ([ref]$offset)) -eq '') 'Missing log file reads as empty'
$logState=@{LogFile=$logFile;ErrorLogFile=(Join-Path $work 'delta.err.log');LogOffset=[long]0;ErrorOffset=[long]0;LogText=''}
[IO.File]::WriteAllText($logState.LogFile,'alpha')
[IO.File]::WriteAllText($logState.ErrorLogFile,'beta')
$deltaText=Read-Rdna2GuiLogDelta $logState
Check ($deltaText -match 'alpha' -and $deltaText -match 'beta') 'stdout and stderr are merged'
Check ($logState.LogText -match 'alpha') 'Log text is accumulated'

# Start/stop of a fake runtime process: the tree (runner + child) must die.
$fakeScript=Join-Path $work 'fake-runtime.ps1'
[IO.File]::WriteAllText($fakeScript,@'
param([string]$PidFile,[string]$HostPath)
$child = Start-Process -FilePath $HostPath -ArgumentList @('-NoLogo','-NoProfile','-Command','Start-Sleep -Seconds 300') -PassThru -WindowStyle Hidden
Set-Content -LiteralPath $PidFile -Value ("{0} {1}" -f $PID, $child.Id)
Write-Host 'fake runtime running'
Start-Sleep -Seconds 300
'@)
$pidFile=Join-Path $work 'fake.pids'
$fakeSpec=@{FilePath=$hostExe;Arguments=@('-NoLogo','-NoProfile','-ExecutionPolicy','Bypass','-File',$fakeScript,'-PidFile',$pidFile,'-HostPath',$hostExe);WorkingDirectory=$work;LogFile=(Join-Path $work 'fake.out.log');ErrorLogFile=(Join-Path $work 'fake.err.log');RunnerPath='';ConfigPath=''}
$processState=@{Process=$null;Running=$false;ReadyUri='';LogFile='';ErrorLogFile='';LogOffset=[long]0;ErrorOffset=[long]0;LogText=''}
$fakeProcess=Start-Rdna2GuiProcess $processState $fakeSpec
Check ($fakeProcess.Id -gt 0 -and $processState.Running -and (Test-Rdna2GuiProcessRunning $processState)) 'Fake runtime starts hidden'
$waited=0
while(!(Test-Path -LiteralPath $pidFile) -and $waited -lt 200){Start-Sleep -Milliseconds 100;$waited++}
Check (Test-Path -LiteralPath $pidFile) 'Fake runtime wrote its process IDs'
$ids=((Get-Content -LiteralPath $pidFile -Raw).Trim() -split '\s+')
$runnerId=[int]$ids[0];$childId=[int]$ids[1]
Check ($runnerId -eq $fakeProcess.Id) 'Runner PID matches the started process'
Check ($null -ne (Get-Process -Id $childId -ErrorAction SilentlyContinue)) 'Fake child process is alive'
$waited=0
while($processState.LogText -notmatch 'fake runtime running' -and $waited -lt 50){Start-Sleep -Milliseconds 100;Read-Rdna2GuiLogDelta $processState|Out-Null;$waited++}
Check ($processState.LogText -match 'fake runtime running') 'Fake runtime output is streamed'
Stop-Rdna2GuiProcess $processState|Out-Null
Check (!$processState.Running -and $null -eq $processState.Process) 'Stop clears the running state'
Check (!(Test-Rdna2GuiProcessRunning $processState)) 'Stopped process is not running'
Check ($null -eq (Get-Process -Id $childId -ErrorAction SilentlyContinue)) 'Stop kills the process tree'
Check ((Update-Rdna2GuiProcessState $processState) -eq $false) 'Exited process updates the state to stopped'

# Start error paths through thin control stubs (no real window).
$stubControls=@{BindAddressBox=[pscustomobject]@{Text='0.0.0.0'};ApiKeyBox=[pscustomobject]@{Text=''};StartButton=[pscustomobject]@{Enabled=$true};StopButton=[pscustomobject]@{Enabled=$false};OpenUiButton=[pscustomobject]@{Enabled=$false};StatusLabel=[pscustomobject]@{Text=''};LogBox=$null}
$errorState=New-Rdna2GuiState -Root $root -ConfigFile $settingsFile -DataDirectory (Join-Path $work 'data')
Set-Rdna2GuiSelection $errorState $simpleIndex|Out-Null
$status=Invoke-Rdna2GuiStart $errorState $stubControls
Check ($status -match 'API key') 'Start refuses a LAN bind without a key'
Check ($errorState.HudEnabled) 'Missing HUD checkbox defaults to enabled in state'
Check (!$errorState.Running) 'No process starts on invalid bind input'
Reject {Invoke-Rdna2GuiOpenUi $errorState} 'Open UI refuses before the server is ready'

# Desktop shortcut creator against a temporary desktop directory.
$desktop=Join-Path $work 'desktop';$icon=Join-Path $work 'RDNA2.ico'
$shortcutOutput=& $hostExe -NoLogo -NoProfile -ExecutionPolicy Bypass -File $shortcutsPath -Desktop $desktop -IconPath $icon 2>&1
Check ($LASTEXITCODE -eq 0) "Shortcut creator exit code ($LASTEXITCODE)"
$shortcutResult=Get-JsonOutput $shortcutOutput
Check ([bool]$shortcutResult.pass -and @($shortcutResult.shortcuts).Count -eq 3) 'Shortcut creator reports three shortcuts'
$guiShortcut=Join-Path $desktop 'RDNA2 Runtime.lnk'
$mstyShortcut=Join-Path $desktop 'RDNA2 - Msty setup.lnk'
$hudShortcut=Join-Path $desktop 'Argus HUD.lnk'
Check ((Test-Path -LiteralPath $guiShortcut) -and (Test-Path -LiteralPath $mstyShortcut) -and (Test-Path -LiteralPath $hudShortcut)) 'All three shortcuts exist'
Check (Test-Path -LiteralPath $icon -PathType Leaf) 'Icon is generated'
$iconBytes=[IO.File]::ReadAllBytes($icon)
Check ($iconBytes.Length -gt 64 -and $iconBytes[0] -eq 0 -and $iconBytes[1] -eq 0 -and $iconBytes[2] -eq 1 -and $iconBytes[3] -eq 0) 'Icon file has a valid ICO header'
$iconCount=[BitConverter]::ToUInt16($iconBytes,4)
Check ($iconCount -eq 4) 'Icon has four sizes'
for($entry=0;$entry -lt $iconCount;$entry++){
 $at=6+16*$entry
 $bytes=[BitConverter]::ToUInt32($iconBytes,$at+8)
 $start=[BitConverter]::ToUInt32($iconBytes,$at+12)
 Check ($bytes -gt 0 -and ([long]$start+[long]$bytes) -le $iconBytes.Length) "Icon entry $entry fits in the file"
}
$shell=New-Object -ComObject WScript.Shell
try{
 $guiLink=$shell.CreateShortcut($guiShortcut)
 Check ($guiLink.TargetPath -and (Test-Path -LiteralPath $guiLink.TargetPath)) 'GUI shortcut target exists'
 Check ($guiLink.IconLocation -like '*RDNA2.ico*') 'GUI shortcut uses the generated icon'
 Check ($guiLink.Arguments -match 'Start-RDNA2-Gui') 'GUI shortcut runs the hidden entry point'
 $mstyLink=$shell.CreateShortcut($mstyShortcut)
 Check ($mstyLink.TargetPath -eq (Join-Path $root 'Setup-Msty.cmd')) 'Msty shortcut targets Setup-Msty.cmd'
 Check ($mstyLink.IconLocation -like '*RDNA2.ico*') 'Msty shortcut uses the generated icon'
 $hudLink=$shell.CreateShortcut($hudShortcut)
 Check ($hudLink.TargetPath -and (Test-Path -LiteralPath $hudLink.TargetPath)) 'Argus HUD shortcut target exists'
 Check ($hudLink.Arguments -match 'RDNA2\.Hud\.ps1' -and $hudLink.Arguments -match '-STA' -and $hudLink.Arguments -match 'Hidden') 'Argus HUD shortcut runs RDNA2.Hud.ps1 hidden in STA'
 Check ($hudLink.IconLocation -like '*RDNA2.ico*') 'Argus HUD shortcut uses the generated icon'
}finally{[void][Runtime.InteropServices.Marshal]::ReleaseComObject($shell)}
& $hostExe -NoLogo -NoProfile -ExecutionPolicy Bypass -File $shortcutsPath -Desktop $desktop -IconPath $icon|Out-Null
Check ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $guiShortcut)) 'Shortcut creator is idempotent'
$realDesktop=[Environment]::GetFolderPath('Desktop')
Check ([IO.Path]::GetFullPath($desktop) -ne [IO.Path]::GetFullPath($realDesktop)) 'Shortcuts were created outside the real desktop'

$result=@{pass=$true;assertions=$script:checks;gui_selftest=[bool]$selfTestResult.pass;selftest_host=[string]$selfTestResult.host;selftest_version=[string]$selfTestResult.ps_version;fake_process_started=$true;server_or_model_started=$false;GPU_calls=$false;fixture_scope='headless WinForms form, fake child process, temporary desktop shortcuts';work_directory=$work}
$result|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $work 'gui-tests.json') -Encoding UTF8;$result|ConvertTo-Json
