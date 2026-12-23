# SPDX-License-Identifier: MIT
param([string]$Preset,[switch]$NoBrowser,[switch]$ConsolePicker,[switch]$ListPresets,[switch]$ValidateOnly,[switch]$DryRun,[string]$ConfigFile,[switch]$Lan,[string]$BindAddress='127.0.0.1',[string]$ApiKey,[switch]$AllowNoKey,[switch]$NoTools,[switch]$NoHud)
if($Lan){if($PSBoundParameters.ContainsKey('BindAddress')){throw 'Use either -Lan or -BindAddress, not both.'};$BindAddress='0.0.0.0'}
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'RDNA2.Launcher.ps1')
$packageBuild=Test-Rdna2PackageRuntime $PSScriptRoot
if($packageBuild.verified){Write-Host ("Release runtime verified: {0} ({1})" -f $packageBuild.release,$packageBuild.release_commit.Substring(0,12))}
$self=[Diagnostics.Process]::GetCurrentProcess();$self.ProcessorAffinity=[IntPtr]255;$self.PriorityClass='BelowNormal';$self.Dispose()
if($ListPresets){$listSettings=New-Rdna2Settings;if($ConfigFile -and (Test-Path -LiteralPath $ConfigFile -PathType Leaf)){$listSettings=Read-Rdna2Settings $ConfigFile};$listed=@(Get-Rdna2PresetList $PSScriptRoot $listSettings);for($i=0;$i -lt $listed.Count;$i++){Write-Output "[$($i+1)] $(Get-Rdna2DisplayName $listed[$i]) | $($listed[$i].model_id)"};exit 0}
if(!$ConfigFile){$ConfigFile=Join-Path (Get-Rdna2DataDirectory $PSScriptRoot) 'settings.json'}
$settings=Read-Rdna2Settings $ConfigFile
$mutexName='Local\RDNA2Portable-'+([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($PSScriptRoot.ToLowerInvariant()))).Replace('-','').Substring(0,24))
$mutex=New-Object Threading.Mutex($false,$mutexName);$held=$false
try{
 try{$held=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$held=$true}
 if(!$held){Write-Host 'This package is already running. Use its open launcher window to select or stop a model.';exit 0}
 while($true){
  $presets=@(Get-Rdna2PresetList $PSScriptRoot $settings);$customChoice=$false
  if(!$Preset){Write-Host "`nRDNA2 16 GB Windows runtime - $($presets.Count) configured Q8_0 model presets";Write-Host 'Automatic SSD caching is enabled. Model weights and any required projectors stay in your model folders.';for($i=0;$i -lt $presets.Count;$i++){Write-Host "[$($i+1)] $(Get-Rdna2DisplayName $presets[$i])"};Write-Host '[C] Add a custom model from any GGUF file (saved for later runs)';Write-Host '[M] Optional Msty setup: chat identity + tool guard + model auto-load (Python 3.10+ for tool guard)';Write-Host '[Q] Quit';$choice=Read-Host 'Select a preset';if($choice -eq 'q'){break};if($choice -eq 'm'){$setup=Join-Path $PSScriptRoot 'scripts\msty\Setup-Msty.ps1';if(!(Test-Path -LiteralPath $setup)){$setup=Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'scripts\msty\Setup-Msty.ps1'};if(!(Test-Path -LiteralPath $setup)){Write-Host 'Extract the complete package to use optional Msty setup.'}else{& powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File $setup};continue};if($choice -eq 'c'){$selected=Select-Rdna2CustomPreset $PSScriptRoot $settings $ConfigFile -ConsoleOnly:$ConsolePicker;$customChoice=$true;$presets=@(Get-Rdna2PresetList $PSScriptRoot $settings);$choice=$selected.model_id}}else{$choice=$Preset}
  if(!$customChoice){$number=0;$selected=$null
   if([int]::TryParse($choice,[ref]$number) -and $number -gt 0 -and $number -le $presets.Count){$selected=$presets[$number-1]}else{$selected=$presets|Where-Object{$_.model_id -eq $choice -or [string](Get-Rdna2CacheValue $_ 'alias' '') -eq $choice}|Select-Object -First 1}
  }
  if(!$selected){if($Preset){throw 'Unknown preset. Use -ListPresets to see valid names.'};Write-Host "Choose a number from 1 to $($presets.Count), C for a custom model, or Q to quit.";continue}
  try{
   if($ValidateOnly -or $DryRun){if(!$settings.models.ContainsKey($selected.model_id)){throw 'This preset has no saved paths yet. Run the launcher normally to choose its files.'};$paths=$settings.models[$selected.model_id];Test-Rdna2ModelPaths $selected $paths|Out-Null;Test-Rdna2Limits $settings.limits|Out-Null}
   else{$paths=Set-Rdna2ModelPaths $selected $settings -ConsoleOnly:$ConsolePicker;$settings.lastPreset=$selected.model_id;Write-Rdna2Settings $ConfigFile $settings}
   if($ValidateOnly){Write-Output "Configuration valid: $($selected.model_id); $($selected.ini.c) context; q8_0/q8_0 KV; temperature 0.4; 8 threads; 32768 maximum output; automatic SSD enabled at launch";break}
   if($DryRun){$data=Get-Rdna2DataDirectory $PSScriptRoot;$argumentsList=New-Rdna2Arguments $selected $paths ([int]$settings.Port) (Join-Path $data 'webui') (Join-Path $data 'ui-config.json') $data $BindAddress $ApiKey -AllowNoKey:$AllowNoKey -NoTools:$NoTools;[pscustomobject]@{Executable=(Join-Path $PSScriptRoot 'bin\llama-server.exe');WorkingDirectory=(Join-Path $PSScriptRoot 'bin');Arguments=$argumentsList;AutomaticSSD=$true;CachePolicyGeneratedAtLaunch=$true}|ConvertTo-Json -Depth 5;break}
   Start-Rdna2Runtime $PSScriptRoot $selected $paths $settings -NoBrowser:$NoBrowser -BindAddress $BindAddress -ApiKey $ApiKey -AllowNoKey:$AllowNoKey -NoTools:$NoTools -NoHud:$NoHud
  }catch{if($Preset){throw};Write-Host "`n$($_.Exception.Message)" -ForegroundColor Yellow;Write-Host 'Files were not downloaded and context/quantization was not silently changed.'}
  if($Preset){break}
 }
}catch{Write-Host $_.Exception.Message -ForegroundColor Red;exit 1}finally{if($held){$mutex.ReleaseMutex()};$mutex.Dispose()}
