# SPDX-License-Identifier: MIT
# Shared router for Msty. Normal single-model launches remain independent.
. (Join-Path $PSScriptRoot 'RDNA2.Launcher.ps1')

function Write-Rdna2RouterIni([string]$Path,[string]$Text) {
 $temp=$Path+'.'+[Guid]::NewGuid().ToString('N')+'.tmp'
 try {
  [IO.File]::WriteAllBytes($temp,([Text.UTF8Encoding]::new($false)).GetBytes($Text))
  if([IO.File]::Exists($Path)){[IO.File]::Replace($temp,$Path,[System.Management.Automation.Language.NullString]::Value)}else{[IO.File]::Move($temp,$Path)}
 }finally{if([IO.File]::Exists($temp)){[IO.File]::Delete($temp)}}
}
function New-Rdna2RouterCatalog([string]$Root,$Settings,[string]$DataDirectory,[string[]]$SearchRoots=@()) {
 $rows=@(Get-Rdna2PresetList $Root $Settings $DataDirectory)
 $sections=New-Object Collections.Generic.List[string];$ids=New-Object Collections.Generic.List[string];$skipped=New-Object Collections.Generic.List[string]
 $aliases=@{c='ctx-size';b='batch-size';ub='ubatch-size';np='parallel';temp='temp'}
 foreach($preset in $rows){
  $id=[string]$preset.model_id
  if($id -match '[\r\n\[\]#;]' -or [string]::IsNullOrWhiteSpace($id)){throw 'Invalid router model ID.'}
  $paths=@{model='';projector='';template='';ple='';draft=''}
  if($Settings.models.ContainsKey($id)){foreach($key in @($paths.Keys)){if($Settings.models[$id].ContainsKey($key)){$paths[$key]=[string]$Settings.models[$id][$key]}}}
  if(!$paths.model){$storePaths=Get-Rdna2StoreCustomPresetPaths $DataDirectory $id;if($null -ne $storePaths){foreach($key in @($paths.Keys)){if($storePaths.ContainsKey($key)){$paths[$key]=[string]$storePaths[$key]}}}}
  $needed=@{model=$id}
  if(Test-Rdna2PresetValue $preset.ini 'mmproj'){$needed.projector=[IO.Path]::GetFileName(([string]$preset.ini.mmproj).Replace('/','\'))}
  if(Test-Rdna2PresetValue $preset.ini 'ple'){$needed.ple=([string]$preset.ini.ple).Substring(13)}
  if(Test-Rdna2PresetValue $preset.ini 'chat-template-file'){$needed.template='glm4-openai-tools.jinja'}
  if(Test-Rdna2PresetValue $preset.ini 'spec-draft-model'){$needed.draft=[IO.Path]::GetFileName(([string]$preset.ini.'spec-draft-model').Replace('/','\'))}
  foreach($key in $needed.Keys){
   if($paths[$key] -and (Test-Path -LiteralPath $paths[$key] -PathType Leaf)){continue}
   $paths[$key]=''
   foreach($dir in $SearchRoots){
    if(!$dir){continue}
    $candidate=Join-Path $dir $needed[$key]
    if(Test-Path -LiteralPath $candidate -PathType Leaf){$paths[$key]=[IO.Path]::GetFullPath($candidate);break}
   }
  }
  try {
   Test-Rdna2ModelPaths $preset $paths|Out-Null
   if([bool](Get-Rdna2CacheValue $preset 'preserve_historical_reasoning' $false)){$paths.template=New-Rdna2ReasoningTemplate -Root $Root -Preset $preset -Paths $paths -DataDirectory $DataDirectory}
   $lines=New-Object Collections.Generic.List[string];$lines.Add('['+$id+']')
   foreach($property in $preset.ini.PSObject.Properties){
    $key=$property.Name;$value=[string]$property.Value
    if($key -eq 'model'){$value=$paths.model}
    elseif($key -eq 'mmproj'){$value=$paths.projector}
    elseif($key -eq 'chat-template-file'){$value=$paths.template}
    elseif($key -eq 'ple'){$value=$paths.ple}
    elseif($key -eq 'spec-draft-model'){$value=$paths.draft}
    if($aliases.ContainsKey($key)){$key=$aliases[$key]}
    if($value -match '[\r\n#;]' -or $key -notmatch '^[a-zA-Z_][a-zA-Z0-9_.-]*$'){throw 'Unsupported INI value or key.'}
    $lines.Add($key+' = '+$value.Replace('\','/'))
   }
   if(!(Test-Rdna2PresetValue $preset.ini 'spec-type')){$lines.Add('spec-type = none')}
   if($paths.template -and !(Test-Rdna2PresetValue $preset.ini 'chat-template-file')){
    if($paths.template -match '[\r\n#;]'){throw 'Unsupported template path.'}
    $lines.Add('chat-template-file = '+$paths.template.Replace('\','/'))
   }
   $presetAlias=[string](Get-Rdna2CacheValue $preset 'alias' '')
   if($presetAlias -and $presetAlias -cne $id){$lines.Add('alias = '+$presetAlias)}
   $sections.Add(($lines -join "`n"));$ids.Add($id)
  }catch{$skipped.Add($id+': '+$_.Exception.Message)}
 }
 return [pscustomobject]@{Text=($sections -join "`n`n")+"`n";ModelIds=@($ids.ToArray());Skipped=@($skipped.ToArray())}
}
function Start-Rdna2Router([string]$Root,[switch]$NoHud) {
 $data=Get-Rdna2DataDirectory $Root
 # Read settings without invoking the migration writer.
 $settingsFile=Join-Path $data 'settings.json'
 $settings=if(Test-Path -LiteralPath $settingsFile){ConvertTo-Rdna2Hashtable (Get-Content -LiteralPath $settingsFile -Raw|ConvertFrom-Json)}else{New-Rdna2Settings}
 if($settings.schema -ne 2){throw 'Open the normal launcher to migrate settings before starting the router.'}
 if(!($settings.models -is [Collections.IDictionary]) -or [string]$settings.GpuIndex -notmatch '^\d{1,2}$' -or [int]$settings.Port -lt 1024 -or [int]$settings.Port -gt 65535){throw 'Invalid saved model paths, GPU index, or port.'}
 Test-Rdna2Limits $settings.limits|Out-Null
 $roots=@($env:LLAMA_RUNTIME_MODELS_DIR,'D:\models')|Where-Object {$_}
 $catalog=New-Rdna2RouterCatalog $Root $settings $data $roots
 foreach($skip in $catalog.Skipped){Write-Host ('Unavailable: '+$skip)}
 if(!$catalog.ModelIds.Count){throw 'No complete local model presets are available. Register models in the normal launcher or set LLAMA_RUNTIME_MODELS_DIR.'}
 $ini=Join-Path $data 'router-models.ini'
 Write-Rdna2RouterIni $ini $catalog.Text
 $cache=New-Rdna2RouterCachePolicy -Root $Root -DataDirectory $data -ModelIds $catalog.ModelIds
 if(!$cache.Enabled){throw ('Router SSD policy setup failed: '+$cache.Reason)}
 $exe=Join-Path $Root 'bin\llama-server.exe'
 Test-Rdna2PackageRuntime $Root|Out-Null
 if(!(Test-Path -LiteralPath $exe -PathType Leaf)){throw 'Packaged runtime missing.'}
 $archive=Get-Rdna2MemoryArchiveDirectory $data
 [void][IO.Directory]::CreateDirectory($archive)
 $tmp=Join-Path $data 'tmp';[void][IO.Directory]::CreateDirectory($tmp)
 $workspace=Get-Rdna2WorkspaceDirectory $data
 $port=Get-Rdna2FreePort ([int]$settings.Port)
 $envConfig=Get-Content -LiteralPath (Join-Path $Root 'config\runtime-env.json') -Raw|ConvertFrom-Json
 $changes=@{}
 foreach($key in [Environment]::GetEnvironmentVariables('Process').Keys){if([string]$key -like 'LLAMA_ARG_*'){$changes[[string]$key]=$null}}
 foreach($p in $envConfig.environment.PSObject.Properties){$changes[$p.Name]=[string]$p.Value}
 $changes.HIP_VISIBLE_DEVICES=[string]$settings.GpuIndex;$changes.HSA_OVERRIDE_GFX_VERSION=$null
 $changes.PATH=(Join-Path $Root 'bin')+';'+$env:PATH
 $changes.TEMP=$tmp;$changes.TMP=$tmp;$changes.LLAMA_MEMORY_ARCHIVE_DIR=$archive;$changes.LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES='0';$changes.LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES='0';$changes.LLAMA_MEDIA_CACHE_LIMIT_BYTES='0';$changes.LLAMA_STORAGE_DISK_FLOOR_BYTES='0';$changes.LLAMA_RUNTIME_WORKSPACE=$workspace
 $changes.LLAMA_CACHE=Join-Path $data 'router-hf-cache'
 $changes.MSTY_AUTO_SSD_CACHE_POLICY=$cache.PolicyPath;$changes.MSTY_AUTO_SSD_CACHE_DISABLED=$null
 if(!('RDNA2Portable.OwnedJob' -as [type])){Add-Type -Path (Join-Path $Root 'RDNA2.Job.cs')}
 $free=New-Object Diagnostics.PerformanceCounter('Memory','Available MBytes','',$true)
 $commit=New-Object Diagnostics.PerformanceCounter('Memory','Committed Bytes','',$true)
 $limit=New-Object Diagnostics.PerformanceCounter('Memory','Commit Limit','',$true)
 $job=$null;$process=$null;$hudProcess=$null;$saved=@{}
 try{
  $gpu=New-Object Diagnostics.PerformanceCounterCategory('GPU Process Memory');$null=$gpu.GetInstanceNames()
  $reason=Test-Rdna2Budget ([double]$free.NextValue()) 0 $settings.limits
  if($reason){throw $reason}
  foreach($key in $changes.Keys){$saved[$key]=[Environment]::GetEnvironmentVariable($key,'Process');[Environment]::SetEnvironmentVariable($key,$changes[$key],'Process')}
  $job=New-Object RDNA2Portable.OwnedJob([uint64]255)
  $webRoot=Join-Path $Root 'webui'
  if(!(Test-Path -LiteralPath (Join-Path $webRoot 'index.html') -PathType Leaf)){throw 'Packaged web UI is missing.'}
  $logs=Join-Path $data 'logs';[void][IO.Directory]::CreateDirectory($logs)
  $stamp=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
  $routerOut=Join-Path $logs "$stamp-router.stdout.log"
  $routerErr=Join-Path $logs "$stamp-router.stderr.log"
  $argsList=@('--host','127.0.0.1','--port',[string]$port,'--models-preset',$ini,'--models-max','1','--models-autoload','--jinja','--webui','--path',$webRoot,'--tools','all')
  $process=Start-Process -FilePath $exe -ArgumentList (($argsList|ForEach-Object{ConvertTo-Rdna2Argument $_}) -join ' ') -WorkingDirectory (Join-Path $Root 'bin') -WindowStyle Hidden -PassThru -RedirectStandardOutput $routerOut -RedirectStandardError $routerErr
  try{$null=$process.Handle;$process.ProcessorAffinity=[IntPtr]255;$process.PriorityClass='BelowNormal';$job.Assign($process.Handle)}catch{if(!$process.HasExited){$process.Kill()};throw}
  $ready=$false
  $startup=[Diagnostics.Stopwatch]::StartNew()
  while(!$process.HasExited -and $startup.Elapsed.TotalSeconds -lt 60){
   try{
    $status=Invoke-RestMethod -Uri "http://127.0.0.1:$port/rdna2/status" -TimeoutSec 2
    if($status.implementation -eq 'rdna2-managed-runtime' -and $status.schema -eq 1 -and $status.features -contains 'model-selection'){$ready=$true;break}
   }catch{}
   Start-Sleep -Milliseconds 250;$process.Refresh()
  }
  if(!$ready){throw "The managed router did not become ready. Check router logs: $routerErr"}
  $hudProcess=Start-Rdna2Hud -Root $Root -ServerUrl "http://127.0.0.1:$port/" -DataDirectory $data -ParentProcessId $PID -Hidden:$NoHud
  Write-Host "Shared router: http://127.0.0.1:$port/v1"
  Write-Host "Router logs: $routerOut | $routerErr"
  Write-Host 'Configure this URL in the Msty local llama.cpp provider. Press S to stop this router.'
  while(!$process.HasExited){
   $ids=@($job.ProcessIds());$resident=0.0
   foreach($pidValue in $ids){$owned=$null;try{$owned=[Diagnostics.Process]::GetProcessById($pidValue);$resident+=$owned.WorkingSet64/1MB}catch{}finally{if($owned){$owned.Dispose()}}}
   $me=[Diagnostics.Process]::GetCurrentProcess();$resident+=$me.WorkingSet64/1MB;$me.Dispose()
   $gpuMiB=Get-Rdna2GpuSystemMiB $ids $gpu
   $headroom=([double]$limit.NextValue()-[double]$commit.NextValue())/1MB
   $reason=Test-Rdna2Budget ([double]$free.NextValue()) ($resident+$gpuMiB) $settings.limits $headroom
   if($reason){Write-Host ($reason+'. Stopping this router job.');break}
   try{if([Console]::KeyAvailable -and [Console]::ReadKey($true).Key -eq 'S'){break}}catch{}
   Start-Sleep -Milliseconds 250;$process.Refresh()
  }
 }finally{
  Stop-Rdna2Hud $hudProcess
  if($job){$job.Dispose()}
  if($process){try{$null=$process.WaitForExit(5000)}catch{};$process.Dispose()}
  foreach($key in $saved.Keys){[Environment]::SetEnvironmentVariable($key,$saved[$key],'Process')}
  $free.Dispose();$commit.Dispose();$limit.Dispose()
 }
}
