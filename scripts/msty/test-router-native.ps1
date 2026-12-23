# SPDX-License-Identifier: MIT
param([Parameter(Mandatory=$true)][string]$ServerExe,[Parameter(Mandatory=$true)][string]$FixtureDirectory)
$ErrorActionPreference='Stop'
$fixture=[IO.Path]::GetFullPath($FixtureDirectory)
if(!$fixture.StartsWith('D:\',[StringComparison]::OrdinalIgnoreCase)){throw 'Fixture must be on D:.'}
$ini=Join-Path $fixture 'router.ini'
if(!(Test-Path -LiteralPath $ini)){throw 'Run test-router-catalog first.'}
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\packaging\windows'))
. (Join-Path $root 'RDNA2.Router.ps1')
$port=Get-Rdna2FreePort 18561
$cache=Join-Path $fixture 'hf-cache';[void][IO.Directory]::CreateDirectory($cache)
$env:LLAMA_CACHE=$cache;$env:TEMP=$fixture;$env:TMP=$fixture
$env:LLAMA_MEMORY_ARCHIVE_DIR=Join-Path $fixture 'archive'
$env:LLAMA_RUNTIME_WORKSPACE=Join-Path $fixture 'workspace'
$env:MSTY_AUTO_SSD_CACHE_POLICY=Join-Path $fixture 'auto-ssd-policy.json'
foreach($key in @([Environment]::GetEnvironmentVariables('Process').Keys)){if([string]$key -like 'LLAMA_ARG_*'){[Environment]::SetEnvironmentVariable([string]$key,$null,'Process')}}
$process=$null
try {
 $webRoot=Join-Path (Split-Path -Parent (Split-Path -Parent $ServerExe)) 'webui'
 $argsList=@('--host','127.0.0.1','--port',[string]$port,'--models-preset',$ini,'--models-max','1','--no-models-autoload','--jinja','--webui','--path',$webRoot,'--tools','all','--runtime-extended-tools')
 $process=Start-Process -FilePath $ServerExe -ArgumentList (($argsList|ForEach-Object{ConvertTo-Rdna2Argument $_}) -join ' ') -WorkingDirectory $fixture -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $fixture 'native.stdout.log') -RedirectStandardError (Join-Path $fixture 'native.stderr.log')
 $watch=[Diagnostics.Stopwatch]::StartNew();$status=$null
 while(!$process.HasExited -and $watch.Elapsed.TotalSeconds -lt 45){
  try{$status=Invoke-RestMethod "http://127.0.0.1:$port/rdna2/status" -TimeoutSec 2;break}catch{}
  Start-Sleep -Milliseconds 250;$process.Refresh()
 }
 if(!$status -or $status.features -notcontains 'model-selection'){throw 'Native router did not report model selection.'}
 $models=Invoke-RestMethod "http://127.0.0.1:$port/models" -TimeoutSec 5
 if(@($models.data).Count -ne 36){throw ('Expected 36 entries, found '+@($models.data).Count)}
 foreach($model in $models.data){
  if($model.status.value -ne 'unloaded'){throw ('Unexpected model state: '+$model.id)}
  if($model.status.preset -notmatch 'spec-type\s*=\s*sssd' -or $model.status.preset -notmatch 'cache-type-k\s*=\s*q8_0'){throw ('Preset missing: '+$model.id)}
 }
 @{passed=$true;models=@($models.data).Count;nativeParser=$true;modelLoads=0;status=$status.implementation}|ConvertTo-Json
}finally{if($process){if(!$process.HasExited){$process.Kill();$process.WaitForExit()};$process.Dispose()}}