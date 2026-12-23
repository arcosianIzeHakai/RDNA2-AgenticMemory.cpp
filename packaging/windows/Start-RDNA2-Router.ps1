# SPDX-License-Identifier: MIT
param([switch]$NoHud)
$ErrorActionPreference='Stop'
$mutex=$null;$owned=$false
try {
 . (Join-Path $PSScriptRoot 'RDNA2.Router.ps1')
 $root=[IO.Path]::GetFullPath($PSScriptRoot)
 $sha=[Security.Cryptography.SHA256]::Create()
 try{$id=([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToLowerInvariant())))).Replace('-','').Substring(0,24)}finally{$sha.Dispose()}
 $mutex=New-Object Threading.Mutex($false,('Local\RDNA2Portable-'+$id))
 try{$owned=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owned=$true}
 if(!$owned){throw 'Another launcher is running for this package. Close it before starting the router.'}
 Start-Rdna2Router $root -NoHud:$NoHud
}catch{Write-Host $_.Exception.Message -ForegroundColor Red;exit 1}
finally{if($owned){$mutex.ReleaseMutex()};if($mutex){$mutex.Dispose()}}
