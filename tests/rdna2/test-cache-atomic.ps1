param([Parameter(Mandatory=$true)][string]$WorkDirectory)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '..\..\packaging\windows\RDNA2.Cache.ps1')
$null=New-Item -ItemType Directory -Force -Path $WorkDirectory
$path=Join-Path $WorkDirectory ('policy-'+[Guid]::NewGuid().ToString('N')+'.json')
$checks=0
function Assert-Atomic([bool]$Condition,[string]$Message) {
 if(!$Condition){throw $Message}
 $script:checks++
}
try {
 Write-Rdna2CacheAtomic $path '{"generation":1}'
 Assert-Atomic (([IO.File]::ReadAllText($path)|ConvertFrom-Json).generation -eq 1) 'Initial policy creation failed.'
 Write-Rdna2CacheAtomic $path '{"generation":2,"marker":"complete update"}'
 $updated=[IO.File]::ReadAllText($path)|ConvertFrom-Json
 Assert-Atomic ($updated.generation -eq 2) 'Existing policy was not replaced.'
 Assert-Atomic ($updated.marker -eq 'complete update') 'Replacement content was partial.'
 Assert-Atomic (@(Get-ChildItem -LiteralPath $WorkDirectory -Filter ([IO.Path]::GetFileName($path)+'.*.tmp')).Count -eq 0) 'Atomic-write temporary file leaked.'
 Write-Output ($checks.ToString()+' atomic policy checks passed on PowerShell '+$PSVersionTable.PSVersion.ToString())
} finally {
 if(Test-Path -LiteralPath $path -PathType Leaf){Remove-Item -LiteralPath $path}
}
