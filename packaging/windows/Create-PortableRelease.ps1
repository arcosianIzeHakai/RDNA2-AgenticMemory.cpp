# SPDX-License-Identifier: MIT
[CmdletBinding(DefaultParameterSetName='Build')]
param(
    [Parameter(Mandatory=$true,ParameterSetName='Build')][string]$BuildDirectory,
    [Parameter(Mandatory=$true)][string]$SdkDirectory,
    [Parameter(Mandatory=$true,ParameterSetName='Build')][string]$NoticePackage,
    [Parameter(Mandatory=$true,ParameterSetName='Build', HelpMessage='Path to the actual final build receipt, including every native artifact and the isolated tool worker hashes and byte lengths.')][string]$BaselineManifest,
    [Parameter(Mandatory=$true,ParameterSetName='Refresh')][string]$PreparedPackage,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [Parameter(Mandatory=$true,ParameterSetName='Build')][string]$SourceCommit,
    [string]$ReleaseId = 'v0.2.4-HIP-Runtime',
    [string]$GateReceipt,
    [string]$PythonExe = 'python'
)
$ErrorActionPreference = 'Stop'
if ($PSCmdlet.ParameterSetName -eq 'Refresh') {
    & $PythonExe -B (Join-Path $PSScriptRoot 'prepare_reviewed_release.py') --input $PreparedPackage --output $OutputDirectory --sdk $SdkDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Clean release preparation failed; partial output retained for diagnosis.' }
    return
}
if ($SourceCommit -notmatch '^[a-fA-F0-9]{40}$') { throw 'SourceCommit must be a full packaging commit SHA.' }
$version=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'version.json') -Raw|ConvertFrom-Json
if ($ReleaseId -ne $version.release) { throw ('This recipe is for '+$version.release+'.') }
$arguments = @('-B', (Join-Path $PSScriptRoot 'create_portable_release.py'),
    '--build', $BuildDirectory, '--sdk', $SdkDirectory, '--notice-package', $NoticePackage,
    '--baseline-manifest', $BaselineManifest, '--output', $OutputDirectory,
    '--source-commit', $SourceCommit, '--release', $ReleaseId)
if ($GateReceipt) { $arguments += @('--gate-receipt', $GateReceipt) }
& $PythonExe @arguments
if ($LASTEXITCODE -ne 0) { throw 'Portable preparation failed; partial task output retained for review.' }
