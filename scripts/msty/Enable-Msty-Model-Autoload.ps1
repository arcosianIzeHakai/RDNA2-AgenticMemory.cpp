param([Parameter(Mandatory=$true)][string]$AppPath)
$ErrorActionPreference = 'Stop'
try {
    $exe = [IO.Path]::GetFullPath($AppPath)
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'MstyStudio.exe was not found.' }
    $running = @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -eq $exe })
    if ($running.Count) { throw 'Close Msty Studio completely, then rerun setup. No process was stopped.' }
    $node = Get-Command node.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    $runtime = if ($node) { $node.Source } else { $exe }
    $priorRunAsNode = $env:ELECTRON_RUN_AS_NODE
    try {
        if (-not $node) { $env:ELECTRON_RUN_AS_NODE = '1' }
        & $runtime (Join-Path $PSScriptRoot 'patch-model-selection-autoload.cjs') --app-exe $exe
        if ($LASTEXITCODE -ne 0) { throw 'Model auto-load setup did not complete. If this Msty build disables Electron Node mode, install Node.js and rerun.' }
    } finally { $env:ELECTRON_RUN_AS_NODE = $priorRunAsNode }
    Write-Host 'Managed local model auto-load setup completed.'
} catch { Write-Error $_; exit 1 }
