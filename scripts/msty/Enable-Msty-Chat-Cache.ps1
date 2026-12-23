param([string]$AppPath)
$ErrorActionPreference = 'Stop'
try {
    $running = @(Get-Process -Name MstyStudio -ErrorAction SilentlyContinue)
    if ($running.Count) { throw 'Close Msty Studio completely, then run this launcher again. No process was stopped.' }
    $candidates = @()
    if ($AppPath) { $candidates += $AppPath }
    foreach ($root in @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*')) {
        foreach ($item in @(Get-ItemProperty -Path $root -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -match '^Msty\s*Studio' })) {
            if ($item.InstallLocation) { $candidates += Join-Path $item.InstallLocation 'MstyStudio.exe' }
            if ($item.DisplayIcon) { $candidates += ($item.DisplayIcon -replace ',\d+$','').Trim('"') }
        }
    }
    foreach ($folder in @((Join-Path $env:LOCALAPPDATA 'Programs\MstyStudio'),(Join-Path $env:LOCALAPPDATA 'MstyStudio'),(Join-Path $env:ProgramFiles 'MstyStudio'),(Join-Path $env:ProgramFiles 'Msty Studio'))) {
        $candidates += Join-Path $folder 'MstyStudio.exe'
    }
    $exe = $candidates | Where-Object { (Test-Path -LiteralPath $_ -PathType Leaf) -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $_) 'resources\app.asar')) } | Select-Object -First 1
    if (-not $exe) {
        Add-Type -AssemblyName System.Windows.Forms
        $picker = New-Object System.Windows.Forms.OpenFileDialog
        $picker.Title = 'Select your installed MstyStudio.exe'
        $picker.Filter = 'Msty Studio executable|MstyStudio.exe|Executable|*.exe'
        if ($picker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { throw 'No app selected; nothing changed.' }
        $exe = $picker.FileName
    }
    $node = Get-Command node.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    $runtime = if ($node) { $node.Source } else { $exe }
    $priorRunAsNode = $env:ELECTRON_RUN_AS_NODE
    try {
        if (-not $node) { $env:ELECTRON_RUN_AS_NODE = '1' }
        & $runtime (Join-Path $PSScriptRoot 'patch-chat-id.cjs') --app-exe $exe
        if ($LASTEXITCODE -ne 0) { throw 'Chat identity setup did not complete. Review the error above. If this app disables Electron Node mode, install Node.js and rerun.' }
    } finally { $env:ELECTRON_RUN_AS_NODE = $priorRunAsNode }
    Write-Host 'Chat identity setup completed. Your model presets and prompt contents were not changed.'
} catch { Write-Error $_; exit 1 }
