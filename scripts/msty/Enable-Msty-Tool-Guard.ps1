param([string]$AppPath, [string]$DataDirectory, [string]$PythonPath)
$ErrorActionPreference = 'Stop'
try {
    if (@(Get-Process -Name MstyStudio -ErrorAction SilentlyContinue).Count) { throw 'Close Msty Studio completely and rerun. No process was stopped.' }
    $candidates = @()
    if ($AppPath) { $candidates += $AppPath }
    foreach ($key in @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*')) {
        foreach ($item in @(Get-ItemProperty -Path $key -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -match '^Msty\s*Studio' })) {
            if ($item.InstallLocation) { $candidates += Join-Path $item.InstallLocation 'MstyStudio.exe' }
            if ($item.DisplayIcon) { $candidates += ($item.DisplayIcon -replace ',\d+$', '').Trim('"') }
        }
    }
    foreach ($folder in @((Join-Path $env:LOCALAPPDATA 'Programs\MstyStudio'), (Join-Path $env:LOCALAPPDATA 'MstyStudio'), (Join-Path $env:ProgramFiles 'MstyStudio'), (Join-Path $env:ProgramFiles 'Msty Studio'))) { $candidates += Join-Path $folder 'MstyStudio.exe' }
    $exe = $candidates | Where-Object { (Test-Path -LiteralPath $_ -PathType Leaf) -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $_) 'resources\app.asar')) } | Select-Object -First 1
    if (-not $exe) {
        Add-Type -AssemblyName System.Windows.Forms
        $picker = New-Object System.Windows.Forms.OpenFileDialog
        $picker.Title = 'Select your installed MstyStudio.exe'
        $picker.Filter = 'Msty Studio executable|MstyStudio.exe|Executable|*.exe'
        if ($picker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { throw 'No app selected; nothing changed.' }
        $exe = $picker.FileName
    }
    # Keep optional helper data beside the extracted package, independent of
    # installation drive letters and protected app installation folders.
    # Explicit -DataDirectory always takes precedence.
    if (-not $DataDirectory) { $DataDirectory = Join-Path ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))) 'user-data\tool-guard' }
    $DataDirectory = [IO.Path]::GetFullPath($DataDirectory)
    $tmp = Join-Path $DataDirectory 'tmp'
    New-Item -ItemType Directory -Path $DataDirectory, $tmp -Force | Out-Null
    $previousTemp = $env:TEMP; $previousTmp = $env:TMP; $previousRunAsNode = $env:ELECTRON_RUN_AS_NODE; $previousBytecode = $env:PYTHONDONTWRITEBYTECODE
    try {
        $env:TEMP = $tmp; $env:TMP = $tmp; $env:PYTHONDONTWRITEBYTECODE = '1'
        if (-not $PythonPath) {
            $python = Get-Command python.exe -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($python) { $PythonPath = $python.Source }
            else {
                $py = Get-Command py.exe -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($py) { $PythonPath = (& $py.Source -3 -c 'import sys;print(sys.executable)' | Select-Object -Last 1) }
            }
        }
        if (-not $PythonPath) { throw 'Python 3.10 or newer is required for the host tool guard. Install Python, then rerun.' }
        & $PythonPath -B -c 'import sys;assert sys.version_info >= (3,10), "Python 3.10 or newer required"'
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.10 or newer is required.' }
        $guardSource = Join-Path (Split-Path -Parent $PSScriptRoot) 'agent-tools\tool_guard.py'
        $requirementsSource = Join-Path (Split-Path -Parent $PSScriptRoot) 'agent-tools\requirements.txt'
        if (-not (Test-Path -LiteralPath $guardSource) -or -not (Test-Path -LiteralPath $requirementsSource)) { throw 'Extract the complete package: scripts\agent-tools\tool_guard.py and requirements.txt are required.' }
        $venv = Join-Path $DataDirectory 'venv'
        $venvPython = Join-Path $venv 'Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $venvPython)) {
            & $PythonPath -B -m venv $venv
            if ($LASTEXITCODE -ne 0) { throw 'Could not create the private tool guard Python environment.' }
        }
        & $venvPython -B -m pip --cache-dir (Join-Path $DataDirectory 'pip-cache') install --only-binary=:all: --disable-pip-version-check --requirement $requirementsSource
        if ($LASTEXITCODE -ne 0) { throw 'Could not install tool guard dependencies; app unchanged.' }
        $bridge = Join-Path $DataDirectory 'tool-guard-bridge.cjs'
        $guardScript = Join-Path $DataDirectory 'tool_guard.py'
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'tool-guard-bridge.cjs') -Destination $bridge -Force
        Copy-Item -LiteralPath $guardSource -Destination $guardScript -Force
        @{ python = $venvPython; guardScript = $guardScript; stateDirectory = (Join-Path $DataDirectory 'state'); namespace = 'msty-native-tools-v3'; stallLessonRepeats = 2; maxStalledRepeats = 4; requireConversationBranchTurnIdentity = $true } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $DataDirectory 'tool-guard-config.json') -Encoding UTF8
        $node = Get-Command node.exe -ErrorAction SilentlyContinue | Select-Object -First 1
        $runtime = if ($node) { $node.Source } else { $exe }
        if (-not $node) { $env:ELECTRON_RUN_AS_NODE = '1' }
        & $runtime (Join-Path $PSScriptRoot 'patch-tool-guard.cjs') --app-exe $exe --bridge $bridge
        if ($LASTEXITCODE -ne 0) { throw 'Tool guard setup did not complete. Review the error above. Builds disabling Electron Node mode require Node.js.' }
    } finally { $env:TEMP = $previousTemp; $env:TMP = $previousTmp; $env:ELECTRON_RUN_AS_NODE = $previousRunAsNode; $env:PYTHONDONTWRITEBYTECODE = $previousBytecode }
    Write-Host "Native MCP tool guard installed. Durable state: $DataDirectory\state"
    Write-Host 'Start Msty normally when ready. No app was launched. Tool names and schemas stay unchanged; the PowerShell description receives a stateless-call usage hint.'
} catch { Write-Error $_; exit 1 }
