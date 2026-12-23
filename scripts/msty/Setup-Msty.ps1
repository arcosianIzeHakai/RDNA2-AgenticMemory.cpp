# SPDX-License-Identifier: MIT
param([string]$AppPath,[string]$DataDirectory,[string]$PythonPath,[switch]$PlanOnly)
$ErrorActionPreference='Stop'
$completed=@()
function Get-Rdna2RuntimeDataDirectory([string]$Root,[switch]$PlanOnly){
    $full=[IO.Path]::GetFullPath($Root);$sha=[Security.Cryptography.SHA256]::Create()
    try{$id=([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($full.ToLowerInvariant())))).Replace('-','').Substring(0,12).ToLowerInvariant()}finally{$sha.Dispose()}
    $candidates=@((Join-Path $full 'user-data'))
    $local=[Environment]::GetFolderPath('LocalApplicationData')
    if($local){$candidates+=Join-Path (Join-Path $local 'RDNA2Runtime') $id}
    $candidates+=Join-Path (Join-Path ([IO.Path]::GetTempPath()) 'RDNA2Runtime') $id
    if($PlanOnly){return [IO.Path]::GetFullPath($candidates[0])}
    foreach($candidate in $candidates){
        try{
            [void][IO.Directory]::CreateDirectory($candidate)
            $probe=Join-Path $candidate ('.msty-setup-probe-'+[Guid]::NewGuid().ToString('N'))
            $stream=New-Object IO.FileStream($probe,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None,1,[IO.FileOptions]::DeleteOnClose)
            $stream.Dispose();return [IO.Path]::GetFullPath($candidate)
        }catch{}
    }
    throw 'No writable runtime data folder is available; Msty and the launcher must use the same persistent archive path.'
}
try {
    if(-not $PlanOnly -and @(Get-Process -Name MstyStudio -ErrorAction SilentlyContinue).Count){throw 'Close Msty Studio completely and run Setup-Msty again. No process was stopped.'}
    if($AppPath){
        $exe=[IO.Path]::GetFullPath($AppPath)
        if(-not (Test-Path -LiteralPath $exe -PathType Leaf) -or -not (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $exe) 'resources\app.asar') -PathType Leaf)){throw 'The selected executable must belong to an installed Msty Studio with resources\app.asar.'}
    }else{
        $candidates=@()
        foreach($key in @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*','HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*')){
            foreach($item in @(Get-ItemProperty -Path $key -ErrorAction SilentlyContinue | Where-Object {$_.DisplayName -match '^Msty\s*Studio'})){
                if($item.InstallLocation){$candidates+=Join-Path $item.InstallLocation 'MstyStudio.exe'}
                if($item.DisplayIcon){$candidates+=($item.DisplayIcon -replace ',\d+$','').Trim('"')}
            }
        }
        foreach($folder in @((Join-Path $env:LOCALAPPDATA 'Programs\MstyStudio'),(Join-Path $env:LOCALAPPDATA 'MstyStudio'),(Join-Path $env:ProgramFiles 'MstyStudio'),(Join-Path $env:ProgramFiles 'Msty Studio'))){$candidates+=Join-Path $folder 'MstyStudio.exe'}
        $exe=$candidates | Where-Object {(Test-Path -LiteralPath $_ -PathType Leaf) -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $_) 'resources\app.asar') -PathType Leaf)} | Select-Object -First 1
        if(-not $exe){
            if($PlanOnly){throw 'Supply -AppPath for a noninteractive plan when no installation is discovered.'}
            Add-Type -AssemblyName System.Windows.Forms
            $picker=New-Object System.Windows.Forms.OpenFileDialog
            try{$picker.Title='Select your installed MstyStudio.exe once';$picker.Filter='Msty Studio executable|MstyStudio.exe|Executable|*.exe';if($picker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK){throw 'No app selected; nothing changed.'};$exe=$picker.FileName}finally{$picker.Dispose()}
            if(-not (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $exe) 'resources\app.asar') -PathType Leaf)){throw 'The selected application has no resources\app.asar; nothing changed.'}
        }
        $exe=[IO.Path]::GetFullPath($exe)
    }
    $packageRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    if(-not $env:APPDATA){throw 'APPDATA is unavailable; Msty runtime-policy location was not written.'}
    
    $runtimeLocatorPath=Join-Path (Join-Path $env:APPDATA 'MstyStudio') 'rdna2-runtime.json'
    if(-not $DataDirectory){
        $choices=@((Join-Path $packageRoot 'user-data\tool-guard'),(Join-Path $env:LOCALAPPDATA 'RDNA2Runtime\tool-guard'))
        if($PlanOnly){$DataDirectory=$choices[0]}else{
            foreach($candidate in $choices){
                try{
                    [void][IO.Directory]::CreateDirectory($candidate)
                    $probe=Join-Path $candidate ('setup-write-probe-'+[Guid]::NewGuid().ToString('N')+'.tmp')
                    $stream=[IO.File]::Open($probe,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
                    $stream.Dispose();[IO.File]::Delete($probe);$DataDirectory=$candidate;break
                }catch{}
            }
            if(-not $DataDirectory){throw 'No writable persistent data location found; rerun with -DataDirectory.'}
        }
    }
    $DataDirectory=[IO.Path]::GetFullPath($DataDirectory)
    $runtimeDataDirectory=Get-Rdna2RuntimeDataDirectory $packageRoot -PlanOnly:$PlanOnly
    $policyPath=[IO.Path]::GetFullPath((Join-Path $runtimeDataDirectory 'auto-ssd-policy.json'))
    $archiveDirectory=[IO.Path]::GetFullPath((Join-Path $runtimeDataDirectory 'memory-archive'))
    $routerScript=Join-Path $packageRoot 'Start-RDNA2-Router.cmd'
    if(-not (Test-Path -LiteralPath $routerScript -PathType Leaf)){throw 'The complete release must include Start-RDNA2-Router.cmd.'}
    if(-not (Test-Path -LiteralPath (Join-Path $packageRoot 'bin\llama-server.exe') -PathType Leaf)){throw 'The packaged runtime is missing.'}
    . (Join-Path $packageRoot 'RDNA2.Launcher.ps1')
    $runtimeIdentity=Test-Rdna2PackageRuntime $packageRoot
    if(!$runtimeIdentity.verified){throw 'Use a complete verified portable release for Msty setup.'}

    $guard=Join-Path $PSScriptRoot 'Enable-Msty-Tool-Guard.ps1'
    $chat=Join-Path $PSScriptRoot 'Enable-Msty-Chat-Cache.ps1'
    $autoload=Join-Path $PSScriptRoot 'Enable-Msty-Model-Autoload.ps1'
    foreach($file in @($guard,$chat,$autoload)){if(-not (Test-Path -LiteralPath $file -PathType Leaf)){throw 'Extract the complete release before setup.'}}
    # Verify the shared-router adapter before any installer changes the app.
    $node=Get-Command node.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    $runtime=if($node){$node.Source}else{$exe}
    $priorRunAsNode=$env:ELECTRON_RUN_AS_NODE
    try{
        if(!$node){$env:ELECTRON_RUN_AS_NODE='1'}
        $asar=Join-Path (Split-Path -Parent $exe) 'resources\app.asar'
        & $runtime (Join-Path $PSScriptRoot 'patch-model-selection-autoload.cjs') --preflight $asar
        if($LASTEXITCODE -ne 0){throw 'Msty shared-router compatibility check failed. No app changes were made.'}
    }finally{$env:ELECTRON_RUN_AS_NODE=$priorRunAsNode}
    $steps=@(@{name='Native MCP tool guard';script=$guard;AppPath=$exe;DataDirectory=$DataDirectory},@{name='Durable chat identity';script=$chat;AppPath=$exe},@{name='Managed local model auto-load';script=$autoload;AppPath=$exe})
    if($PlanOnly){[pscustomobject]@{AppPath=$exe;DataDirectory=$DataDirectory;RuntimeDataDirectory=$runtimeDataDirectory;MemoryArchiveDirectory=$archiveDirectory;RuntimePolicyPath=$policyPath;RuntimeLocatorPath=$runtimeLocatorPath;RouterCommand=$routerScript;RequiredPython='3.10+ for combined tool guard setup';Steps=$steps;AppModified=$false;ConfigurationWritten=$false}|ConvertTo-Json -Depth 5;exit 0}
    $setupTemp=Join-Path $DataDirectory 'tmp'
    [void][IO.Directory]::CreateDirectory($setupTemp)
    $env:TEMP=$setupTemp;$env:TMP=$setupTemp
    $env:RDNA2_MSTY_PATCH_TEMP=$setupTemp
    $self=[Diagnostics.Process]::GetCurrentProcess()
    try{$threads=[Math]::Min(8,[Environment]::ProcessorCount);$self.ProcessorAffinity=[IntPtr]((1 -shl $threads)-1);$self.PriorityClass='BelowNormal'}finally{$self.Dispose()}
    $hostExe=Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    # Install Python/dependencies before changing the chat hook. Each installer
    # preserves its own verified app backup and refuses unsupported app builds.
    $guardArgs=@('-NoProfile','-ExecutionPolicy','Bypass','-File',$guard,'-AppPath',$exe,'-DataDirectory',$DataDirectory)
    if($PythonPath){$guardArgs+=@('-PythonPath',$PythonPath)}
    & $hostExe @guardArgs
    if($LASTEXITCODE -ne 0){throw 'Native tool guard setup did not complete; chat identity setup was not attempted.'}
    $completed+='Native MCP tool guard'
    & $hostExe -NoProfile -ExecutionPolicy Bypass -File $chat -AppPath $exe
    if($LASTEXITCODE -ne 0){throw 'Chat identity setup did not complete. The tool guard remains installed; verified app backups are retained.'}
    $completed+='Durable chat identity'
    & $hostExe -NoProfile -ExecutionPolicy Bypass -File $autoload -AppPath $exe
    if($LASTEXITCODE -ne 0){throw 'Model auto-load setup did not complete. Earlier integrations remain installed; verified backups are retained.'}
    $completed+='Managed local model auto-load'
    $locatorDirectory=Split-Path -Parent $runtimeLocatorPath
    [void][IO.Directory]::CreateDirectory($locatorDirectory)
    [void][IO.Directory]::CreateDirectory($archiveDirectory)
    $locatorTemp=$runtimeLocatorPath+'.'+[Guid]::NewGuid().ToString('N')+'.tmp'
    try{
        $json=@{schema=2;policyPath=$policyPath;archivePath=$archiveDirectory;routerCommand=$routerScript}|ConvertTo-Json -Depth 4
        [IO.File]::WriteAllBytes($locatorTemp,([Text.UTF8Encoding]::new($false)).GetBytes($json))
        $null=([Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($locatorTemp))|ConvertFrom-Json -ErrorAction Stop)
        if([IO.File]::Exists($runtimeLocatorPath)){
            $recovery=Join-Path $runtimeDataDirectory ('rdna2-runtime-locator-before-'+[Guid]::NewGuid().ToString('N')+'.json')
            [IO.File]::Copy($runtimeLocatorPath,$recovery,$false)
            [IO.File]::Replace($locatorTemp,$runtimeLocatorPath,[System.Management.Automation.Language.NullString]::Value)
        }else{[IO.File]::Move($locatorTemp,$runtimeLocatorPath)}
    }finally{if([IO.File]::Exists($locatorTemp)){[IO.File]::Delete($locatorTemp)}}
    Write-Host 'Msty optional setup completed: durable chat identity, native MCP tool guard and managed local model auto-load.'
    Write-Host "Runtime policy link: $runtimeLocatorPath"
    Write-Host "Persistent guard data: $DataDirectory"
    Write-Host "Persistent conversation archive: $archiveDirectory"
    Write-Host "Start the shared runtime with $routerScript"
    Write-Host 'Configure the Msty local llama.cpp provider with the API URL printed by the router. Restart Msty before selecting a model.'
}catch{Write-Host $_.Exception.Message -ForegroundColor Red;if($completed.Count){Write-Host ('Completed steps: '+($completed -join ', '))};exit 1}
