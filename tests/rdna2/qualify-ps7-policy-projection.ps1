param(
    [string]$OutputRoot='D:/Codex/work/RDNA2-16GB-Runtime/tmp/1254-powershell-projection',
    [string]$Compiler='D:/Codex/work/RDNA2-16GB-Runtime/toolchain/rocm-10.2.0-gfx103x/lib/llvm/bin/clang++.exe',
    [string]$PowerShellRoot=$PSHOME
)
$ErrorActionPreference='Stop'
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$OutputRoot=[IO.Path]::GetFullPath($OutputRoot)
if(!$OutputRoot.StartsWith('D:\',[StringComparison]::OrdinalIgnoreCase)){throw 'D: output required'}
New-Item -ItemType Directory -Force $OutputRoot | Out-Null
$env:TEMP=$OutputRoot;$env:TMP=$OutputRoot
$source=[IO.File]::ReadAllText((Join-Path $repo 'tools/server/server-tool-isolation.cpp'))
# A separate generated launcher permits exactly two read-only registry handles.
# Fail if the production launcher shape has changed; never edit its source.
$edits=@(
    @('#include "server-tool-isolation.h"',"#include `"server-tool-isolation.h`"`n#include `"ps7-policy-projection-fixture.h`""),
    @('for (const auto & p : paths) {',"ps7_projection_fixture projection(user,sandbox.sid);`n        for (const auto & p : paths) {"),
    @('HANDLE inherited[] = {in_read.h, out_write.h, err_write.h};','HANDLE inherited[] = {in_read.h, out_write.h, err_write.h, projection.lm, projection.cu};'),
    @('std::wstring command = quote(r.argv0.empty() ? exe : wide(r.argv0));','std::wstring command = quote(r.argv0.empty() ? exe : wide(r.argv0)) + L" " + std::to_wstring((uintptr_t)projection.lm) + L" " + std::to_wstring((uintptr_t)projection.cu);'),
    @('{"inherited_handle_count", 3}','{"inherited_handle_count", 5}')
)
foreach($e in $edits){if(([regex]::Matches($source,[regex]::Escape($e[0]))).Count -ne 1){throw "Launcher shape changed: $($e[0])"};$source=$source.Replace($e[0],$e[1])}
[IO.File]::WriteAllBytes("$OutputRoot/qualification-launcher.cpp",[Text.Encoding]::UTF8.GetBytes($source))
$common=@('-std=c++17','-O1','-D_DLL','-D_MT','-D_CRT_SECURE_NO_WARNINGS','-Xclang','--dependent-lib=msvcrt')
Push-Location $repo
try{
    & $Compiler @common tests/rdna2/ps7-policy-projection-bootstrap.cpp -o "$OutputRoot/bootstrap.exe" -ladvapi32 *> "$OutputRoot/bootstrap.compile.log"
    if($LASTEXITCODE){throw 'Bootstrap build failed'}
    & $Compiler @common -I vendor -I tools/server -I tests/rdna2 tests/rdna2/test-ps7-policy-projection.cpp "$OutputRoot/qualification-launcher.cpp" -o "$OutputRoot/qualification.exe" -ladvapi32 -luserenv -lole32 -lbcrypt *> "$OutputRoot/qualification.compile.log"
    if($LASTEXITCODE){throw 'Qualification build failed'}
    & "$OutputRoot/bootstrap.exe" --etw-control *> "$OutputRoot/parent-etw-control.log"
    if($LASTEXITCODE){throw 'Parent ETW control failed'}
    & "$OutputRoot/qualification.exe" "$OutputRoot/stage" $PowerShellRoot "$OutputRoot/bootstrap.exe" *> "$OutputRoot/qualification.run.log"
    $result=$LASTEXITCODE
    $q=Get-Content "$OutputRoot/qualification.json" -Raw | ConvertFrom-Json
    [pscustomobject]@{script_execution_qualified=$q.ok;exit=$q.exit;lpac_attested=$q.receipt.attested;capabilities=$q.receipt.capability_count;job_drained=$q.receipt.job_drained;profile_deleted=$q.receipt.private_profile_deleted;fixture_exit=$result;output=$OutputRoot}
}finally{Pop-Location}
