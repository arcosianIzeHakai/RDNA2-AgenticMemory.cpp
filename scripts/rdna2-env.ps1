# RDNA2 workspace environment helper.
# Source this before launching any runtime or test binary in this workspace:
#   . D:\Codex\work\RDNA2-Media-Generation\source\scripts\rdna2-env.ps1
#
# Current layout (RDNA2-Media-Generation workspace, auto-detected from this
# script's location when -Rdna2Root is not given):
#   <workspace>\deps\rocm-10.2\bin            vendored ROCm 10.2 runtime DLLs
#                                            (amdhip64_7.dll, hipblas.dll, ...)
#   <workspace>\build\runtime-prod-hip\bin    configured HIP gfx1030 build
#   <workspace>\source                        this repo
# The project builds against its OWN vendored ROCm toolchain under deps\.
# The system-wide AMD install (C:\Program Files\AMD\ROCm\<ver>) belongs to the
# display driver and is NOT the project runtime - never put it on PATH for
# project binaries and never look for project DLLs there.
#
# Legacy layout (explicit -Rdna2Root pointing at a checkout that still has
# toolchain\rocm-10.2.0-gfx103x\bin and build\phase7-rocm102\bin) is preserved.
#
# Known host limitation: hipsbl.dll is not shipped anywhere on this host, so
# test-llama-archs.exe cannot load. Do not launch it (a loader failure shows a
# visible system error dialog even for hidden launches).

param(
    [string]$Rdna2Root = ''
)

$scriptDir = $PSScriptRoot
$sourceDir = [System.IO.Path]::GetFullPath((Join-Path $scriptDir '..'))
$workspaceRoot = [System.IO.Path]::GetFullPath((Join-Path $sourceDir '..'))

$legacyBin = $null
if ($Rdna2Root -and (Test-Path (Join-Path $Rdna2Root 'toolchain\rocm-10.2.0-gfx103x\bin'))) {
    $legacyBin = Join-Path $Rdna2Root 'toolchain\rocm-10.2.0-gfx103x\bin'
}

if ($legacyBin) {
    $rdna2Paths = @(
        $legacyBin,
        (Join-Path $Rdna2Root 'build\phase7-rocm102\bin')
    )
    if (-not $env:LLAMA_TOOL_LLVM_ROOT) { $env:LLAMA_TOOL_LLVM_ROOT = Join-Path $Rdna2Root 'toolchain\rocm-10.2.0-gfx103x\lib\llvm' }
    if (-not $env:LLAMA_TOOL_JSON_HEADER) { $env:LLAMA_TOOL_JSON_HEADER = Join-Path $Rdna2Root 'source\main\vendor\nlohmann\json.hpp' }
    if (-not $env:LLAMA_SOURCE_DIR) { $env:LLAMA_SOURCE_DIR = Join-Path $Rdna2Root 'source\main' }
} else {
    $rocmBin = Join-Path $workspaceRoot 'deps\rocm-10.2\bin'
    if (-not (Test-Path $rocmBin)) {
        throw "Vendored ROCm bin '$rocmBin' not found - pass -Rdna2Root <legacy-root> explicitly or fix the deps\rocm-10.2 layout"
    }
    $rdna2Paths = @(
        $rocmBin,
        (Join-Path $workspaceRoot 'build\runtime-prod-hip\bin')
    )
    if (-not $env:LLAMA_TOOL_LLVM_ROOT) { $env:LLAMA_TOOL_LLVM_ROOT = Join-Path $workspaceRoot 'deps\rocm-10.2\lib\llvm' }
    if (-not $env:LLAMA_TOOL_JSON_HEADER) { $env:LLAMA_TOOL_JSON_HEADER = Join-Path $sourceDir 'vendor\nlohmann\json.hpp' }
    if (-not $env:LLAMA_SOURCE_DIR) { $env:LLAMA_SOURCE_DIR = $sourceDir }
}
foreach ($p in $rdna2Paths) {
    if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
        $env:PATH = "$p;$env:PATH"
    }
}
# ctest/cmake are invoked by a few tests (ui-assets, metal-low-bit-static)
$vsCmakeCandidates = @(
    'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin',
    'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
)
foreach ($vsCmake in $vsCmakeCandidates) {
    if ((Test-Path (Join-Path $vsCmake 'ctest.exe')) -and ($env:PATH -notlike "*$vsCmake*")) {
        $env:PATH = "$vsCmake;$env:PATH"
    }
}
# RAM ceiling/floor from the installed runtime settings.json limits
# (D:\Codex\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6\user-data\settings.json).
# Only set defaults; an explicit caller value always wins.
if (-not $env:LLAMA_RAM_CEILING_BYTES) { $env:LLAMA_RAM_CEILING_BYTES = '14000000000' }
if (-not $env:LLAMA_RAM_FLOOR_BYTES) { $env:LLAMA_RAM_FLOOR_BYTES = '2147483648' }
# The vendored build targets gfx1030 only (see --offload-arch in the build
# cache and packaging/windows/config/runtime-env.json). On dual-GPU hosts the
# AMD iGPU (gfx1036) otherwise enumerates as device 1 and HIP kernel launches
# fail with "invalid kernel file". Pin the gfx1030 device by default, matching
# the installed runtime's runtime-env.json; an explicit caller value wins.
if (-not $env:HIP_VISIBLE_DEVICES) { $env:HIP_VISIBLE_DEVICES = '0' }
