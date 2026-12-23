# RDNA2 workspace environment helper.
# Source this before launching any runtime or test binary in this workspace:
#   . D:\Codex\work\RDNA2-16GB-Runtime\source\main\scripts\rdna2-env.ps1
#
# The project builds against its OWN vendored ROCm toolchain:
#   <repo>\toolchain\rocm-10.2.0-gfx103x  (version file: 10.2.0)
# The system-wide AMD install (C:\Program Files\AMD\ROCm\<ver>) belongs to the
# display driver and is NOT the project runtime - never put it on PATH for
# project binaries and never look for project DLLs there.
#
# Known host limitation: hipsbl.dll is not shipped anywhere on this host, so
# test-llama-archs.exe cannot load. Do not launch it (a loader failure shows a
# visible system error dialog even for hidden launches).

param(
    [string]$Rdna2Root = 'D:\Codex\work\RDNA2-16GB-Runtime'
)
if (-not (Test-Path (Join-Path $Rdna2Root 'toolchain\rocm-10.2.0-gfx103x\bin'))) {
    throw "Rdna2Root '$Rdna2Root' does not contain toolchain\rocm-10.2.0-gfx103x\bin - pass -Rdna2Root explicitly"
}
$rdna2Root = $Rdna2Root
$rdna2Paths = @(
    (Join-Path $rdna2Root 'toolchain\rocm-10.2.0-gfx103x\bin'),
    (Join-Path $rdna2Root 'build\phase7-rocm102\bin')
)
foreach ($p in $rdna2Paths) {
    if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
        $env:PATH = "$p;$env:PATH"
    }
}
# ctest/cmake are invoked by a few tests (ui-assets, metal-low-bit-static)
$vsCmake = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
if ((Test-Path $vsCmake) -and ($env:PATH -notlike "*$vsCmake*")) {
    $env:PATH = "$vsCmake;$env:PATH"
}
# tool-evolution harness inputs (real locations: LLVM in the vendored toolchain,
# the nlohmann header in vendor)
if (-not $env:LLAMA_TOOL_LLVM_ROOT) { $env:LLAMA_TOOL_LLVM_ROOT = Join-Path $rdna2Root 'toolchain\rocm-10.2.0-gfx103x\lib\llvm' }
if (-not $env:LLAMA_TOOL_JSON_HEADER) { $env:LLAMA_TOOL_JSON_HEADER = Join-Path $rdna2Root 'source\main\vendor\nlohmann\json.hpp' }
# tests that resolve workspace docs relative to the source root
if (-not $env:LLAMA_SOURCE_DIR) { $env:LLAMA_SOURCE_DIR = Join-Path $rdna2Root 'source\main' }
