# Installation — Windows RDNA 2 Portable Runtime

## Requirements

- **GPU:** Compatible 16 GB AMD RDNA 2 (`gfx1030`: RX 6800, RX 6800 XT, RX 6900 XT, RX 6950 XT)
- **OS:** Windows 10/11 x64
- **Drivers / runtime:** Compatible AMD driver, plus the **Microsoft Visual C++ Redistributable x64 (at least the VS2026 / MSVC 14.51 generation)**. These binaries were built with Visual Studio 18 / MSVC 14.51 (`amdclang++` against the 14.51 STL), so an older 2015–2022-only redistributable install may leave `MSVCP140.dll` too old for the server to start; install the current VC++ x64 redistributable (14.51 or newer).
- **Models:** Your own local GGUF files (plus matching mmproj projectors for vision presets, and PLE shards for Qwen4). Models are not included.

## Portable Release (Recommended)

1. Download **`RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6.4.zip`** from the [v0.2.6.4 release](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/download/v0.2.6.4-RDNA2-Runtime/RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6.4.zip).
2. Extract the **entire archive** into a writable folder (do not mix DLLs from older ROCm 7.x releases).
3. Run **`Start-RDNA2.cmd`**, select a preset, and point it at your local GGUF file(s).
4. Wait for `Ready:` — the local web chat opens automatically and the API URL is printed.

### Launch options

| Option | Purpose |
| --- | --- |
| `Start-RDNA2.cmd` | Interactive console launcher |
| `Start-RDNA2.cmd -ListPresets` | Print all 36 preset names without loading a model |
| `Start-RDNA2.cmd -Lan -ApiKey <key>` | Bind beyond loopback for phone / LAN PWA access |
| `Start-RDNA2.cmd -NoHud` | Start without the floating Argus HUD overlay |
| `Create-Shortcuts.ps1` | Add desktop shortcuts (`RDNA2 Runtime`, `RDNA2 - Msty setup`, `Argus HUD`) |
| `Setup-Msty.cmd` | Optional Msty Studio integration (close Msty first; Python 3.10+ only for tool guard) |

No ROCm SDK or compiler installation is needed to run the portable package. See [`docs/app-integration.md`](app-integration.md) for Msty, `opencode`, VS Code, and phone PWA setup.

### Verify checksum

```powershell
Get-FileHash .\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6.4.zip -Algorithm SHA256
```

Compare against the `.sha256` asset published alongside the release ZIP.

## Build from Source

To compile locally with TheRock ROCm 10.2.0 (`gfx1030`), see [`docs/build-windows-hip.md`](build-windows-hip.md). Native binaries are built with Visual Studio 18 / MSVC 14.51 (`vcvars64.bat` from the VS18 BuildTools install) and `amdclang++` from the vendored TheRock ROCm 10.2 toolchain.

Web UI note: the shipped UI assets are pre-built with Vite and verified as part of the package — no Node.js install is needed to run the runtime. Rebuilding the web UI from source with the full `npm run build` additionally requires the `sharp` dev dependency (used only to generate PWA icons by `scripts/make-icons-circular.js`); without it the icon step fails with `ERR_MODULE_NOT_FOUND: sharp`. This is a build-from-source note only and does not affect the shipped runtime.

---

<details>
<summary>Upstream <code>llama.cpp</code> package managers (do not include RDNA2-AgenticMemory features)</summary>

These install **upstream `llama.cpp`**, not this fork's Windows HIP runtime, SSD cache, memory archive, or Argus HUD:

- **conda-forge:** `conda install -c conda-forge llama.cpp`
- **Winget (Windows):** `winget install llama.cpp`
- **Homebrew (macOS/Linux):** `brew install llama.cpp`
- **MacPorts (macOS):** `sudo port install llama.cpp`
- **Nix:** `nix profile install nixpkgs#llama-cpp`

</details>
