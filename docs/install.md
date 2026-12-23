# Installation — Windows RDNA 2 Portable Runtime

## Requirements

- **GPU:** Compatible 16 GB AMD RDNA 2 (`gfx1030`: RX 6800, RX 6800 XT, RX 6900 XT, RX 6950 XT)
- **OS:** Windows 10/11 x64
- **Drivers / runtime:** Compatible AMD driver + [Microsoft Visual C++ 2015–2022 x64 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
- **Models:** Your own local GGUF files (plus matching mmproj projectors for vision presets, and PLE shards for Qwen4). Models are not included.

## Portable Release (Recommended)

1. Download **`RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4-updated.zip`** from the [v0.2.4 release](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/download/v0.2.4-RDNA2-Runtime/RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4-updated.zip).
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
Get-FileHash .\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4-updated.zip -Algorithm SHA256
```

Compare against the `.sha256` asset published alongside the release ZIP.

## Build from Source

To compile locally with TheRock ROCm 10.2.0 (`gfx1030`), see [`docs/build-windows-hip.md`](build-windows-hip.md).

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
