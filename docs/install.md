# This fork's Windows RDNA2 portable runtime

**The v0.2.3 portable bundle is owner-authorized at approximately 90%, based on the prior 90.403% cohort.** The final build-14426 N=5 measured 89.37885% of its matched raw median; the exact result is below the technical 90% and original strict all-size 95% thresholds, neither of which is recorded as passed. Use the release listing below for the portable bundle.

Use the Windows HIP bundle from [RDNA2-AgenticMemory.cpp releases](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases). Version 0.2.3 uses the tested gfx1030/ROCm 10.2 runtime, Qwen4 support and 14 integrated Navi21 patches; publication and model-specific pass/fail claims follow the owner qualification report. Extract the entire ZIP, install a compatible AMD driver and Microsoft Visual C++ 2015–2022 x64 Redistributable, then run Start-RDNA2.cmd. Setup-Msty.cmd is optional; close Msty before patching. Models, matching projectors and PLE shards are separate. Existing preset quality settings are preserved; additional downloaded-model profiles retain explicit qualification status. No SDK compiler installation is required to use the packaged runtime.

The package includes its complete selected dependency/kernel-data layout and license/hash manifests. Do not mix DLLs from older 7.x packages. The final native CLI source is `e616aae316cea8143792d0d2f131776cfea2697c`, version 1.1.1/build 14426; its N=5 check completed with all five restores READY from SSD. The exact median was 89.379% of matched raw, below the technical 90% threshold; release authorization is the owner's acceptance, not a measured gate pass. This native version is distinct from portable release version 0.2.3. Other package-manager commands below install upstream distributions and do not install this fork's portable bundle.

# Install pre-built binaries

BeeLlama release binaries are published on the project's [releases page](https://github.com/Anbeeld/beellama.cpp/releases). The package-manager commands below install upstream `llama.cpp`, not BeeLlama, so they are not guaranteed to include Bee-specific features such as KVarN or adaptive DFlash control.

| Install via | Windows | Mac  | Linux |
|-------------|---------|------|-------|
| conda-forge | ✅      | ✅   | ✅   |
| Winget      | ✅      |      |      |
| Homebrew    |         | ✅   | ✅   |
| MacPorts    |         | ✅   |      |
| Nix         |         | ✅   | ✅   |

## conda-forge (Windows, Mac and Linux)

conda-forge provides builds for:
 - CUDA (Windows and Linux)
 - Vulkan (Windows and Linux)
 - Apple Metal (macOS)

```sh
conda install -c conda-forge llama.cpp
```

```sh
mamba install -c conda-forge llama.cpp
```

```sh
# Project-local installation
pixi add llama.cpp

# Global installation
pixi global install llama.cpp
```

This distribution is managed on [`conda-forge/llama.cpp-feedstock`](https://github.com/conda-forge/llama.cpp-feedstock/).

Shall you have any problems, please open an issue on [its issue tracker](https://github.com/conda-forge/llama.cpp-feedstock/issues).

## Winget (Windows)

```sh
winget install llama.cpp
```

The package is automatically updated with new `llama.cpp` releases. More info: https://github.com/ggml-org/llama.cpp/issues/8188

## Homebrew (Mac and Linux)

```sh
brew install llama.cpp
```

The formula is automatically updated with new `llama.cpp` releases. More info: https://github.com/ggml-org/llama.cpp/discussions/7668

## MacPorts (Mac)

```sh
sudo port install llama.cpp
```

See also: https://ports.macports.org/port/llama.cpp/details/

## Nix (Mac and Linux)

```sh
nix profile install nixpkgs#llama-cpp
```

For flake enabled installs.

Or

```sh
nix-env --file '<nixpkgs>' --install --attr llama-cpp
```

For non-flake enabled installs.

This expression is automatically updated within the [nixpkgs repo](https://github.com/NixOS/nixpkgs/blob/nixos-24.05/pkgs/by-name/ll/llama-cpp/package.nix#L164).
