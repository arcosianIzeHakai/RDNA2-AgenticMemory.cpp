# Msty integration

The portable package connects the qualified Msty Studio 3.0.1 shared-router adapter to the RDNA2 runtime. Setup checks the required application seams before patching and refuses incompatible adapters. Models are not included.

## Setup

1. Extract the complete package to a writable folder. Place GGUFs in `D:\models` or configure the runtime model directory with `LLAMA_RUNTIME_MODELS_DIR`.
2. Close Msty Studio completely. Install Python 3.10 or newer for the combined setup flow.
3. Run `Setup-Msty.cmd` from the package. If automatic discovery cannot find Msty, select its installed executable. Setup patches the existing application and keeps verified backups.
4. Start the shared router with `Start-RDNA2-Router.cmd` and keep it running while using Msty. Configure the local llama.cpp provider in Msty manually using the API base URL printed by the router. Select an available model alias to load its preset through the router.

The regular `Start-RDNA2.cmd` remains the single-model launcher. The router uses the same package binaries and a persistent data directory for policy, presets and archive identity. It starts the Argus HUD after readiness; pass `-NoHud` to suppress the overlay. The schema 2 Msty locator is stored under `%APPDATA%\MstyStudio\rdna2-runtime.json`. Keep the package at its configured location. If it moves, rerun setup with Msty closed.

## Verification

After restarting Msty, select a local model and send a message. Check the router console for model load errors. Missing model dependencies are excluded with diagnostics. The model must exist in the configured model directory and have a matching preset. Follow-up requests need the same conversation identity or transcript lineage and persistent storage for cache and archive reuse.

Setup changes the installed Msty application. If setup reports an unsupported application build, retain the backups and review the reported failure before retrying. Do not copy an arbitrary DLL set into Msty. Older machine-specific deployment instructions and hashes are historical and do not describe this package.
