# Msty integration

## Setup

1. Install Msty Studio separately. Close it completely before patching.
2. Run `Setup-Msty.cmd` from the extracted package. The combined setup requires Python 3.10 or newer. It checks the supported Msty build and retains app backups.
3. Register local GGUF paths using `Start-RDNA2.cmd` as needed. Stop the single-model launcher before starting the router. Keep model files and matching projectors in their existing locations.
4. Run `Start-RDNA2-Router.cmd`. The router reports unavailable model dependencies and prints its loopback API URL.
5. Configure Msty's local llama.cpp provider with that URL, including `/v1`. Restart Msty and select a model. The shared router loads the selected saved preset and keeps one model resident at a time.

The ordinary `Start-RDNA2.cmd` remains available for a single model. Press S in the router console to stop the router.

## Integration details

The setup installs chat identity, managed model selection and the native tool guard. It writes a schema-2 locator at `%APPDATA%\MstyStudio\rdna2-runtime.json` with the router command, policy path and archive path. The policy and archive normally live in the package's `user-data` directory, with a per-user fallback when needed. The router creates `auto-ssd-policy.json` when it starts. Settings and model files remain managed by the runtime.

For a read-only check of installed hooks, run `node scripts/msty/Test-MstyHooks.cjs` from the package root. If Msty is installed elsewhere, use `--asar <path-to-app.asar>`. Add `--endpoint http://127.0.0.1:<port>` after the router is running to check the live router identity and catalog. A passing hook check does not establish that any particular model or tool workload completed.
