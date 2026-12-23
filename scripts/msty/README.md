# Msty integration

Close Msty Studio and run the package's Setup-Msty.cmd. Combined setup requires Python 3.10 or newer for the native tool guard. The installer uses Node.js when available or Msty's Electron Node mode. The qualified Msty Studio 3.0.1 shared-router adapter is checked before any app changes. Unsupported legacy adapters are refused. Supported builds retain verified ASAR backups.

Start Start-RDNA2-Router.cmd and keep it running. Configure the Msty local llama.cpp provider with the API base URL printed by the router. The router discovers complete presets from saved model paths, LLAMA_RUNTIME_MODELS_DIR and D:\models. Missing dependencies are reported and excluded. The regular launcher remains available for single-model use.

The schema-2 locator is stored at %APPDATA%\MstyStudio\rdna2-runtime.json. It records the persistent policy and archive paths and the router command. The router uses the package's native binaries. No runtime DLLs are copied into Msty. If the package moves, close Msty and rerun setup.

Test-MstyHooks.cjs provides read-only checks of the installed hooks and locator. Supply --asar and --locator when the defaults do not match the installation. Supply --guard-dir for a custom guard directory. An optional --endpoint checks the running loopback router without loading a model. A pending policy is reported before the router has generated it.

See docs/msty-integration.md for setup and verification. The source test scripts exercise isolated fixtures and never require loading real model weights.