RDNA2 Windows HIP Runtime v1.1.0 - Native gfx1030 Quant Formats, MUL_MAT_ID Cliff Fixes, and 16 MiB Windows Stack

This build integrates the 14 Navi21 optimization patches with upstream
compatibility and kernel safety fixes. It includes Qwen4 model/tokenizer and
lazy PLE support, plus matching TheRock ROCm 10.2 dependencies. HIP graphs use the current tested runtime default; the old package-only
graph-disable override is removed. No individual
patch speedup percentage or all-model workload pass is implied. Model files
and optional PLE shards remain separate downloads. Existing preset settings are preserved; additional downloaded-model profiles
are included with their qualification status.

Portable runtime for compatible Windows RDNA 2 (gfx1030) GPUs. Runtime
performance measurements were made on an RX 6800 XT; other systems may differ.

This package contains the runtime, a one-click launcher, a browser chat UI,
configured model presets, and the optional Msty setup/patcher. It does not
contain model weights, vision projectors, private Msty persona/skill data, or
MCP tool definitions. Keep your model files where they are.

GET STARTED

1. Install a compatible AMD driver and Microsoft's Visual C++ x64
   Redistributable, at least the VS2026 / MSVC 14.51 generation (these
   binaries were built with MSVC 14.51; an older 2015-2022-only
   redistributable may be too old for the server to start). Extract the
   complete ZIP to a writable folder on any drive.
2. Double-click Start-RDNA2.cmd. Choose a saved model preset.
3. Select the exact GGUF listed by that preset. For vision presets, also select
   the matching projector file named by the launcher.
4. Wait for the server to report Ready. The launcher opens its local browser
   chat and prints the OpenAI-compatible API URL and model ID.
5. Press S in the launcher window to stop this model and return to the menu.

PRESET SETTINGS

The complete per-model settings are in presets/models.json. They are exported
from the configured model profiles. Each profile records its context and GPU
layer settings; qualification reports distinguish successful loads from desired
profiles whose loads remain unverified. All use Q8_0 KV for
both K and V, temperature 0.4, eight CPU threads, and 32768 maximum output
tokens. Each model retains its configured GPU-layer count and matching
projector requirement. The launcher does not silently lower these settings.

RAM LIMITS

The local staged install is seeded with this device's RAM caps in
user-data/settings.json (`limits.MaxSystemRamBytes=14000000000`,
`limits.MinFreeRamMiB=2048`). The downloadable GitHub ZIP contains no
device settings at all: the server's own defaults apply there until you
set limits yourself. In settings, 0 means Unlimited (0) — 0 = no cap.

Automatic SSD checkpointing is configured for every preset before model start.
Each model has its own cache allowance. Matching prefixes/checkpoints can be
restored; new or changed prompt text still has to be evaluated by the model.
The cache does not make an incompatible or divergent prompt a cache hit.

ARGUS HUD (CLIENT-AGNOSTIC FLOATING BUBBLE)

The launcher starts Argus HUD (RDNA2.Hud.ps1) automatically once the server
reports Ready. It stays hidden (tray icon only) until the first API request
hits the runtime from any client (web UI, VS Code, LM Studio, OpenCode, curl),
then opens a floating non-activating bubble and a compact panel for Argus
missions, Definition of Done status, and Round Table links.

- Disable per launch: pass -NoHud to Start-RDNA2.ps1 (or uncheck "Show Argus
  HUD" in the GUI launcher).
- Standalone (for manual/headless llama-server runs): run Create-Shortcuts.ps1
  and use the "Argus HUD" desktop shortcut, or launch RDNA2.Hud.ps1 directly.

OPTIONAL MSTY SETUP

Close Msty Studio and run Setup-Msty.cmd. The patcher checks for a supported
Msty build, retains an app backup, and installs the chat-identity, managed
model-selection and native tool-guard integrations. This combined setup uses
Python 3.10+. Start Start-RDNA2-Router.cmd, then configure Msty's local llama.cpp
provider with the URL printed by that router. Restart Msty and select a model.
The shared router loads its saved preset from this package's native runtime.
Missing model dependencies are reported in the router console. The ordinary
Start-RDNA2.cmd remains available for a single selected model. Msty itself is
installed separately. See docs/msty-integration.md for the complete procedure.

FILES AND SUPPORT

The archive contains only the runtime and its dependencies, HIP kernel data,
runtime configuration, model preset catalog, browser UI, launch/setup scripts,
required license notices, and package identity manifests. Source documentation,
benchmarks, historical bundles and test fixtures stay in the GitHub repository
and are not needed to run the package.

The package keeps settings, logs, cache and memory archive in a writable
per-installation or per-user data folder. It does not change Windows settings,
move model files, or install Msty. Review README.md in the source repository
for measured results, limitations, and app-integration notes.

Native SSD reuse, archive search/get and compaction quickstart:
https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/blob/main/docs/memory-quickstart.md
