# RDNA2 Runtime v0.2.5.1 — application guides

Historical references shown as literal paths below were not published in this snapshot. Paths are relative to this document.

**Target hardware: compatible 16 GB RDNA 2 GPUs. Benchmark hardware: RX 6800 XT.** The current `gfx1030` download targets the RX 6800 / 6800 XT / 6900 XT / 6950 XT architecture. There is no RX 6800 XT model-name gate. Use a matching runtime/kernel/library build for another GPU architecture.

This guide connects a client to **this fork's server**, preserving its selected preset. It does not turn the fork into an LM Studio, Ollama, PyTorch or TRELLIS runtime plugin. Instructions are based on primary project documentation and research recorded on 2026-12-04. The named applications were not all tested end to end with this release. No model or cache tests were rerun for this documentation update.

**v0.2.5.1 release:** unlocks RAM limits by default (`0` = disabled; opt in via env/`settings.json`), defaults SSSD off (`spec-type: none` across all 36 presets), and retains native archive, compaction, default SSD policy creation, and transcript-derived rolling identity. They do not require Msty or a separate app adapter. Any client that speaks the server's supported OpenAI-compatible Chat Completions API can use that path; follow-up requests must resend the conversation history. App-specific adapters are optional conveniences for UI, tool execution, or stable identity metadata. The Windows launcher uses the [saved per-model preset catalog](../packaging/windows/presets/models.json). Current [model workload checks](../benchmarks/rx6800xt/all-model-qualification-2026-12-10.md) are separate from the historical [no-identity-header restart pass](../benchmarks/rx6800xt/client-agnostic-cache-restart-2026-12-07.md). See [memory archive status](memory-archive-adapter-status.md) and the historical [262,144-context report](../benchmarks/rx6800xt/memory-archive-compaction.md) for implementation scope and measured results.

## Integration contract

| Client | How it connects | Auto-load on select | Native runtime features (SSD prefix, archive, compaction, rolling identity) | Qualification status |
| --- | --- | --- | --- | --- |
| Msty Studio | OpenAI-compatible provider at the launcher URL; `Setup-Msty.cmd` optionally installs the identity/auto-load hooks | **Yes**, with `Setup-Msty.cmd` | Yes - all server-side | Read-only hook validation PASS (`Test-MstyHooks.cjs` 346 checks); the live runtime swap was not driven headlessly |
| opencode | OpenAI-compatible provider `providers.beellama` in `opencode.json`: 36 preset aliases, launcher base URL, 262,144 context / 32,768 output, tools capability | No - the launcher owns the server | Yes - all server-side | Configured on this host; not measured end to end |
| LM Studio (Bionic) | External OpenAI-compatible model (Bionic 1.2.1+); LM Studio's own local model selection uses its runtime, not this one | No | Yes when pointed here | **Untested** - the provider editor is undocumented; no click-by-click recipe |
| Cherry Studio | Custom OpenAI-compatible provider | No | Yes | Provider route documented; no complete tool/vision pass |
| Ollama (as a client) | Add an OpenAI-compatible provider in the client you normally use with Ollama and point it at the launcher; Ollama's own server does not import this runtime | No | Yes | **Not verified**; a client that only speaks Ollama `/api/chat` cannot use this server directly |
| Lemonade | Provider relay to the running launcher; `llamacpp.rocm_bin` can select the bin directory but does not import the presets | No | Yes | **Untested** - docs-based only |
| Modly | LLM as controller: an agent client connected here calls Modly's MCP/automation tools | No | Yes | Controller workflow **not verified** in this round |
| Trellis Studio | Do not point its server binary at `llama-server.exe`; use this fork beside it through an external agent | No | Yes for the LLM side | **Not verified** - the protocols and weights differ |
| Generic OpenAI-compatible | Base URL and exact model ID from the launcher (`/v1/models`) | No | Yes | Documented path; no model/cache tests rerun for this update |

## Model auto-load on select

`Setup-Msty.cmd` can install Msty's managed local-model auto-load hooks plus durable chat identity: selecting the registered local model in Msty starts it through the launcher, and the launcher owns the preset and the server lifecycle (start, supervision, RAM safeguards, stop). For every other client "auto-load on select" does not apply - the launcher is already running the server, and selecting a model in the client only selects it for requests; the client never starts a model itself. Keep the launcher window open either way.

## What every client gets natively

Any OpenAI-compatible Chat Completions client automatically gets SSD prefix save/restore, the archive, compaction at 85% of the effective context (or earlier for output allowance) and transcript-derived rolling identity - no adapter is needed. The client supplies its own tools, persona, skill catalog and tool execution. Adapters only add UI conveniences, tool wiring or stable identity metadata.

## Universal setup

### Native path without an app adapter

The included `llama-server.exe` owns SSD policy creation, archive capture, compaction, and rolling-cache identity. On Windows it creates a per-user default policy when neither a runtime policy path nor the legacy launcher path is configured. Use the standard Chat Completions API directly from any OpenAI-compatible client, or send HTTP requests yourself; no Msty setup, cache headers, or sidecar memory service is needed for the native path. A follow-up must include the message history to be retained. The runtime validates the actual causal token prefix and processes new or rewritten suffix tokens.

For a direct request, the PowerShell example below is sufficient; the server itself performs cache and archive handling. If the client executes tools, it remains responsible for tool schemas, execution, and returning tool results. The native cache does not require a specific tool host.

**Historical v0.1.8 Q4 note:** Huihui and PINQWEN needed a template sidecar for stable multi-turn reasoning history. That earlier adaptation is separate from the current 36-model Q8 preset catalog. No model template is bundled.

1. Extract the complete [v0.2.5 Windows HIP ZIP](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/tag/v0.2.5.1-RDNA2-Runtime) to a folder on any Windows drive; an SSD is recommended. Models and projectors may also be on any Windows drive. Keep `bin`, `webui`, `presets` and the launcher together. The launcher automatically selects writable user data and cache: first beside the installation, then under the per-user operating-system LocalApplicationData directory, then its temporary directory if necessary. No fixed drive or installation folder is required. Temporary storage may be cleaned by the operating system. Install the [Microsoft Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe) if missing. No native build toolchain, Python or separate ROCm SDK is required.
2. Run `Start-RDNA2.cmd`. Supply the exact GGUF file and matching projector when first using a vision preset. The launcher remembers file locations.
3. Select one of the 36 configured presets. Wait for the launcher to report readiness. Keep its window open: it supervises the server and applies the CPU/RAM safeguards.
4. Copy the **actual API URL and model ID printed by the launcher**. The preferred base URL is `http://127.0.0.1:8080/v1`; an occupied port can change it. Use the exact model ID printed by the launcher and returned by discovery; do not infer an alias from a display name or local filename. Do not append `/v1` twice.
5. In the other application's provider settings, select **OpenAI-compatible / custom OpenAI**, paste that base URL and refresh the model list. Use an empty API key, or a dummy value such as `local` if the client insists. The default loopback server does not require a paid service key.
6. Use Chat Completions, streaming if desired, maximum output **32,768**, and the preset's sampling values. Keep one active request/model. Preserve system instructions and tool definitions in the client that sends them.

| Field | Value |
|---|---|
| Provider/API | OpenAI-compatible **Chat Completions** |
| Base URL | The launcher URL, normally `http://127.0.0.1:8080/v1` |
| Models discovery | `GET /v1/models` |
| Inference | `POST /v1/chat/completions` |
| Model | Exact ID returned by discovery |
| Context allocation | Per preset: 131,072 (3 models), 262,144 (29 models), or 500,000 (4 models) |
| Maximum output | 32,768; also limited by remaining context and client support |
| CPU | Eight threads; launcher affinity and priority are process scoped |
| Vision | 22 presets declare a matching projector; use image message content only when the selected model supports it |
| Tools/MCP | Client must supply schemas, execute returned calls and send tool results back |

Test discovery in PowerShell, changing the port if needed:

```powershell
$base = 'http://127.0.0.1:8080/v1'
$catalog = Invoke-RestMethod "$base/models"
$catalog.data | Select-Object id
```

A text request using the selected ID:

```powershell
$body = @{
    model = $catalog.data[0].id
    messages = @(@{role='user'; content='Reply with a short greeting.'})
    max_tokens = 32768
    stream = $false
} | ConvertTo-Json -Depth 12
Invoke-RestMethod "$base/chat/completions" -Method Post `
    -ContentType 'application/json' -Body $body
```

The sample omits sampling overrides so the server defaults apply. Clients often override them: match the selected preset's `request` object in `packaging/windows/presets/models.json` (the configured presets use temperature 0.4 and maximum output 32,768). A lower client output cap also lowers the effective limit. The bundled browser chat supports streaming text, images, a system prompt and Stop; it does not execute MCP tools or include a skills manager. Native server APIs do not execute MCP tools themselves. Enable the client's own MCP connections, persona and skills mechanism; these are not transferred by choosing a model or API URL.

Automatic SSD prefix save/restore is **native runtime behavior**; the launcher supplies the per-model preset catalog and a resource guard but is not required to activate caching. The custom server implementation derives setup/history boundaries from ordinary Chat Completions requests and reuses actual matching causal token prefixes. If Msty Setup is installed, stable profile, conversation and split IDs can scope the append-only archive and compaction lineage; without identity headers, the runtime uses transcript lineage. The server captures original messages before compaction, searches archived evidence for each request, and triggers compaction at 85% of the selected model's effective context or earlier when output allowance will not fit. Archive originals and KV snapshots are separate stores with separate quotas. Changed text is re-evaluated after restoring the longest compatible causal checkpoint. The client supplies its active persona, skill catalogue, tool schemas and tool execution. KV files use bounded streaming rather than a whole-snapshot RAM buffer; separate metadata/staging budgets and identity/integrity checks remain enforced. A changed runtime/model/template identity can require a one-time prefix rebuild. The Q8 model-specific measurements and their distinct scopes are listed in the [v0.1.9 Q8 qualification report](../benchmarks/rx6800xt/q8-qualification.md); the earlier v0.1.8 rolling-cache results remain historical evidence. No 80 GB snapshot stress test or fully populated-context quality benchmark is claimed. See [streaming and long prompts](ssd-streaming.md) and [SSD scope](auto-ssd-limitations.md).

The launcher uses eight logical processors, eight CPU threads and BelowNormal process priority. The protected launcher allows up to **14,000,000,000 bytes (14 GB decimal)** across runtime-owned processes; this is a ceiling, not a RAM reservation. It preserves a **2,048 MiB** free-RAM floor. The model and its KV cache may use the full **16 GB of VRAM**, and the **2 GB** figure is the advisory ceiling for processes other than the runtime and the loaded model. The monitored aggregate includes process resident RAM and GPU allocations backed by system RAM. These limits leave available memory for Windows and unrelated applications, though sampled safeguards cannot prevent every brief spike. Keep the launcher running; a direct manual start bypasses its supervision.

An eligible initial request computes and saves reusable prefix state. A fresh process can restore a compatible prefix from SSD, then evaluate all changed/new tokens. In-process reuse is a separate path. The snapshot policy may set an optional `max_file_bytes` ceiling per serialized snapshot and a `max_model_bytes` allowance per model, plus an optional `reserve_disk_bytes` free-space reserve. Omitted or zero values add no policy cap/reserve; actual disk availability, RAM/workspace, integrity and storage-format bounds still govern admission. There is no universal 80 GB limit. Snapshot operations budget up to **192 MiB** of I/O workspace and require the configured RAM reserve, rather than free RAM equal to the snapshot length. A 100k- or 200k-token fresh user prompt still requires prefill for those new tokens; restoring setup does not eliminate that work. A refused snapshot leaves the complete prompt unchanged and can use another valid matching snapshot or normal prefill. Context and GPU/batch workspace limits remain separate. [Detailed behavior](ssd-streaming.md).

Automatic path resolution selects writable storage; it does not benchmark or rank your drives. The cache uses the storage backing the selected data folder, so extracting the installation to an SSD gives the preferred SSD I/O path. Model files are not relocated.

## llama.cpp and BeeLlama.cpp

The ZIP already contains this fork's `llama-server.exe`, CLI and matching DLLs. Use `Start-RDNA2.cmd` to obtain the complete selected configuration and guard. Do not replace only `ggml-hip.dll` in an unrelated llama.cpp build: the server, model library, cache codecs and plugins must match.

For custom automation, use last-launch-arguments.json and last-launch-environment.json in the automatically selected user-data folder, apply `config/runtime-env.json` **before** starting the native process, set its working directory to `bin` and put that same directory first in its process `PATH`. Inspect this package's `--help` for accepted flags. Manual starts bypass the launcher's job/RAM guard. Stock upstream builds do not necessarily recognize `q3_1`, `kvarn2/3/4` or this fork's window/SSD options. Copying these six cache choices into a stock server is not equivalent to running the fork.

The API route follows the [llama.cpp server interface](https://github.com/ggml-org/llama.cpp/tree/master/tools/server). This release uses its pinned BeeLlama base; newer upstream documentation is not a promise that every newer endpoint exists here. Use Chat Completions for the portable path.

## Msty Studio

1. Run `Setup-Msty.cmd` once with Msty closed. It installs the version-checked durable chat identity and managed local-model auto-load hooks, then points Msty's runtime locator at the same archive directory selected by the launcher.
2. Start the RDNA2 launcher and select the registered local llama.cpp model through Msty's normal model picker. Keep the launcher running; it owns the preset and protected server lifecycle.
3. Use Msty's conversation, persona, skills and toolset controls. The identity hook sends saved chat and split IDs as separate headers, without editing prompt text.

This is the Msty-managed local llama.cpp route described in [Msty's model selection guide](https://docs.msty.ai/studio/v3/managing-models), not an external OpenAI-compatible provider. A separately configured external provider does not receive this local identity hook. The shared native server archives and compacts identified chats; the longest exact compatible prefix can be restored, and changed text is re-evaluated. The installer and source tests are not a substitute for live Msty UI qualification after a fresh app/server process.

An isolated check of the installed renderer sent buffered and streamed requests through the packaged SDK and llama.cpp provider. Both loopback requests carried the expected synthetic conversation ID and completed successfully. The receiver recorded header names and that ID. The check used synthetic UI state, with the desktop window lifecycle and manual edit/regenerate outside its scope. Installed renderer receipt details (`../RDNA2-Integration-Progress.md#phase-4--installed-msty-renderer-request-capture-2026-12-12`)

## opencode

The OpenCode desktop/CLI app on this host uses the BeeLlama provider block `providers.beellama` in `opencode.json` (`%USERPROFILE%\.config\opencode\opencode.json`):

- `package`: `@opencode/ai/providers/openai-compatible`; display name "BeeLlama (local)".
- `settings.baseURL`: the launcher URL, normally `http://127.0.0.1:8080/v1`, with long header/chunk timeouts for local inference.
- `models`: all **36** preset aliases (the GGUF file names), each with `limit.context` **262,144**, `limit.output` **32,768** and `capabilities.tools: true`.

Select the model alias in opencode; the launcher still owns the server and the preset. The historical opencode plan recorded configuration discovery, provider options and agent wiring (`../evidence/app-integration-2026-12-19/opencode-plan.md`).

### Cache-stable Plan/Build agents

Switching opencode between Plan and Build normally changes the agent prompt (and sometimes the tool set), so the token prefix diverges at the very start and the SSD/prefix cache has to re-evaluate almost the whole prompt. Permissions are different: they are enforced by the client and never enter the prompt. `config\opencode-agents.json` (source: `packaging\windows\opencode-agents.json`) defines two agents - `plan-cached` and `build-cached` - with an identical prompt, no per-agent model and no per-agent tool overrides; only the `permission` block differs (`edit: deny` vs `allow`). Merge its `agent` block into `opencode.json` and switch between those two agents instead of the built-in modes: the prefix stays byte-identical, so repeated mode changes cost nothing. The runtime never restores the wrong state either way - a changed prefix is a validated miss, never a wrong restore - but only identical prefixes share cached state. If a build renders the agent's name into the system prompt, the prefix differs by that name; check `Settings -> Logs` (the `ssd`/`kv` features) after a switch.

## LM Studio

1. Start the selected model through `Start-RDNA2.cmd` and leave its launcher running.
2. Open the official [lmstudio/openai-compat-endpoint adapter](https://lmstudio.ai/lmstudio/openai-compat-endpoint) and use **Run in LM Studio** to install/open it.
3. Select that generator in LM Studio's model dropdown. Configure its endpoint with the launcher base URL, dummy key if required, and exact discovered model ID.
4. Apply the preset's output/sampling values and test a short chat before adding images or tools. Check the adapter's actual image/tool support; this release has not qualified it.

LM Studio documents generators as replacements for its local token source. Its own local server settings serve models **from LM Studio** and are the opposite connection direction. Do not load the same GGUF through LM Studio's normal local runtime as well, and do not replace its DLLs with this package. [Generator documentation](https://lmstudio.ai/docs/typescript/plugins/generator).

## Bionic (the LM Studio application)

[Bionic 1.2.1 release notes](https://lmstudio.ai/changelog/bionic-v1.2.1) announce experimental external API models. On a version exposing that feature, add an external OpenAI-compatible model using the universal base URL, exact model ID and client sampling/output values. Select that external model for the conversation, then configure Bionic's tools/MCP separately. Its ordinary **local** model selection uses LM Studio's runtime and does not select this executable.

The official notes establish the feature, but the exact provider editor controls are not documented in the checked [model guide](https://lmstudio.ai/docs/bionic/models). No verified click-by-click recipe or tool/vision pass is claimed. If the installed version lacks an external-provider control, use the bundled chat or another OpenAI-compatible client; copying the GGUF into Bionic will use a different runtime.

If you meant the separate **BionicGPT** product, add an OpenAI Chat Completions provider in its Models administration using the endpoint/model from the universal section. Its [Managing Models guide](https://bionic-gpt.com/docs/guides/managing-models/) explicitly supports external providers. This is a different application.

## Cherry Studio

1. Start the model with the launcher.
2. In Cherry Studio's provider settings, add a **custom OpenAI-compatible provider**. Choose Chat Completions rather than Responses or Anthropic.
3. Set the API/base URL to the launcher address, normally `http://127.0.0.1:8080/v1`, and use `local` if a key is mandatory.
4. Refresh available models or add the exact `/v1/models` ID manually. Select it in the assistant/chat.
5. Set maximum output to 32,768 and match its preset sampling. Mark image capability only for a vision preset with its projector. Enable Cherry's MCP tools and the assistant instructions separately.

The [maintainer's custom-provider policy](https://github.com/CherryHQ/cherry-studio/issues/13406) and [provider registry documentation](https://github.com/CherryHQ/cherry-studio/blob/main/docs/references/provider-model/provider-registry.md) establish the provider route. They do not establish a complete tool/vision workload pass with this fork.

## Ollama

Ollama is itself a model server. Its [GGUF import](https://docs.ollama.com/import) loads weights into Ollama's engine, and its [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility) lets clients call Ollama. Neither imports this fork's native backend, KVarN formats or window patches.

To preserve this release's behavior, open the **client you normally use with Ollama**, add an OpenAI-compatible provider, and connect directly to the launcher endpoint. Keep Ollama's separate model unloaded. If a client accepts only Ollama `/api/chat` with no OpenAI option, this server is not a direct replacement: use a client/adapter that supports Chat Completions. No verified arbitrary external-server connector inside Ollama itself was established. An `ollama create` recipe cannot reproduce these runtime fixes by importing the same GGUF.

## Lemonade

Prefer a **provider relay to the running launcher server** so the preset and launcher supervision stay in control. Recent Lemonade supports custom OpenAI-compatible providers through its provider registry:

```powershell
lemonade cloud install rdna2 --base-url http://127.0.0.1:8080/v1 `
    --api-key local --allow-insecure-http
lemonade cloud list --json
lemonade list
```

Use the actual port and select the discovered `rdna2.<model-id>` in Lemonade. `cloud` is the registry command's name; the address above stays on your PC. The dummy key satisfies Lemonade's provider-auth requirement. This relay is experimental and has not been qualified here. If the installed version lacks these commands, use a direct OpenAI client instead. [CLI reference](https://lemonade-server.ai/docs/guide/cli/) and [provider routing](https://lemonade-server.ai/docs/guide/configuration/cloud/).

Advanced alternative: Lemonade can select a user-populated binary directory through `llamacpp.rocm_bin`. Setting it to this package's `bin` directory does **not** automatically import the 36 presets, scoped environment, external template or resource guard. Lemonade then owns process startup and may pass incompatible flags. Use a separate test configuration and review its exact command before choosing that route. Do not replace Lemonade's other backend DLLs. [Binary selection](https://lemonade-server.ai/docs/guide/configuration/#backend-binary-selection).

## Modly

Modly's image-to-3D extensions load their own generation models. This LLM runtime cannot replace TRELLIS, TripoSG or Hunyuan3D weights/backends. Its extension system is documented in [Modly's README](https://github.com/lightningpixel/modly#extension-system); its [AMD guide](https://github.com/lightningpixel/modly/blob/main/docs/running-on-amd-rocm.md) describes a separate ROCm/PyTorch path.

To use an LLM as a **controller**, connect an agent client to this runtime with the universal settings, then configure that client's Modly MCP/automation tools separately. The agent sends a tool request; the client invokes Modly; Modly runs its own 3D backend; the client returns the result to the LLM. This release does not contain a Modly extension or MCP client, and this controller workflow was not verified in this packaging check.

On a 16 GB GPU, unload the LLM before a 3D generation stage that needs its VRAM, then reload it for follow-up reasoning. This is sequential scheduling, not proof that both models can coexist safely. Preserve Modly's existing runtime/configuration.

## Trellis Studio

Two different projects use this name. [pwilkin/trellis.cpp's Trellis Studio](https://github.com/pwilkin/trellis.cpp#trellis-studio-desktop-app) starts **trellis-server**, which speaks the 3D pipeline API. Do not point its server-binary setting at `llama-server.exe`: the protocols and weights differ. Use this fork beside it for language/vision reasoning through an external agent or custom integration, with sequential GPU loading.

[yoslo59/TRELLIS-Studio](https://github.com/yoslo59/TRELLIS-Studio) also runs its own 3D generation stack and exposes REST/MCP automation. Configure that project's supported automation tools in an agent client connected to this fork. It is not a direct LLM-backend substitution. No native integration for either Trellis Studio is included or claimed tested.

## Browser extension

`tools\browser-extension\` is a Manifest V3 side-panel extension for Chrome, Chromium and Brave (116+). It has no build step - load it unpacked: `chrome://extensions` (or `brave://extensions`) -> Developer mode -> **Load unpacked** -> select the directory. In its options set the **server URL** (default `http://127.0.0.1:8080`) and the **API token** (the server's `--api-key`, empty when none); both are kept in `chrome.storage.local` for the browser profile. The server CORS-allows browser-extension origins (`chrome-extension://<id>`, `moz-extension://<id>`), so the side panel can call it directly. Features: side-panel chat, translate selection, describe screenshot (needs a vision preset and its projector) and a runtime card that reads `GET /v1/runtime` and runs `GET /v1/runtime?op=status`. See [its README](../tools/browser-extension/README.md).

## Use it from your phone or another device (PWA)

The bundled web UI is a PWA (manifest + service worker): it can be installed like an app with no App Store, no sideloading and no purchase. The launcher binds only `127.0.0.1` by default; to reach it from another device start it with `Start-RDNA2.cmd -Lan -ApiKey <your-key>` (or `-BindAddress <ip>`; any non-loopback address requires `-ApiKey`). Then allow the port through Windows Firewall for private networks.

| Where the phone is | Address to open | What you get |
| --- | --- | --- |
| Same wifi/network | `http://<PC-IP>:<port>/` | Full UI (chat, Settings -> Logs / Runtime / CPU models) in the browser |
| Anywhere (cellular) over Tailscale | `https://<machine>.<tailnet>.ts.net/` via `tailscale serve https / http://127.0.0.1:<port>` | Full installable PWA from anywhere, private to your devices |
| Anywhere (cellular) over a tunnel | the tunnel's HTTPS URL | Full PWA; public, so keep the API key set |

Install: iPhone/iPad Safari -> Share -> **Add to Home Screen**; Android Chrome -> **Install app**; desktop -> the install icon in the address bar. A phone on cellular data cannot reach the PC by its LAN IP - it needs a VPN or tunnel first. Service workers and offline caching need HTTPS (or localhost): on the plain LAN http page the UI works but is not a full offline PWA.

Enter the API key in the UI's Settings when the server runs with `-ApiKey`.

## Other applications, containers and troubleshooting

Any app accepting a custom OpenAI Chat Completions base URL can follow the universal section. An app exposing an OpenAI server is not necessarily an OpenAI client. If it only accepts Ollama `/api/chat`, Anthropic Messages, or a proprietary model/runtime plugin, it needs a compatible adapter or client feature; changing the port alone cannot convert protocols.

Inside a container, `127.0.0.1` refers to that container. The default release binds only Windows loopback; do not assume `host.docker.internal` reaches it. Prefer a Windows-native client for this preview. Network/container access needs an explicit host binding, authentication and firewall configuration outside the default local launcher workflow.

- **No models / connection refused:** keep the launcher running; check its actual port and readiness, then test `/v1/models` from Windows.
- **404:** select Chat Completions and check whether the app expects a base URL ending in `/v1` or the complete `/v1/chat/completions` route.
- **CPU fallback or memory trouble:** keep the complete ZIP together; do not let the client load a second local model; read the launcher log rather than enabling system-RAM offload as a silent fix.
- **No image support:** choose a vision preset with the correct projector and enable the client's image capability. GLM and Qwen2.5 Instruct presets are text-only.
- **Tools print as text or stop after one call:** verify the client's tool protocol, automatic execution and tool-result continuation. Basic chat success is not a full MCP workload pass.
- **Slow first request:** the first eligible request computes and saves its prefix. Later fresh-process requests can restore it. Missing/mismatching snapshots or resource admission can require normal prefill; a different client's actual system/history/tool ordering can change the reusable token prefix. The bundled interface displays reported SSD/live cache use separately from the enabled setting.

The project targets compatible 16 GB RDNA 2 GPUs; the bundled performance observations were measured on the RX 6800 XT. Compatibility is determined by the runtime, GPU target, driver and supported cache/kernel paths, rather than whether that card has already been benchmarked. App integrations and fully populated-context workloads have their own measurement scope. Other cards' speeds and resource use should be reported as additional results.

Version 0.1.7 also considers a better validated SSD prefix when a short auxiliary request remains in the live slot. The actual GLM UI main-request → title-request → follow-up sequence is recorded in [UI lifecycle validation](ui-lifecycle-validation.md); it does not establish equivalent tool-workload results in every client.

## Skill tool chains and measured model recommendations

The current source adds `list_skill_macros` and `run_skill_macro` to the end
of the existing extended runtime tool manifest. A skill directory can
contain a `macros.json` object with named chains. Each chain declares its
ordered tools and argument objects. A string such as `$path` declares an
argument supplied when the chain is invoked. Every tool must appear in the
skill's `manifest.json` `required_tools` list. The native macro tools
discover the installed chains, report their required argument names, and
validate each resolved step before using the normal runtime dispatcher.
The native route handles runtime-owned read-only tools and uses the
registered `/tools` dispatcher for supported built-in reads and searches.
Each step retains scope, standing orders, hooks, capability admission and
the original replay receipt. The chain stops on a failed step. The focused
CPU route fixture (`../evidence/integration-verification-2026-12-17/1255-native-skill-macro-route.md`)
uses actual skill-resource reads. The scoped native dispatcher (`../evidence/integration-verification-2026-12-17/1255-native-scoped.md`)
passed 165 checks. The later coherent asynchronous approval fixture (`../evidence/integration-verification-2026-12-17/1255-async-native-macro-approval.md`)
executed an approved native read chain through the real RuntimeHub.

After a completed user turn containing verified native executions, the CPU
catalog worker can identify matching literal chains from independent tasks
in the same profile. The archive retains original call, result, execution
and candidate evidence. Retrieve review summaries with `action=candidates`
via `POST /v1/runtime` with `op=skills.macro` and the desired `profile_id`. A summary gives
the candidate SHA-256, source ID and catalog conversation/branch for exact
archive retrieval. An authenticated reviewer can use `action=approve`,
`candidate_source_id`, `candidate_sha256`, `name` and `note`. Publication
checks the original evidence, installed skill revision and active native
schemas. The resulting macro retains the review digest and validates its
scope again when run. Discovery and catalog evidence (`../evidence/integration-verification-2026-12-17/1255-cross-conversation-native-discovery.md`)
records the verified component path. Client-owned external MCP chains
require a verified dispatcher that supplies equivalent execution receipts.

The skill authoring op (`POST /v1/runtime`, `op=skills.author`) supports a staged
proposal followed by explicit review. Supply the listed `content_sha256`
with `action=review` to bind the decision to the exact proposal. The
publication receipt (`../evidence/integration-verification-2026-12-17/1253-skill-authoring-durability.md`)
describes durable review and recovery.

The source also exposes `op=skills.shootout` on `POST /v1/runtime` with actions
`status`, `record`, `ratings`, `model_rating`, `recommend` and `finish`.
Identity-bearing records refer to exact model, runtime build, effective
settings, task and owner-issued measurement receipts. `recommend` accepts
the available candidate identities and a scoped conversation/task ID. It
returns a task-sticky advisory identity and its verified rating evidence.
Model choice and loading remain explicit caller operations. `finish`
releases that task's persistent recommendation. Owner-issued capture
receipts retain the installed skill revision, actual worker association,
effective settings, request inputs, output and timing evidence. The
owner capture adapter (`../evidence/integration-verification-2026-12-17/1259-owner-golden-receipts.md`)
describes this procedure, including the ROCm DIO file-identity proof. The
1259 component evidence (`../evidence/integration-verification-2026-12-17/1259-skill-model-routing.md`)
and isolated endpoint evidence (`../evidence/integration-verification-2026-12-17/1259-skill-rating-http.md`)
document storage, receipt verification and selection using synthetic
measurement fixtures. Actual owner-selected model shootouts remain a
separate qualification step.

## Effort and verified alternatives

The source default is deep effort, which keeps the configured model
reasoning limit, draft width and retrieval depth. An explicit `effort` field
selects fast, standard or deep operation. Tool-argument sampling follows the
active grammar outside reasoning. When retrieval needs a one-step effort
escalation, the resolved level travels with the internal completion task and
its tool continuations. The focused effort (`../evidence/integration-verification-2026-12-17/1168-preset-effort-preservation.md`)
and sampler (`../evidence/integration-verification-2026-12-17/1131-live-sampler-phase.md`)
tests cover preservation of the configured maximums and actual grammar/loop
transitions.

The new explicit `op=best-of-n` route on `POST /v1/runtime` accepts `prompt`, `schema`,
`n`, `max_tokens`, and an optional exact JSON `expected` outcome. Source
material can be supplied directly or by scoped `source_ids`. The CPU helper
generates independent candidates sequentially. Strict raw JSON and schema
verification are required, and an exact expected outcome adds an independent
value check. The selected result and candidate evidence are recorded in the
archive. Component evidence (`../evidence/integration-verification-2026-12-17/1135-verified-best-of-n.md`)
covers the selector's refusal, duplicate and cancellation behavior. The new
runtime route bounds the combined candidate allowance to 32,768 tokens and
each CPU-helper output to 512 tokens. It checks the prompt and source against
the helper's available intake and accepts the request only when complete
evidence fits. Request cancellation reaches the CPU generation loop.
Integrated model generation still requires qualification.

## Evidence-aware recall monitoring

The dreaming worker can run recall quizzes against facts in the archive.
Its verified answer callback searches the original source, checks archive
integrity, retrieves the exact value and caveat, and requests a structured
answer from the CPU helper. The quiz records unavailable, stale, corrupt
and verified outcomes separately. Only a verified answer can change the
fact's quality score. The original fact, exact evidence and outcome remain
available for recall. Component evidence (`../evidence/integration-verification-2026-12-17/1266-self-quiz.md`)
records the tested atomic publication and answer validation behavior.

## Output source attribution

The output-origin worker stages separate archive sidecars after the runtime
has saved the exact visible assistant output. It checks prior projected and
retrieved archived text against the output's UTF-8 byte spans, including
visible stopped output. An exact match identifies the archive source, scalar
field and source byte offset. An unmatched span describes the admitted
source set and match policy. This is exact textual evidence; the model's
internal cause for producing a token is outside that evidence.

Call `POST /v1/runtime` with `op=output-origin` and `action=status` to inspect worker
progress and refusals, or `action=list` with the conversation identity and
optional `output_source_id` to retrieve recent sidecars. A supplied branch
is respected; otherwise a durable conversation's active branch is used.
An anonymous transcript inspection requires its explicit existing branch.
The response identifies the resolved branch. The expanded matcher admits
known text scalars in verified runtime-native tool results and preserves
earlier sidecars alongside the versioned selection policy.
The raw assistant
output and KV/checkpoint persistence proceed independently of this derived
metadata. The 1270 component evidence (`../evidence/integration-verification-2026-12-17/1270-output-origin-tags.md`)
records verified archive reads, UTF-8 matching, completed/stopped sidecars
and bounded asynchronous processing. Dispatch attribution evidence (`../evidence/integration-verification-2026-12-17/1270-output-origin-dispatch-v2.md`)
records the nested native result coverage.

## Context packing, replay, and task completion

The runtime selects volatile memory candidates using the model's tokenizer
and the actual remaining prompt allowance. Core memory, constraints and
verified pending evidence receive required priority. Brief optional
historical blocks compete by value under that allowance. The complete
rendered request also passes the normal context check, and the pending
evidence queue advances only when that check admits the text. The static
setup, rolling checkpoint, original transcript and configured reasoning
and output allowance continue to use their existing paths.

The explicit `op=experience` API on `POST /v1/runtime` accepts the conversation identity
and `action=status`, `select` or `record`. Record requests supply a query
and original archived `source_ids`; ordinary visible completions create
unverified records automatically. A subsequent `action=verify` requires a
reviewer credential, experience ID, an archived verification source and
the observed outcome. The runtime verifies source integrity and records
the outcome in the archive before ranking it. Successful historical
transitions can prefetch evidence after a completed turn on an idle
boundary. Prefetch reads the scoped archive, verifies the selected source
and records the warming result. Replay and habit component evidence (`../evidence/experience-habit-2026-12-17.md`).

Human-readable memory mirrors publish verified immutable generations under
the runtime's `mirror/<scope SHA-256>` directory, with `current.json`
identifying the latest generation. The runtime queues a scoped export
following durable visible output or a successful core-memory edit and
starts CPU work at an idle boundary after mandatory checkpoint work.
Mirror and cold-tier evidence (`../evidence/integration-verification-2026-12-17/1115-1212-archive-mirror.md`).

Definition-of-done declarations made with a durable conversation identity
apply to that conversation and branch. A caller can retain global task
semantics by declaring without a conversation identity. Authenticated
reviewer verdicts and criterion evidence survive process restarts; final
generation and promotion consult the relevant durable task state.
Durable gate evidence (`../evidence/integration-verification-2026-12-17/1257-durable-dod.md`).

### Guarded native tool evolution (Windows)

The runtime exposes `op=tools.evolve` on `POST /v1/runtime` for any compatible HTTP
client. Supply `profile_id` (or the runtime profile header) and the durable
conversation/branch identity for archive fixture admission. The capability
`read_only` runs generated native JSON computation in a fresh isolated
worker. The `memory_write`, `workspace_write`, `process_exec`, and
`network_local` capabilities allow generated code to propose exactly one
operation as `{"tool":"tool_name","arguments":{...}}`. The worker stays
capability-free. Enable native evolution through `--runtime-extended-tools-allow-compile` when the
native compiler, SDK, trusted JSON header and packaged worker are available.
The operator configures a reviewer credential with `BELLAMA_DOD_REVIEWER_TOKEN`.

| `action` | Required fields or purpose |
| --- | --- |
| `list` | Inspect the scoped durable candidate queue. |
| `discover` | `name`, `description`, `source`, `capability`. Returns candidate `id`. |
| `fixture` | `id`, `source_id` of a verified successful archived tool call. |
| `replay` | `id`. Runs the isolated worker against exact archived fixtures. For mediated operations it verifies the generated tool and arguments and reuses the verified historical result. |
| `review` | `id`, Boolean `approve`, `note`, authenticated reviewer header. |
| `promote` | `id`. Registers the immutable approved artifact. |
| `invoke` | `id`, JSON `input`. For mediated operations also supply a stable `invocation_id` and durable conversation/branch identity. Returns `output_json`, dispatch information, and the durable result receipt. |
| `recover` | `id` of an interrupted transition. Authenticated job reconciliation precedes a fresh replay. |

Durable artifacts, queue state and authenticated receipts use the scoped
runtime archive location or `LLAMA_RUNTIME_TOOL_ARTIFACTS_DIR`. Windows LLVM
requires a dedicated, scope-addressed private execution directory at the
same local volume root. The runtime pins the worker, compiler and artifacts,
retains the exact archive receipt, and checks the actual capability-free
process/job before executing generated code. `replay` also reconciles an
interrupted transition when its authenticated creation-time reservation can
be verified. The trusted runtime dispatcher checks the exact replay-qualified
tool, its current capability, schema, standing orders, and ordinary owner
confirmation requirements. A reviewer approves the artifact. The owner
confirmation policy independently governs execution of the proposed action.

A repeated mediated `invocation_id` with identical input returns the exact
archived completion without requiring a new compiler or worker invocation,
including when native compilation is currently disabled. The same ID with changed input returns a conflict. If
the previous invocation stopped after its durable reservation and before
its completion was recorded, the runtime reports an uncertain outcome and
prevents automatic redispatch. A refused operation remains recorded for that
attempt. After obtaining any required authorization, use a new invocation ID.
See the [worker protocol](../tools/server/server-tool-worker-protocol.md)
and qualification evidence (`../evidence/integration-verification-2026-12-17/1273-native-worker/`).

### Skill script confinement (Windows)

`POST /v1/runtime` with `op=skills.script` accepts a registered skill, relative script
name and arguments. A manifest with `allow_network: false` sends script
execution through a capability-free LPAC worker. Only explicit resources and
trusted interpreter dependencies are staged as private read-only copies.
The response includes `confinement_receipt` with the actual isolation,
staging hashes and cleanup outcome. Scripts whose interpreters fail under
this confinement report their failure. For trusted installations, the host
can set `LLAMA_RUNTIME_PYTHON` or `LLAMA_RUNTIME_POWERSHELL`, with a private
staging base configured through `LLAMA_RUNTIME_SKILL_ISOLATION_DIR`.
The qualified CPython 3.15 manifest is normalized only in the private staged
DLL and extension copies to avoid its denied Windows activation-context
registry lookup. Each transformation records its original and final hashes
and verifies that executable PE sections are identical. The original Python
installation is untouched. Derived files no longer have the original
Authenticode signature, so a signing-enforced rejection or an unreviewed
manifest remains a confinement failure. PowerShell's ETW registration is
currently refused by LPAC even after its read-only policy projection is
installed; no security or logging bypass is enabled. The interpreter
limitations and actual process receipts are in the
Python qualification (`../evidence/integration-verification-2026-12-17/1254-python-lpac/report.md`) and
PowerShell qualification (`../evidence/integration-verification-2026-12-17/1254-powershell-projection/report.md`).
The existing network-enabled script route uses the restricted-token broker
and its current capability policy. OS-level loopback-only enforcement for
that route remains a separate capability-broker qualification item.

### Exact workspace edit plans

The `workspace_edit` runtime tool accepts `action: "plan"`, a workspace
`path`, and an `edits` array of exact `old_text` and `new_text` pairs. The
preview includes `plan_id`, `before_sha256` and `after_sha256`. Submit those
exact fields with `action: "commit"` and the same conversation, profile and
branch. A denied commit provides the confirmation action and target for
the ordinary authenticated owner-confirmation mechanism. After approval,
retry the exact commit. The dispatcher checks scope and file identity again
before applying the edit and returns the actual execution receipt. The exact
reviewed edit pairs, source and replacement bytes, scope, and state are stored
durably. The same plan can be committed after restarting the host. A completed
retry returns the recorded outcome without rewriting the file. To restore the
pre-image, submit `action: "undo"` with the same plan ID (or returned undo ID),
path, and reviewed hashes, using the same ordinary confirmation mechanism.
A stale or differently scoped mutation is refused. Interrupted operations
reconcile the verified current source hash against their durable intent.
Independent applications that modify the file outside the journal are
detected by the source revalidation, subject to the final filesystem
read/replacement race. See the durable edit qualification (`../evidence/integration-verification-2026-12-17/1172-durable-edits/report.md`).

For `pty_exec`, an active command requires the ordinary exact confirmation.
The returned action and target bind the workspace, conversation, session and
arguments. Session listing and closure are limited to the creating scope and
workspace. Reusing a session requires its real launch directory; a different
requested directory is refused. This preserves the existing persistent shell
semantics while the OS process-confinement workstream qualifies the interactive
shell's remaining enforcement.

### Triggered agent delivery

The direct `op=triggers` operation on `POST /v1/runtime` and `runtime.triggers.post`
unified operation admit schedules, file watches and external events. An event
uses `{"action":"event","event":"build.finished","payload":{...}}`.
Supply a stable `delivery_id` field or HTTP `Idempotency-Key` to reuse an
identical completed delivery. A different event or payload bound to the same
ID returns a conflict. Requests without an identity are treated as separate
deliveries. A response of HTTP 202 means the delivery is durably queued for
the process that owns trigger execution. The registry reserves each launch
before creating its Argus mission and archives exact event data with a source
identifier. A crash with an uncertain launch is recorded; the runtime can
reconcile it against its matching durable mission identity. File watches are
bound to the admitted workspace and reject redirected or out-of-scope paths.
Automatic mission creation and delivery recovery are part of this path. The
remaining autonomous model/tool execution and final workload qualification
are tracked independently in the integration progress ledger.

### Idle archive maintenance

After required cache snapshots are durable, the runtime can stream a
human-readable Markdown mirror and losslessly recompress older archive
blobs on its CPU maintenance worker. Foreground work cancels optional
maintenance at safe chunk boundaries. Every mirror generation has a verified
manifest and the current pointer changes atomically. Original archive evidence
and the active KV cache remain available.

`cold_archive_recompression` is enabled for the current reader protocol.
The `cold_age_ms` feature setting defaults to 86,400,000 milliseconds (one day).
After a visible conversation completion, maintenance searches the entire
profile, including inactive conversations, for older eligible sources and
unfinished retirement receipts. It processes one source per idle step and
continues while eligible work remains. The old archive generation is retired
only after exact verification, durable retirement intent and an exclusive
reader fence. A normal reader waits for a concurrent retirement to release
its fence. A staged reader can also finish across an exact, journaled generation
replacement. Actual reclaimed bytes are recorded in the feature event stream.
Optional polling respects the existing model sleep policy. A visible completion
or an explicit maintenance request starts a profile sweep. The runtime also
discovers eligible profiles autonomously after restart and periodically when
quiescent, using only the archive directory and verified storage metadata. The
router can service CPU maintenance with no loaded models; a sleeping model
queue has a separate CPU-only deadline that does not wake or reload the model.
Mandatory cache durability retains priority over optional work.

New archive profiles are created with the current cooperative reader epoch.
For a preexisting profile, the owner must first stop legacy runtime binaries
that could access that archive and allow their reader snapshots to drain.
Use `POST /v1/runtime` with `op=archive.maintenance`, the scope identity and
`action="status"` to inspect the epoch. An authenticated operator may record
the deployment declaration using `action="adopt_current_readers"` and
`legacy_readers_excluded=true`. `action="schedule"` queues maintenance for the
profile. Legacy receipts that lack an exact original-generation descriptor
remain retained. This protocol assumes clients access the archive through the
current runtime, and does not attest the absence of unmodified older readers.

See streamed mirror evidence (`../evidence/integration-verification-2026-12-17/1212-streamed-mirror/report.md`)
and cold retirement evidence (`../evidence/integration-verification-2026-12-17/1115-cold-retirement/`).
See the unattended router qualification (`../evidence/integration-verification-2026-12-17/1115-autonomous/host/report.md`).
