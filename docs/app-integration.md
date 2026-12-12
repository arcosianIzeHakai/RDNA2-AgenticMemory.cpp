# RDNA2 Runtime v0.2.3 — application guides

**Target hardware: compatible 16 GB RDNA 2 GPUs. Benchmark hardware: RX 6800 XT.** The current `gfx1030` download targets the RX 6800 / 6800 XT / 6900 XT / 6950 XT architecture. There is no RX 6800 XT model-name gate. Use a matching runtime/kernel/library build for another GPU architecture.

This guide connects a client to **this fork's server**, preserving its selected preset. It does not turn the fork into an LM Studio, Ollama, PyTorch or TRELLIS runtime plugin. Instructions are based on primary project documentation and research recorded on 2026-12-04. The named applications were not all tested end to end with this release. No model or cache tests were rerun for this documentation update.

**v0.2.3 release:** the updated ROCm/Qwen4/RDNA2 build retains native archive, compaction, default SSD policy creation, and transcript-derived rolling identity. They do not require Msty or a separate app adapter. Any client that speaks the server's supported OpenAI-compatible Chat Completions API can use that path; follow-up requests must resend the conversation history. App-specific adapters are optional conveniences for UI, tool execution, or stable identity metadata. The Windows launcher uses the [saved per-model preset catalog](../packaging/windows/presets/models.json). Current [model workload checks](../benchmarks/rx6800xt/all-model-qualification-2026-12-10.md) are separate from the historical [no-identity-header restart pass](../benchmarks/rx6800xt/client-agnostic-cache-restart-2026-12-07.md). See [memory archive status](memory-archive-adapter-status.md) and the historical [262,144-context report](../benchmarks/rx6800xt/memory-archive-compaction.md) for implementation scope and measured results.

## Universal setup

### Native path without an app adapter

The included `llama-server.exe` owns SSD policy creation, archive capture, compaction, and rolling-cache identity. On Windows it creates a per-user default policy when neither a runtime policy path nor the legacy launcher path is configured. Use the standard Chat Completions API directly from any OpenAI-compatible client, or send HTTP requests yourself; no Msty setup, cache headers, or sidecar memory service is needed for the native path. A follow-up must include the message history to be retained. The runtime validates the actual causal token prefix and processes new or rewritten suffix tokens.

For a direct request, the PowerShell example below is sufficient; the server itself performs cache and archive handling. If the client executes tools, it remains responsible for tool schemas, execution, and returning tool results. The native cache does not require a specific tool host.

**Historical v0.1.8 Q4 note:** Huihui and PINQWEN needed a template sidecar for stable multi-turn reasoning history. That earlier adaptation is separate from the current 32-model Q8 preset catalog. No model template is bundled.

1. Extract the complete [v0.2.3 Windows HIP ZIP](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/tag/v0.2.3-HIP-Runtime) to a folder on any Windows drive; an SSD is recommended. Models and projectors may also be on any Windows drive. Keep `bin`, `.kpack`, `webui`, `presets` and the launcher together. The launcher automatically selects writable user data and cache: first beside the installation, then under the per-user operating-system LocalApplicationData directory, then its temporary directory if necessary. No fixed drive or installation folder is required. Temporary storage may be cleaned by the operating system. Install the [Microsoft Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe) if missing. No native build toolchain, Python or separate ROCm SDK is required.
2. Run `Start-RDNA2.cmd`. Supply the exact GGUF file and matching projector when first using a vision preset. The launcher remembers file locations.
3. Select one of the 32 configured presets. Wait for the launcher to report readiness. Keep its window open: it supervises the server and applies the CPU/RAM safeguards.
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
| Context allocation | Per preset: 131,072 (1 model), 262,144 (28 models), or 500,000 (3 models) |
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

The launcher uses eight logical processors, eight CPU threads and BelowNormal process priority. The protected launcher allows up to **10,000,000,000 bytes (10 GB decimal)** across runtime-owned processes; this is a ceiling, not a RAM reservation. It preserves a **2,048 MiB** free-RAM floor and stops new model loads at **2,304 MiB** available. The monitored aggregate includes process resident RAM and GPU allocations backed by system RAM. These limits leave available memory for Windows and unrelated applications, though sampled safeguards cannot prevent every brief spike. Keep the launcher running; a direct manual start bypasses its supervision.

An eligible initial request computes and saves reusable prefix state. A fresh process can restore a compatible prefix from SSD, then evaluate all changed/new tokens. In-process reuse is a separate path. The current ceiling is **80 GB per serialized KV snapshot and 80 GB aggregate for each model**, with no quota shared between models. Physical-space admission retains **20 GB free on the SSD**; the allowances are ceilings, not reserved storage. Snapshot operations budget up to **192 MiB** of I/O workspace and require a **512 MiB** free-RAM reserve (**704 MiB** before an operation, 512 MiB after a write), rather than free RAM equal to the snapshot length. A 100k- or 200k-token fresh user prompt still requires prefill for those new tokens; restoring setup does not eliminate that work. If a history snapshot exceeds that model's allowance, lacks physical space, fails integrity or cannot meet workspace admission, the runtime can use a smaller matching snapshot or normal prefill. It does not truncate the user prompt to fit the cache file cap. Context and GPU/batch workspace limits remain separate. [Detailed behavior](ssd-streaming.md).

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

Advanced alternative: Lemonade can select a user-populated binary directory through `llamacpp.rocm_bin`. Setting it to this package's `bin` directory does **not** automatically import the 32 presets, scoped environment, external template or resource guard. Lemonade then owns process startup and may pass incompatible flags. Use a separate test configuration and review its exact command before choosing that route. Do not replace Lemonade's other backend DLLs. [Binary selection](https://lemonade-server.ai/docs/guide/configuration/#backend-binary-selection).

## Modly

Modly's image-to-3D extensions load their own generation models. This LLM runtime cannot replace TRELLIS, TripoSG or Hunyuan3D weights/backends. Its extension system is documented in [Modly's README](https://github.com/lightningpixel/modly#extension-system); its [AMD guide](https://github.com/lightningpixel/modly/blob/main/docs/running-on-amd-rocm.md) describes a separate ROCm/PyTorch path.

To use an LLM as a **controller**, connect an agent client to this runtime with the universal settings, then configure that client's Modly MCP/automation tools separately. The agent sends a tool request; the client invokes Modly; Modly runs its own 3D backend; the client returns the result to the LLM. This release does not contain a Modly extension or MCP client, and this controller workflow was not verified in this packaging check.

On a 16 GB GPU, unload the LLM before a 3D generation stage that needs its VRAM, then reload it for follow-up reasoning. This is sequential scheduling, not proof that both models can coexist safely. Preserve Modly's existing runtime/configuration.

## Trellis Studio

Two different projects use this name. [pwilkin/trellis.cpp's Trellis Studio](https://github.com/pwilkin/trellis.cpp#trellis-studio-desktop-app) starts **trellis-server**, which speaks the 3D pipeline API. Do not point its server-binary setting at `llama-server.exe`: the protocols and weights differ. Use this fork beside it for language/vision reasoning through an external agent or custom integration, with sequential GPU loading.

[yoslo59/TRELLIS-Studio](https://github.com/yoslo59/TRELLIS-Studio) also runs its own 3D generation stack and exposes REST/MCP automation. Configure that project's supported automation tools in an agent client connected to this fork. It is not a direct LLM-backend substitution. No native integration for either Trellis Studio is included or claimed tested.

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
