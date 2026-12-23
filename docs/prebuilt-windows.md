# Prebuilt Windows HIP runtime

## v0.2.2 package

Download the [v0.2.2 Windows HIP ZIP](https://github.com/nahshongraham97/RDNA2-16GB-Runtime/releases/tag/v0.2.2-HIP-Runtime) and verify its published SHA-256 before extraction. This `gfx1030` package targets compatible RX 6800, RX 6800 XT, RX 6900 XT and RX 6950 XT systems; measured performance belongs to the RX 6800 XT test host.

The ZIP is a curated, portable runtime bundle: native server and dependencies, HIP kernel data, runtime configuration, the 32-model preset catalog, browser UI, one-click launcher, optional Msty app patcher, license notices and integrity manifests. Model weights, projectors, source documentation, benchmark reports, historical bundles and test fixtures are kept outside the ZIP. They remain available in the source repository and release notes.

The 36 saved profiles use contexts of 131,072 (3 models), 262,144 (29 models) and 500,000 (4 models). All use q8_0/q8_0 KV, temperature 0.4, eight CPU threads and 32,768 maximum output tokens. Model-specific GPU-layer counts and projector requirements are retained in [`packaging/windows/presets/models.json`](../packaging/windows/presets/models.json). All 36 models were loaded at their configured settings; workload accuracy is reported separately in the [Q8 qualification report](../benchmarks/rx6800xt/q8-qualification.md).

## Start

1. Install a compatible AMD driver and Microsoft's [Visual C++ 2015–2022 x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe).
2. Extract the complete ZIP to a writable folder on any Windows drive. Keep `bin`, `.kpack`, `config`, `presets`, `webui`, launchers and manifests together.
3. Double-click `Start-RDNA2.cmd`, select a preset, then choose the exact GGUF file. A vision profile asks for the matching projector listed by that preset. Paths are remembered locally.
4. Wait for `Ready`. The browser UI opens; the launcher prints the actual API base URL and exact model ID. Keep its window open to retain resource supervision. Press `S` there to stop the current server and return to the model list.
5. To connect another app, use its OpenAI-compatible Chat Completions provider with the printed URL and model ID. Tool execution remains in the client.

### Optional Msty setup

Close Msty Studio and run `Setup-Msty.cmd`. It detects supported app builds, saves app backups and installs the optional chat identity, managed model-selection/auto-load and native tool-guard integrations. Restart Msty after setup. It does not install Msty, private persona/skill content, or tool definitions. Python 3.10+ is needed only for the tool-guard bridge. See [application integration](app-integration.md).

## Cache and storage behavior

The native server manages SSD cache policy, transcript-derived identity, archive capture and 85% context compaction for supported OpenAI-compatible Chat Completions requests. The optional Msty integration adds stable app identity and UI model-selection behavior. A cache policy can specify optional per-model (`max_model_bytes`) and per-snapshot (`max_file_bytes`) caps and a configurable `reserve_disk_bytes` free-space floor. Zero or omitted values add no policy cap or reserve; available disk, RAM/workspace and storage-format limits still apply. Generic runtime policy has no universal 80 GB cache limit. Snapshot I/O is bounded; policy caps do not allocate matching RAM.

Only a compatible causal prefix can be restored. New or rewritten prompt text is processed normally; identity changes, unavailable checkpoints, or resource/space admission can require new processing or refuse a save. The server does not silently lower model context or quantization. No maximum-size snapshot stress test is claimed. See [SSD streaming](ssd-streaming.md) and [cache scope](auto-ssd-limitations.md).

The launcher uses eight logical CPUs and a 14,000,000,000-byte (14 GB decimal) runtime-owned system-RAM cap. It preserves a 2,048 MiB global free-RAM floor; the former 10 GB cap and 2,304 MiB new-load stop are superseded. These are sampled safeguards rather than reserved memory; unrelated applications remain outside the owned-process total.

## Release evidence

The [v0.2.2 release report](releases/v0.2.2-windows-hip.md) links the Q8 qualification image, rolling-cache TTFT chart, compaction and oversized-document visuals, plus their detailed data. These figures retain their original test scope; they are not a new all-model or fully populated-context qualification. The v0.2.2 package carries forward the runtime binaries from v0.2.1 and updates the portable launcher, preset catalog and package contents.
