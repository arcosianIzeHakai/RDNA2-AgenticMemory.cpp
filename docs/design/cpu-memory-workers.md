# CPU memory workers

**In one sentence:** the helper models run on your processor, inside the same server as the main model - they never use the graphics card.

Status: wired into the current source tree and designed to run as CPU sidecars **alongside the loaded primary model**. Each worker has its own model context and KV state, so it does not replace or mutate the primary model's context, cache, or preset. Workers explicitly select llama.cpp's CPU backend, set `n_gpu_layers=0`, disable KQV and op offload, and request Flash Attention enabled; they do not use the iGPU. The primary model continues to use its selected preset, whose Flash Attention setting remains enabled.

## Worker roles

| Work | Model | Runtime path |
| --- | --- | --- |
| Semantic embeddings | `bge-small-en-v1.5-q4_k_m.gguf` | `POST /v1/embeddings` with `cpu_only: true`; workspace indexing and `repo_search` use this encoder. |
| Pair reranking | `jina-reranker-v1-tiny-en-Q4_K_M.gguf` | `POST /v1/runtime` with `op=index.rerank`; workspace search also reranks its bounded candidate set when this model is available. |
| Small text generation | none shipped: set `LLAMA_RUNTIME_SMALL_MODEL`, list it in `<workspace>/cpu-models.json`, or pick one in Settings -> CPU models | RLM `llm_query`/`llm_map`/`llm_reduce` and `spawn_agent`; loaded on first use. |

The Qwen helper is a bounded generation backend, not an MCP executor. It does not itself execute tools or make a zero-tool-error guarantee. The runtime keeps tool dispatch and validation in the host. A missing or failed helper model produces an explicit error; no retrieval excerpt is presented as generated model output.

## Model paths and CPU policy

By default, Windows looks for the three files in `D:\models`; other platforms look in `models`. Set `LLAMA_RUNTIME_MODELS_DIR` to choose another common model directory, or override each path independently with `LLAMA_RUNTIME_EMBED_MODEL`, `LLAMA_RUNTIME_RERANK_MODEL`, and `LLAMA_RUNTIME_SMALL_MODEL`. The small-generation slot ships with no default model - the release does not assume a reasoning model on the user's disk: a device can also list helper paths in `<workspace>/cpu-models.json` (`{"embed": "...", "rank": "...", "reason": "..."}`), or pick one at runtime in Settings -> CPU models. `LLAMA_RUNTIME_CPU_THREADS` accepts 1–8 threads; absent a value, the worker uses a bounded fraction of detected CPUs.

Models and contexts load lazily. Embedding and reranking use independent contexts with bounded input lengths; the reasoning worker uses a separate 9,216-token context and caps generated output at 512 tokens. Calls to a given context are serialized by its own mutex. The worker context and KV state never share the primary model's cache or preset.

The runtime can also change which file a slot runs, without a server restart and independently of any client or of the primary model:

- `POST /v1/runtime?op=cpu.models` with `{"slot": "embed|rank|reason", "action": "set|load|unload", "path": "..."}` - `set` validates the file (a `.gguf` inside the models directory), unloads the slot and points it at the new GGUF; `load` warms it on the CPU; `unload` frees its context and weights. The GET reply includes `available_models` (the `*.gguf` files under the models directory) for pickers. Bad slots, actions or paths are refused with a 400.
- In the chat UI, **Settings -> CPU models** shows one card per slot (model, path, loaded state, context, device, last error) with a model picker and Set path / Load / Unload.

Both routes keep the CPU-only policy: `n_gpu_layers=0` and the CPU backend device list are unchanged by any of these actions, so the GPU still belongs to the primary model.

The runtime status endpoints expose each model's configured path, load state, context, CPU device, and last load error:

- `GET /v1/runtime?op=cpu.models`
- `GET /v1/runtime?op=status` (`cpu_model_workers` field)
- `GET /v1/runtime?op=config` (`embedding_worker.models` field)

## Index correctness and fallback

The workspace `vectors` table is bound to a persisted embedding-space identity derived from the selected BGE model ID, file size, and modification time. A changed identity clears stored vectors before they can be compared with new query vectors. Missing encoder files leave vectors untouched and search falls back to lexical BM25/trigram retrieval. The older hashed-trigram vector helper is no longer used as a substitute for semantic embeddings; trigrams remain a lexical retrieval path only.

The explicit rerank endpoint accepts a query and up to 32 documents and returns scores in descending order. Workspace search applies it to its already bounded candidate list and preserves lexical/dense retrieval scores alongside the rerank score.

## Verification evidence (2026-12-14)

The earlier CPU-only and ROCm `phase7-rocm102` server builds compiled the worker source with process exit code `0`; their hashes (`89F52C8A…` CPU server, `3D3B6A1F…` ROCm server, `FA2E3388…` ROCm implementation DLL) are historical and predate the Flash Attention/concurrency correction below. The corrected ROCm candidate was rebuilt successfully; its exact hashes and live-run evidence are recorded below. The original build log, model hashes, and isolated API results remain in `evidence/cpu-model-workers-2026-12-14/`.

The live smoke run used the current ROCm-built server, `qwen2.5-0.5b-instruct-q4_k_m.gguf` as its small primary model at 4,096 context with zero GPU layers, and process-level `HIP_VISIBLE_DEVICES=-1` / `ROCR_VISIBLE_DEVICES=-1`. This hid all GPUs for the test. Runtime data, temporary files, and a two-file search fixture were placed under the D: evidence folder. The server remained idle for 32 seconds before the first RLM inference, exceeding the former process-lifetime timeout. Results:

- **BGE embedding:** two inputs returned finite, normalized 384-dimensional vectors. L2 norms were `0.99999998` and `0.99999998`; cosine similarity was `0.42185` (`53.59 ms`).
- **Jina reranking:** the astronomy passage scored `0.02006`, above the unrelated bread passage at `-0.00373` (`266.98 ms`).
- **Workspace integration:** two fixture chunks were embedded (`CPU (never iGPU)`); semantic search found `astronomy.md` first and applied Jina reranking.
- **Qwen RLM and sub-agent paths:** after the 32-second idle barrier, a real `llm_query` returned `Evidence-grounded result: The verification string is CPU_HELPER_OK.` (`444.37 ms`); `spawn_agent` returned the planted `SPAWN_CPU_BACKEND_OK` fact (`295.69 ms`). Runtime status showed all three models loaded on `CPU`, with `uses_igpu=false` and no load errors.

The idle-barrier test exposed and fixed an RLM lifecycle bug: its wall-clock and step budget had started once for the server process, so later RLM calls expired. `RlmSandbox::begin_request()` now resets request budget and loop state while preserving REPL variables and notes; `execute_tool` starts a fresh budget for `rlm_exec` and `spawn_agent`. The regression is covered by `test-workspace-os-ipc`.

The earlier isolated CPU-only server smoke test used `--flash-attn off` after its primary Qwen context asserted in the CPU Flash Attention tail path with the default `auto` setting. That run is historical only and does not qualify the required concurrent design. The current worker source explicitly sets `LLAMA_FLASH_ATTN_TYPE_ENABLED` on each CPU context, and the primary model is launched with `--flash-attn on`. All 36 entries in `packaging/windows/presets/models.json` also specify `flash-attn: on`; no launcher or preset was edited for this change.

### Concurrent primary + CPU-sidecar check (2026-12-14)

The current ROCm build was exercised with the `B1-9B.Q8_0.gguf` primary model and all three CPU sidecars active at the same time. The primary was requested at its saved profile (`262,144` context, Q8_0/Q8_0 KV, NGL 99, `b=512`, `ub=64`, Flash Attention on, DIO, 8 threads, temperature 0.4, 32,768 server output limit); this bounded concurrency probe capped the individual response at 512 tokens. While the response was being generated, the test dispatched embedding, reranking, and small-reasoning requests concurrently. Every assertion passed: primary chat succeeded, the sidecar requests overlapped primary generation, BGE returned a finite 384-dimensional vector, Jina ranked the relevant document first, and Qwen returned the planted marker. All helpers reported loaded on CPU, `uses_igpu=false`, independent primary context, and Flash Attention enabled.

| Measurement | Result |
| --- | ---: |
| Primary generation | 512 tokens; 17.35 s request time; 10.69 s decode; 47.80 tok/s |
| Primary cold prompt evaluation | 3,441 tokens; 3.07 s; 1,120.76 tok/s |
| Primary first-token time | 6.98 s from request start |
| Embedding request | 469.11 ms |
| Reranking request | 468.86 ms |
| Small-reasoning request | 479.60 ms |

The tested `llama-server.exe` SHA-256 is `F9918757D5ECC904B9A1CC98269FFEE94FC8BD3E14463EE2008E5C60A34527A4`; `llama-server-impl.dll` SHA-256 is `11568290CC7F0201517685C72C49B87DB1F74D7B418C67FDDAC323058F19F5E0`. The test waited for the primary's first non-empty streamed token before dispatching CPU requests, so the overlap was during generation, not prefill. The primary command line records Flash Attention `on`; helper status records each helper's explicit enabled setting. This receipt qualifies concurrent operation for this preset and these helper models. It does not establish the effect of long-running CPU work on primary throughput, memory-pressure admission, archive/compaction/restart interactions, or every model architecture's backend-specific Flash Attention kernel route. The full request/response JSON and server logs are in `concurrent-flash-on-stream` (../../evidence/cpu-model-workers-2026-12-14/concurrent-flash-on-stream/, *removed historical file*); the reproducible runner is [`run-cpu-sidecar-concurrent-live.py`](../../tests/rdna2/run-cpu-sidecar-concurrent-live.py).

## Remaining qualification

The current evidence qualifies real-GGUF embedding, reranking, and small-model reasoning on CPU while a primary ROCm model generates with Flash Attention requested. Remaining qualification is long-running CPU impact on primary-model throughput, archive/compaction/restart interaction, memory-admission behavior, and task quality beyond the bounded fixtures. No launcher, desktop shortcut, installed app, or saved preset was changed.
