# No-identity-header client rolling-cache restart test — 2026-12-07

![Headerless OpenAI-compatible client rolling-cache result](client-agnostic-cache-restart-2026-12-07.png)

This test used a plain OpenAI-compatible `POST /v1/chat/completions` request. The only application-supplied header was the standard `Content-Type`; there was no Msty process, conversation ID, profile ID, branch ID, or cache-policy environment override. The HTTP library supplied its normal transport headers. The runtime created its default per-user SSD policy and inferred transcript lineage from the ordinary message history.

## Setup

| Item | Value |
| :--- | :--- |
| Model | `Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf` |
| Device | AMD Radeon RX 6800 XT (`ROCm0`) |
| Allocated context | 32,768 tokens |
| KV cache | `q8_0/q8_0` |
| Client | Direct HTTP Chat Completions; no app or identity headers |
| Runtime cache policy | Automatically created under the isolated process `LOCALAPPDATA` |
| TTFT | Request start to first non-empty streamed content delta |

## Results

| Response | Prompt tokens | Cached | New | Generated | TTFT | Cache source | Exact recall |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Initial cache seed | 621 | 0 | 621 | 44 | 1.977 s | Empty isolated cache | Pass |
| Follow-up after full server restart | 691 | 617 | 74 | 44 | 2.149 s | SSD rolling snapshot | Pass |

The restart restore loaded **64,269,288 bytes** in **146.866 ms**. The server reported a 664-token saved snapshot and restored 617 tokens of the 691-token follow-up prompt; the remaining 74 tokens were processed. Both answers returned the planted ID `ORBIT-7316`, path `D:\plant\records\orbit_7316.csv`, and caveat `readings drift by 0.25 bar after a cold start` exactly.

The initial request was a cold cache seed because the isolated cache had no snapshot. The measured pass demonstrates that a standard headerless chat client can use runtime-managed SSD rolling persistence without an app adapter. Follow-up requests must include the conversation messages needed to reconstruct the prompt; a stateless request that omits prior messages cannot provide the runtime with absent history. This one-model smoke test does not qualify every third-party protocol, model, tool workflow, compaction boundary, or memory-pressure condition.

Machine-readable data: [JSON](client-agnostic-cache-restart-2026-12-07.json) · [SVG](client-agnostic-cache-restart-2026-12-07.svg) · [PNG](client-agnostic-cache-restart-2026-12-07.png).
