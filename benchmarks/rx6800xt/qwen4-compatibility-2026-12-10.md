# Qwen4 measured request evidence

**Status: pass**. 2026-12-10T13:52:04.421637+00:00. This is one completed run, not controlled performance attribution.

![Measured request metrics](qwen4-compatibility-2026-12-10.png)

[SVG](qwen4-compatibility-2026-12-10.svg) Ã‚Â· [Sanitized data](qwen4-compatibility-2026-12-10.json)

| Configuration | Recorded value |
|---|---|
| device | AMD Radeon RX 6800 XT / ROCm0 / gfx1030 |
| model | Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf |
| binary_sha256 | e56264866bb5756d0d26122215cbbd06fcde55c377c8ec2c326eaaf063c07195 |
| source_commit | 5bbd49641fe8ae699e31c1e1e419e0bf956fa05f |
| source_checkpoint | 0745953c36a14e646d4e44d7d7ea1525d3946dfd |
| upstream_commit | d521ac526c4ab4e6669b1ef66a8903282e026e21 |
| requested_context | 500000 |
| allocated_context | 500224 |

## Measured requests

Raw token counts describe input before native compaction; prompt usage describes the evaluated projection. Repeated cache-prefix counts are not unique tokens.

| Request | Phase | Raw prompt | Projected prompt | Cached | New | Generated | Prefill t/s | Decode t/s | First model delta s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | prior compatibility; non-complex | None | 32099 | 0 | 32099 | 150 | 341.2138 | 42.6024 | 94.8216 |

## Streaming timing fields

Seconds from client request start; absent fields are not observed.

| Request | First SSE | First model delta | First model text | First reasoning | First visible | First tool |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 94.821334 | 94.821649 | 94.821649 | 94.821649 | 96.616046 | not recorded |

Prior model/tokenizer/template/PLE compatibility and reasoning; NOT complex tool workflow


## Setup

- persona present: true
- skills: 9
- tools: 134
- private content published: false

## Configuration

- weight quantization: "mixed UD-Q4_K_XL, existing owner-permitted weight format"
- cache type k: "q8_0"
- cache type v: "q8_0"
- gpu layers: 99
- batch: 512
- micro batch: 64
- threads: 8
- batch threads: 8
- temperature: 0.4
- max output tokens: 32768
- parallel: 1
- load mode: "dio"
- lazy mode: "on"
- ordinary flash attention: true
- fused sparse kv rows on hip: false
- mtp enabled: false
- lora applied: false
- presets changed: false
- binary build tree dirty: true
- seed: 20261210
- context checkpoints: 32
- checkpoint min step: 8192
- kv unified: false

## Compaction

- tested: false
- raw before tokens: null
- projected after tokens: null
- removed completed tool steps: null
- projection persisted: null
- note: "No mid-tool compaction assertion belongs to this prior compatibility run; new gate remains pending."

## Checks

- http 200: true
- stream complete: true
- no stream error: true
- actual qwen4exp: true
- external ple loaded: true
- ple lazy enabled: true
- ple host mapped: true
- q8 kv actual: true
- ctx 500224: true
- supported reasoning: true
- exact arithmetic 391: true
- corrected guard no stops: true
- runtime ram below14GB: true
- windows reserve at least2GiB: true

## Resources

- peak resident bytes guarded: 2015678464
- minimum system available bytes guarded: 3308347392
- peak resident bytes entire500k process: 1539891200
- peak private commit bytes entire500k process: 15113920512
- private commit includes gpu backing store: true
- ple file bytes: 11520258240
- ple virtual host mapping mib: 10986.57
- primary q8 kv mib: 5190.31
- indexer q8 kv mib: 1297.58
- model gpu buffer mib: 7524.32

## Limits

- Completed prior compatibility run only; no complex-tool or mid-tool compaction acceptance claim.
- 750k attempt not accepted; physical-memory admission fell below the required reserve.
- One observation; no matched patch-only performance attribution or broad numerical claim.
- Resident guard 14 GB + available reserve 2 GiB; systemwide other-process quota remains Phase 3.
- Runtime hashes identify actual dirty 5bb build; 0745953 is later source checkpoint, not a new rebuild.
- Historical same-version ledger diagnostic used ub16/auto; it is not current ub64/dio/np1 preset evidence.

Private persona, original messages, tool response bodies, credentials and local source paths are not included. Original evidence is retained privately; the public data contains only reviewed measurements and verification outcomes.
