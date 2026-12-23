# v0.1.7: actual Msty UI cache lifecycle validation

On **2026-12-04 (America/New_York)**, a user completed this sequence in the actual Msty Studio UI with `glm-4-9b-chat-1m.i1-Q4_K_S.gguf`:

1. Send a normal chat request with the configured persona, nine skill-catalogue entries and 123 tool definitions.
2. Allow Msty's separate background title-generation request to complete.
3. Send a follow-up in the chat.

The existing 750k context preset, cache quantization, eight CPU threads and RAM allowance were unchanged. Resource protection was active. This is **GLM UI lifecycle evidence**, not a new six-model benchmark, tool-workload qualification, 100k/200k coherence test or full-12-GB snapshot test. The earlier six-model observations remain unchanged.

## Verified token reuse

| UI request | Total input tokens | Tokens restored from SSD | New tokens prefilled | Generated tokens | SSD import, seconds |
|---|---:|---:|---:|---:|---:|
| Initial chat request | 36,607 | 36,604 | 3 | 11 | 2.869490 |
| Separate title request | 183 | 0 | 183 | 11 | No restore |
| Follow-up after the title request | 36,630 | 36,619 | 11 | 68 | 2.209245 |

The initial request restored the complete setup snapshot, **0.645491903 GB**. The title request attempted to publish a four-token setup; the retention guard refused that smaller different-tool-schema publication and preserved the full setup. Four tokens was its proposed reusable setup boundary, not the title request's full input.

For the follow-up, the runtime restored the saved **36,619-token turn prefix**, replacing a live common prefix of only **two tokens** left by the auxiliary request. Only 11 new input tokens required prefill. This is the previously failing warm-slot case: a valid SSD snapshot must be considered even when the slot is nonempty.

## Native token timing fields

| UI request | Reported prompt-evaluation time, seconds | Reported new-token prefill rate, tokens per second | Generation time, seconds | Generation rate, tokens per second |
|---|---:|---:|---:|---:|
| Initial chat request | 2.12292 | 1.41 | 0.49679 | 20.13 |
| Separate title request | 9.33652 | 19.60 | 0.20641 | 48.45 |
| Follow-up after title | 4.33841 | 2.54 | 3.16099 | 21.20 |

These are the native reported timing fields. The small new-token rates include runtime overhead and are **not GPU prefill-kernel throughput**. SSD import and prompt-evaluation timers can overlap or begin at different pipeline stages; do not sum them to derive an unmeasured end-to-end duration. The follow-up's native reported total was **7.49939 seconds**. No cold-control speedup ratio is inferred from this sequence.

## Fix and boundaries

The earlier restore path required an empty slot. A short title request could leave a nonempty live prefix, causing the next main chat request to recompute the full setup despite a valid SSD snapshot.

Version 0.1.7 considers an eligible idle or selected predecode slot and prefers a validated SSD prefix only when it reuses more tokens than the live causal prefix. Request identity, generation, processed-token and queued-batch safeguards remain enforced. Preparation validates the candidate before replacement; stale prompt metadata is cleared only after successful commit. Existing recurrent/checkpoint and dense causal-prefix restrictions remain in force.

The change passed **27 small CPU eligibility/preference checks**, followed by the actual UI sequence above. It includes the v0.1.6 setup-retention and v0.1.5 Windows PowerShell policy-writing fixes. Model presets are unchanged.

No proprietary Msty application files, private prompts, raw logs, tool definitions, local databases or cache payloads are distributed as evidence. The standalone runtime does not install Msty's private integration.
