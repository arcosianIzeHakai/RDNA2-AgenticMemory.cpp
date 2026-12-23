# Focused Qwen4 speculative components

New-source Qwen4-only component sample; independent of the retained 38-model/447-request baseline and supplemental B1 component.

**Component data only; default-profile qualification remains open.**

| Mode | Component status | End-to-end generated tok/s | Draft accepted / generated | Acceptance | Focused restart |
|---|---|---:|---:|---:|---|
| draft-mtp | INCOMPLETE_UNSCORED | N/R | N/R / N/R | N/R | not recorded |

draft-mtp numeric native log: 0 force-close records at guard token counts []. These are guard telemetry, not generated-token usage.

[Retained pre-cache-fix retry quality inspection](qwen4-ngram-prefixed-quality-inspection-2026-12-10.json): code-completion row exhausted 32,768 tokens in repetitive hidden reasoning with no visible answer. High draft acceptance did not establish useful-output speedup; exact causality was not isolated.

[Per-request TTFT, counts, native timings and provenance](qwen4-mtp-code-component-2026-12-10.json)

- No private prompts, raw response text, tool arguments, environment values or local paths are exported.
- No full-workflow/semantic-quality pass follows from HTTP completion or identical request payloads.
- Missing draft counters stay null; they are not invented zeros.
- Prefix/restart data is a separate focused component and does not enter throughput case totals.
- No model inference, API request, process control or heavy rendering is performed by this postprocessor.

## Saved-output inspection

Interrupted repetitive output: 2,281 reasoning characters and 23,805 visible characters. A code answer and explanation appeared, followed by repeated class scaffolding and redundant methods. No final finish marker or token/rate counters were emitted; missing usage/rates remain null. This is neither a successful short-answer component nor a speedup result. Exact native versus model cause is unisolated. The separate READY/SSD restoration proof remains valid.

Root confirmed the owned test was stopped after visible third class regeneration to bound the quality failure. This was not a measured final-throughput sample.
