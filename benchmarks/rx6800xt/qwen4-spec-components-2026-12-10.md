# Focused Qwen4 speculative components

New-source Qwen4-only component sample; independent of the retained 38-model/447-request baseline and supplemental B1 component.

**Phase 1 component findings: cache proofs pass; speculative modes remain OFF by default because nontrivial output quality did not qualify.**

| Mode | Component status | End-to-end generated tok/s | Draft accepted / generated | Acceptance | Focused restart |
|---|---|---:|---:|---:|---|
| off | COMPONENT_COMPLETED | 26.31483 | N/R / N/R | N/R | True |
| ngram-mod | RUNTIME_NEW_MODE_STALL | N/R | N/R / N/R | N/R | not reached: runtime stall |

off numeric native log: 1 force-close records at guard token counts [640]. These are guard telemetry, not generated-token usage.

ngram-mod: **RUNTIME_NEW_MODE_STALL**. Owner-confirmed new-mode runtime stall; verified owned server stopped to bound the run. Calculation/model quality remains unscored; no completed ngRAM throughput or speedup is claimed.

ngram-mod numeric native log: 2815 force-close records at guard token counts [960]. These are guard telemetry, not generated-token usage.

## Post-fix focused ngRAM SSD restart

Source `1be5e9c3b0ef9dd99e8e63689e38dc7551fe8f8e`: focused READY request completed with 54 generated tokens. Identical-payload restart passed: 32044 cached + 4 new tokens; native SSD restore observed.

This closes the measured ngRAM cache-eligibility/restore defect. Earlier pre-fix stall and repetitive-output findings remain retained; quality and default-mode adoption remain unqualified. This separate cache proof is not a throughput comparison or full-workflow pass.

## Focused external MTP SSD restart

Source `1be5e9c3b0ef9dd99e8e63689e38dc7551fe8f8e`: official Q8 MTP head/Q8 draft KV, n-max 3; full setup and saved 500K target preset. READY cold response: 60 generated, decode 24.372672 tok/s; native draft counters 40/57. Restart passed: 32037 cached + 11 new; cache source SSD, committed.

Short READY/prefix component only; not a speed win, nontrivial quality pass, or default-mode adoption. All actual TTFT and timings remain in the JSON.

[Retained pre-cache-fix retry quality inspection](qwen4-ngram-prefixed-quality-inspection-2026-12-10.json): code-completion row exhausted 32,768 tokens in repetitive hidden reasoning with no visible answer. High draft acceptance did not establish useful-output speedup; exact causality was not isolated.

[Per-request TTFT, counts, native timings and provenance](qwen4-spec-components-2026-12-10.json)

- No private prompts, raw response text, tool arguments, environment values or local paths are exported.
- No full-workflow/semantic-quality pass follows from HTTP completion or identical request payloads.
- Missing draft counters stay null; they are not invented zeros.
- Prefix/restart data is a separate focused component and does not enter throughput case totals.
- No model inference, API request, process control or heavy rendering is performed by this postprocessor.

[Separate matched MTP code sample](qwen4-mtp-code-component-2026-12-10.md): interrupted repetitive visible output; no final rate or default-adoption claim.

![Speculative feature findings](qwen4-spec-findings-2026-12-10.png)

[SVG chart](qwen4-spec-findings-2026-12-10.svg)
