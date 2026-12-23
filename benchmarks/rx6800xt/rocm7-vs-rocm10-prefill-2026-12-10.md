# ROCm 7.x / ROCm 10.2 measured observations

As of 2026-12-10T20:12:14.978320+00:00: 38/38 normal model records. Historical rates are reused from publication; no ROCm 7.x tests were rerun.

These are current-build baseline observations. Native PLE repair plus separate Qwen4-only MTP/speculative applicability and gfx1030 hipBLASLt tuning qualification remains required before release; later acceleration profiles are not folded into these bars.

B1 rates include one [supplemental packaged canonical cold request](b1-packaged-cold-component-2026-12-10.json) with matching frozen baseline core binaries. The original 447 workflow requests and B1 workload result remain unchanged; this component does not execute MCP tools or retest the workflow.

![Prefill comparison](rocm7-vs-rocm10-prefill-2026-12-10.png)

[Prefill SVG](rocm7-vs-rocm10-prefill-2026-12-10.svg)

![Decode comparison](rocm7-vs-rocm10-decode-2026-12-10.png)

[Decode SVG](rocm7-vs-rocm10-decode-2026-12-10.svg) · [Comparison data for both metrics](rocm7-vs-rocm10-prefill-2026-12-10.json) · [All-model results](all-model-qualification-2026-12-10.md)

## Applied RDNA2 patches and source provenance

All **14 Navi21/RDNA2 patches are integrated** alongside compatibility and kernel-safety fixes. The stack is pinned to upstream llama.cpp [`d521ac526`](https://github.com/ggml-org/llama.cpp/commit/d521ac526c4ab4e6669b1ef66a8903282e026e21). The [frozen baseline provenance](baseline-build-provenance-2026-12-10.json) records source snapshot `0745953c36a14e646d4e44d7d7ea1525d3946dfd`, embedded build identifier `5bbd49641-dirty`, and TheRock ROCm `10.2.0rc2`.

These graphs compare recorded observations across multiple stack and workload variables. They do **not** isolate the effect of any individual patch, the patch set, or ROCm itself. No attributable percentage speedup is claimed.

## Reading the paired observations

- No ROCm 7.x tests were rerun. No percentage speedups or matched A/B attribution are computed.
- Exact filenames are paired; different quantizations/variants are not substituted. Historical weight hashes are not established by filename matching.
- Three historical direct-inference prefill rates have unconfirmed coldness. The Tema historical decode rate is cached request 2, not cold.
- Historical derived prefill uses new tokens divided by published prompt seconds, not a GPU-kernel-only timer.
- New rate bars require an accepted completed canonical zero-cache first request. A reused same-build component retains its prior workload-arm label.
- Contexts, offload, prompt size, cache state, workload, source and toolchain differ. Bars do not isolate any patch or compiler effect.
- Missing values are N/R and have no value bar; they are not zero-throughput measurements.

The historical package lineage identifies ROCm 7.2, but individual historical rows retain their own weaker or missing binary provenance. Context, GPU-layer count, weight format, KV type, cache state and workload must be read with each row; exact filename matching does not establish byte-identical weights.

[Historical source index](historical-metrics-index.json) · [Earlier report tables](../../docs/history/runtime-metrics-through-v0.2.2.md)
