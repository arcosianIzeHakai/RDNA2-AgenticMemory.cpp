# Reviewed RDNA2 native changes

## Per-model SSD allowance — v0.1.8

The current release has an **80 GB per-model allowance** and an **80 GB per-file ceiling** (each 80,000,000,000 bytes). There is **no aggregate quota shared between models**. Saved setup, history and checkpoint generations for one model count toward that model's allowance; another model does not consume its quota. Model identity and actual token-prefix checks still isolate restore compatibility.

These limits are ceilings, not physical reservations. Admission also preserves **20 GB of free SSD space**. Six 80 GB allowances total 480 GB, so a host with about 297 GB currently free cannot promise that all six can simultaneously fill their allowances. A save can be refused when physical space is insufficient even if that model has unused quota. Existing cache data is not cleaned up or moved as part of this configuration change.

Streaming uses transfers of at most **8 MiB** and budgets up to **192 MiB** for snapshot I/O workspace. An 80 GB file does not require an 80 GB RAM buffer, add model context or guarantee an 80 GB snapshot. The current protected launcher allows up to **14 GB decimal** (14,000,000,000 bytes) across runtime-owned processes and preserves a **2,048 MiB** free-RAM floor; the former 10 GB ceiling and 2,304 MiB new-load stop are superseded. Snapshot admission separately requires 704 MiB free before an operation and 512 MiB after a write. These are shared budgets, not pre-reservations. Eight CPU threads and the model presets remain unchanged. No 80 GB snapshot stress test is claimed.

The older 32 GiB (34.36 GB) directory budget and 12 GB file ceiling below are historical. The installed per-model implementation passed all six rolling-cache sequences and all 30 recorded responses. The separate complex-workflow results and limitations are documented under task adherence; cache success does not establish general agent accuracy.



## 2026-12-04 current implementation addendum

The historical export notes below are retained verbatim. Their D:-only path restriction and 768 MiB file ceiling describe the original measured export; those restrictions were superseded by v0.1.2 portable Windows paths and v0.1.4 bounded streaming, respectively. Current generic snapshot policies may set optional per-file and per-model caps and a configurable free-SSD reserve. Omitted or zero values add no policy cap/reserve; physical disk, RAM/workspace and storage-format admission remain enforced. No universal cache-size limit applies. The launcher allows up to **14 GB decimal** across runtime-owned processes and keeps at least **2,048 MiB** free (the former 10 GB ceiling and 2,304 MiB new-load stop are superseded). Native snapshot admission and the application-wide guard are separate controls.

This update adds q4_0 V support to the existing bounded standard adapter and separately compiled q4_0/q4_0 vector decode, plus independent per-model/conversation rolling snapshots through the last stable input prompt part, with input-minus-one fallback. The stable setup remains separate; a tiny different-schema title request cannot replace a valid larger working snapshot. Client namespace hints never replace causal token-prefix or identity/integrity checks. [New Q4 metrics, capture boundaries and validation status](../q4-and-rolling-cache.md).

New standalone fixture sources are test-q4-window-gpu.cpp (32 independent FP64-golden kernel cases), test-rolling-cache.cpp (71 namespace/policy checks), and test-rolling-common-json.cpp (28 checks against the actual wrapper). The [fresh-reboot report](../../benchmarks/rx6800xt/rolling-cache-reboot-2026-12-07.md) records the local server restart test. The rolling fixture accepts a caller-selected scratch directory on any Windows drive. These tests do not imply full 750k context quality or a measured 12 GB restore.

## Historical export notes (retained)


This export contains native C++/HIP changes based on
[`Anbeeld/beellama.cpp` v0.5.1](https://github.com/Anbeeld/beellama.cpp/tree/6e10ebe3a87e712911b7c9e0f9f36d7abd2a3552),
commit `6e10ebe3a87e712911b7c9e0f9f36d7abd2a3552`.
The existing upstream MIT license and copyright notice are preserved in `LICENSE`.

The twelve production changes are already applied directly to this source tree.
The standalone patch artifact cited in earlier export notes is not included in
this repository. Review the applied [server request changes](../../tools/server/server-context.cpp)
and [automatic SSD implementation](../../tools/server/server-auto-ssd.h) here.
Do not reapply an external patch on this branch or replace upstream CMake files
wholesale.

## Included changes

- Opt-in HIP/RDNA2 bounded KVarN attention with FP32 online-softmax merging. It
  retains attention over the complete allocated context; its materialization
  chunk is a scratch-memory bound, not a sliding attention window. The existing
  `GGML_KVARN_RDNA2_WINDOW=1` and `GGML_KVARN_RDNA2_WINDOW_DECODE=1` switches enable
  qualified routes; unsupported shapes retain the existing dispatch behavior.
- A bounded standard-cache adapter for the tested `q4_0` keys with `q3_0` or
  `q3_1` values, head dimension 256, four KV heads and GQA 4. The qualified
  prefill route uses 1,024-key chunks, approximately 4 MiB of K/V staging for
  that shape, instead of staging the full 750k cache in F16. Query counts 1 and
  2 retain the original decode route. The earlier, unqualified 4,096-row
  standard-cache experiment is not exported.
- Opt-in Qwen2 standard-quantized-key centering, selected with
  `LLAMA_QWEN2_K_CENTER_PREFIX`. It preserves the model weights and value cache,
  validates its assumptions and requires context shifting to be disabled.
  This is experimental numerical conditioning, not evidence that every Qwen2
  model becomes coherent with low-bit KV caches. KVarN and Qwen3.5 paths are not
  selected by this option.
- Tool-parser fixes, including preservation of ordinary final text and the
  tested GLM tool-response forms. No configured tool catalogue or private chat
  input is included.
- Native formatter provenance for complete setup, turn and tools-append
  boundaries, and schema-3 incremental SSD state caching. Reuse is validated
  against actual input tokens; tool/template/skill-content changes are soft
  content changes, while model/tokenizer/KV/runtime identity remains strict.
  Hybrid state restores at exact checkpoints rather than attempting an invalid
  partial rewind; supported dense caches may use validated causal-prefix reuse.
- Native cold-model readiness retirement and strict compatibility admission for
  the original seven-model policy or the retained six-model policy.

## Historical local-integration constraints (superseded)

The following paragraphs document the earlier deployed export and are retained as historical scope. They are superseded for the current native server by the 2026-12-07 runtime-default-policy and anonymous-transcript implementation described in [the current SSD scope](../auto-ssd-limitations.md) and [memory archive status](../memory-archive-adapter-status.md):

- It is Windows-specific and restricts owned automatic cache locations to `D:`.
- `server-auto-ssd.h` and `server-auto-ssd-readiness.h` enforce reviewed exact
  model-ID sets. The six published presets match the current qualified set;
  legacy seven-entry admission remains in the source for compatibility. No
  additional model preset or performance result is implied by that legacy path.
- The opt-in policy uses `MSTY_AUTO_SSD_CACHE_POLICY`; process-only
  `MSTY_AUTO_SSD_CACHE_DISABLED=1` takes precedence. No policy containing local
  model paths, credentials or runtime-file facts is distributed here.
- The measured implementation used the limits below. Version 0.1.3 raises the per-snapshot ceiling to **12 GB** (12,000,000,000 bytes), retaining the **34.36 GB** total budget and **2.68 GB** available-RAM reserve beyond the payload. This does not enlarge the model context or waive RAM admission; full 12 GB snapshots have not been benchmarked.
- Schema 3 / `incremental_pre_prompt_v1` permits up to twelve owned snapshots per
  model, a 768 MiB per-file limit, a 32 GiB steady managed-cache limit and one
  bounded transient generation. Snapshot admission requires the estimated file
  bytes plus a 2,560 MiB reserve: a 2 GiB free-RAM floor and 512 MiB operation
  allowance. Hash, identity, token-prefix, lock or resource failure falls back
  to normal prefill. This does not replace an application-wide RAM/CPU guard.
- The normal application's one-click selection, saved presets, skills/persona
  assembly and update blocking were implemented separately in Msty-specific
  application code. They are **not** included or implied by this native export.

No application ASAR, proprietary JavaScript bundle, database, persona text,
configured MCP schema, request payload, GGUF, projector, cache payload, executable
or DLL is included. TheRock/AMD runtime dependencies are not bundled; their own
licenses and compatibility requirements remain separate.

## Build and test material

The project's normal native build remains authoritative. Build an HIP backend
for `gfx1030` using a compatible ROCm/TheRock toolchain and the pinned source;
rebuild dependent components together rather than replacing unrelated backend
libraries across incompatible revisions. [native-source-manifest.json](native-source-manifest.json) records
the source hashes and the four locally deployed module hashes for provenance,
not as a binary distribution or a reproducible-build guarantee.

Eight sanitized C++/CPU test sources plus a synthetic-data generator are under
[`tests/rdna2/`](../../tests/rdna2/). Attention-only timing instrumentation is already applied to the
[KVarN test source](../../tests/test-kvarn.cpp) and is required by the
[RDNA2 window fixture](../../tests/rdna2/test-kvarn-rdna2-window.cpp). The
standalone test-only patch artifact cited in earlier export notes is not
included here; inspect the checked-in sources instead. The timing instrumentation
does not change the runtime. The local out-of-tree CMake include was excluded.

The policy-count fixture creates synthetic tiny GGUF-header and module files in
an explicit short D: test directory and writes `policy-six.json` and
`policy-seven.json`. Those generated policies can be passed to the readiness
and cache-regression fixtures; do not use private production policy files for
public tests. The parser fixture accepts external GLM/Qwen template paths;
model template contents are not bundled. The CPU standard-cache fixture requires
explicit `--runtime-dir` and `--output-dir` paths and loads only `ggml-base.dll`.
The Qwen2 centering fixture takes a binary vector file generated by
`make-synthetic-bias.py --output <explicit-test-path>` and a CPU-backend module
path. Its public data is synthetic; the historical private model-bias vectors
are not exported or represented as reproducible public measurements.

Historical qualification included 360 standard-window GPU cases, 460 CPU
assertions and 156 FP64/golden follow-ups. Of the GPU cases, 144 small-query
decode cases were bit-identical to the original route; 216 exercised bounded
prefill. The original KVarN window fixture separately checked prefill/decode,
masking and exact-tail cases. Count admission, readiness and cache CPU checks
passed before deployment. These are kernel/parser/cache correctness checks,
not model-quality or fully populated 750k throughput claims.

Some public test copies change only fixture paths, include paths or CLI output
locations. Their original and published hashes and those changes are listed in
`public-test-manifest.json`. The sanitized copies were not rerun on a GPU during
publication preparation; historical results apply to the qualified original
sources and deployed modules. Full-system model measurements used private
integration payloads and must be described with that limitation in any report.
