# 1112 - block-sparse attention for long context (design and first slice)

**Status:** first slice implemented (selector + KV accounting + unit tests), not
wired into the graph or a kernel yet. No speed claim.

## Why this is the primary 500K lever

At 500K populated context, decode reads the KV cache for every generated
token. With the 9B hybrid presets, one token of Q8_0 KV is roughly 70 KB
across the attention layers, so 500K tokens is tens of GB per token of dense
attention reads - far beyond the 16 GB card's bandwidth. The recorded 500K run
(2026-12-16) was CPU-offload-bound and did not complete, so the first problem
is placement; once placement is fixed, attention KV reads are the remaining
wall. Block-sparse attention is the only lever that reduces those reads
instead of making them faster.

## Principle

For each query token, only a subset of KV blocks is attended:

1. **Local window** - the newest `local_blocks` blocks, always kept. This is
   what preserves short-range coherence and makes the scheme safe with a
   rolling cache.
2. **Current block** - the (possibly partially filled) block the query belongs
   to, always kept, because causal attention must see the tokens before the
   query inside its own block.
3. **Scored blocks** - the `top_k_blocks` highest-scoring remaining causal
   blocks. The score comes from the existing indexer infrastructure where the
   model has it (QSA/lightning indexer for qwen4exp and the DSA family), and
   from a cheap proxy (mean-pooled key norm, or the same indexer when weights
   exist) otherwise.

Blocks after the query are never selected, whatever their score. All
attention outputs are still normalized over exactly the selected rows.

## Interface (first slice, implemented)

`src/llama-block-sparse.h`:

- `llama_block_sparse_config { block_size, top_k_blocks, local_blocks, always_current }`
- `llama_block_sparse_selection { n_causal_blocks, blocks[], mask[] }`
- `llama_block_sparse_select(scores, n_blocks, query_pos, cfg)` - deterministic
  (ties break on the lower block id), deduplicated, ascending.
- `llama_block_sparse_kv_rows(n_kv_tokens, cfg, selection)` - the KV rows a
  sparse kernel would read, clamped to the populated cache.

`tests/rdna2/test-block-sparse.cpp` covers: dense fallback when disabled,
causal clamp against a future block with a huge score, local/current window,
top-k with ties, short causal sets, null scores, empty input and the KV-row
accounting.

## Next slices

1. CPU gather path: build the selected-row index tensor from the mask and feed
   it to the existing attention op as a row subset (bit-exact with dense when
   every block is selected).
2. ROCm kernel: reuse the QSA selected-row layout (`qsa_top_k_rows`) so the
   existing KVarN/FA kernels read only selected blocks.
3. Server wiring: per-request config, telemetry (selected blocks, KV rows read,
   acceptance), and a preset field. Default stays dense until the qualification
   below passes.
4. Qualification: exact logit equality with dense attention at
   `top_k_blocks >= n_causal_blocks`; max per-token KLD and top-1 agreement
   against dense at fixed settings; SSSD interaction (drafts verified against
   the sparse target); then 262,144 and 500,000 populated-depth runs with
   prefix reuse, checkpoint save/restore, restart restore and compaction.

## Limits of the first slice

The selector is pure host math and is not wired anywhere, so it changes no
model output and no speed. It fixes the semantics (causality, determinism,
accounting) that the kernel slices must preserve, and gives them a tested
oracle.
