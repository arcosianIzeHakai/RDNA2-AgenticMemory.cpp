# Qwen4 native SSD restart verification

![Native SSD cache component](phase2-native-qwen4-cache-2026-12-11.png)

[SVG chart](phase2-native-qwen4-cache-2026-12-11.svg) | [All sanitized measurements and artifact hashes](phase2-native-qwen4-cache-2026-12-11.json)

**Focused feature verification PASS. Complex workload quality and the Phase 2 >=95% throughput gate are not qualified.**

The same short READY request completed cold and after an owned-server process restart. SSD restored 32,044 tokens; 4 tokens were reprocessed. No tools were executed.

Saved preset:500,000 requested /500,224 allocated context; NGL 99; Q8_0/Q8_0 KV; FA on; b 512 / ub 64; 8 threads; DIO; external PLE lazy; spec none; 134 canonical private tool definitions. Temperature 0.4, top-p 0.95, top-k 20, min-p 0, repeat 1.0, presence/frequency 0, max 32,768; low reasoning with thinking enabled. This records the tested payload, not an inferred different profile.

| Measured request | Cold | SSD restart |
|---|---:|---:|
| Prompt tokens | 32048 | 32048 |
| Cached | 0 | 32044 |
| New | 32048 | 4 |
| Generated | 54 | 54 |
| Prefill tok/s | 391.48680379926896 | 10.565100830681052 |
| Decode tok/s | 44.346751433111294 | 44.37155230945557 |
| Wall seconds | 86.46991510000225 | 3.1447708000014245 |
| first_sse_s | 84.95591849999983 | 1.6227961000004143 |
| first_model_delta_s | 84.9560358000017 | 1.6228898000008485 |
| first_model_text_s | 84.9560358000017 | 1.6228898000008485 |
| first_reasoning_s | 84.9560358000017 | 1.6228898000008485 |
| first_visible_s | 86.12819990000207 | 2.794406400000298 |
| first_tool_s | None | None |

Both responses: 52 reasoning +2 visible tokens, finish stop. No first-tool delta (null). Restart prefill is a 4-token residual component and is not comparable to 32K cold prefill.

| Restore measurement | Value |
|---|---:|
| Operation ms | 749.31 |
| Engine total ms | 634.3538 |
| Logical bytes | 769040192 |
| Physical generation bytes | 769048576 |
| Actual read bytes | 934109184 |
| Read I/O ms | 625.0487 |
| I/O empty ms | 252.7421 |
| Native prepare ms | 324.011 |
| Parser/deserializer ms | 25.649199999932307 |
| Device tensor bytes | 502732192 |
| Device copy ms | 44.754000000000005 |
| Consumer copy ms | 99.08760000008208 |
| Verify ms | 0.0633 |
| Workspace peak bytes | 127098496 |

The parser interval excludes source/tensor API calls and is not CPU-cycle measurement. Hash CPU time is N/R; hash wait 0 does not establish zero hashing cost. Stage intervals overlap. Read1MiB/QD8 and write4MiB/QD1 were selected in this run; prior symmetric raw sweeps do not automatically match.

| Cold saved generation | Logical bytes | Physical bytes | Operation ms | Engine ms | Device export bytes / ms |
|---|---:|---:|---:|---:|---|
| checkpoint_12288 | 233915552 | 233926656 | 128.607 | 120.7819 | 233275392 / 33.58320000000001 |
| checkpoint_16384 | 289834144 | 289845248 | 136.305 | 127.9789 | 288980992 / 37.7762 |
| checkpoint_20480 | 345752736 | 345763840 | 167.612 | 158.8287 | 344686592 / 42.4304 |
| checkpoint_24576 | 401671328 | 401682432 | 219.092 | 209.8488 | 400392192 / 49.01489999999999 |
| checkpoint_28672 | 457589920 | 457601024 | 264.49 | 255.6747 | 456097792 / 50.428099999999986 |
| tools_append | 486381988 | 486391808 | 244.333 | 235.0096 | 484780192 / 52.421800000000005 |
| setup | 635847688 | 635858944 | 295.941 | 286.9096 | 501861792 / 54.755999999999986 |
| rolling | 769040192 | 769048576 | 307.544 | 298.578 | 502732192 / 52.09179999999999 |

Recent-transfer history is bounded; its earliest two checkpoint exports are absent from this ring. Host/unknown tensor-export callback bytes are 0 in retained cold entries; that does not mean there is no CPU framing/checkpoint data.

| Resource observation | Cold | Restart |
|---|---:|---:|
| sample_count | 523 | 133 |
| owned_resident_peak_bytes | 1936068608 | 1501417472 |
| owned_private_commit_peak_bytes | 15226208256 | 15099805696 |
| minimum_windows_available_bytes | 5547741184 | 6509604864 |
| minimum_system_commit_headroom_bytes | 31843119104 | 32174592000 |
| guard_stop_observed | False | False |

Outer qualification reserves2GiB Available and 192 MiB commit headroom. Native I/O retains 512 MiB emergency Available,14GB resident and shared192MiB tickets. Current sampled values passed these measured outer limits; they do not prove OS-wide Phase3 enforcement.

| Earlier stage | Outcome |
|---|---|
| run-20261210T234907Z | CAPTURE_METADATA_FAILURE: JSON metadata boundary type error; capture skipped; interrupted before a completed response. |
| run-20261210T235229Z | RESTORE_CHECKPOINT_ACCOUNTING_FAILURE: Cold capture completed, but retained checkpoint payload was charged to temporary workspace; restore rejected and full prefill fallback completed. |

Recorded HEAD `34bdeb59290068f062639eb2a0ef8ccaa72d633c` had uncommitted changes. The launch did not record a full dirty diff hash; exact tested executable/library hashes and runtime-env hash are in JSON. No immutable full-source provenance is invented.

No archived raw payload, private prompt, persona, tool schema, reasoning, path or credentials are published. All required raw GPU cache folders remain private and retained.

- Single short READY result; no complex tool execution or model-quality pass is inferred.
- One cold request plus one process restart; no repeated 3-size/3-repeat matched raw matrix and no 95% claim.
- Restart prefill rate covers only 4 new tokens; it is not comparable to cold 32,048-token prefill.
- Native engine/stage/operation intervals overlap; do not sum them. Hash CPU time is not recorded; zero hash-wait is not zero hash CPU.
- Actual restore read bytes exceed physical generation length; no one-physical-read claim is made.
- Native512MiB emergency floor/14GBRSS/shared192MiB workspace and outer2GiBAvailable/192MiBcommit-headroom scopes are separate.
- Private prompts, persona, tool schemas, output reasoning, paths, volume IDs and credentials are excluded.
- Loaded binary hashes identify tested artifacts; recorded HEAD has uncommitted changes and is not a complete immutable source pin.

## Later instrumented build: 00:51:10 UTC

This is a separate tested binary, not a rewrite of the first successful component. Its exact module hashes and all cold/restart metrics are retained in JSON.

| Request | Cold | Restart |
|---|---:|---:|
| prompt_tokens | 32048 | 32048 |
| cached_prompt_tokens | 0 | 32044 |
| new_prompt_tokens | 32048 | 4 |
| generated_tokens | 54 | 54 |
| prefill_tokens_per_second | 363.72337380168227 | 10.388881818677651 |
| decode_tokens_per_second | 44.06989651889393 | 45.14838057870002 |
| wall_seconds | 92.48098999999638 | 3.3820497000051546 |
| first_sse_s | 90.95985949999886 | 1.8933055000015884 |
| first_model_delta_s | 90.96075289999862 | 1.8934011000019382 |
| first_model_text_s | 90.96075289999862 | 1.8934011000019382 |
| first_reasoning_s | 90.96075289999862 | 1.8934011000019382 |
| first_visible_s | 92.13871199999994 | 3.045110900005966 |
| first_tool_s | None | None |

| Later native restore field | Value |
|---|---:|
| total_ms | 863.004 |
| logical_bytes | 769040192 |
| physical_bytes | 769048576 |
| read_bytes | 934109184 |
| read_unique_bytes | 769040384 |
| read_reread_bytes | 165060608 |
| read_at_calls | 257039 |
| visit_verified_calls | 95 |
| read_io_ms | 854.8499 |
| native_prepare_ms | 447.353 |
| deserialize_ms | 26.95280000002589 |
| tensor_copy_bytes | 502732192 |
| tensor_copy_ms | 50.25349999999999 |
| copy_ms | 108.64630000008607 |
| verify_ms | 0.0551 |
| hash_leaf_work_wall_sum_ms | 418.32969999999995 |
| hash_cpu_ms | None |
| hash_wait_ms | 0.0 |
| workspace_peak_bytes | 127100016 |
| operation_ms | 972.337 |

| Later resources | Cold | Restart |
|---|---:|---:|
| sample_count | 518 | 143 |
| owned_resident_peak_bytes | 1287004160 | 1462149120 |
| owned_private_commit_peak_bytes | 15228346368 | 15100399616 |
| minimum_windows_available_bytes | 6067097600 | 6771941376 |
| minimum_system_commit_headroom_bytes | 31819743232 | 32177557504 |
| guard_stop_observed | False | False |

Later executable SHA256: `6d05cd00bea54100d6572dbdd6ff987a47bb91e3f5eecdb2ef6f97410362c6b4`. Full loaded DLL pins are in JSON. Its recorded HEAD also has uncommitted changes; no complete launch dirty-diff SHA is available.

First-pass and later-build results are separate observations, not an isolated patch comparison. Metadata/read_at counters absent from the older first-pass instrumentation remain N/R, never backfilled from later runs.

## Same-binary controlled profile pair

Both exact requests used the same CID, existing cache namespace, 134 tools and saved preset. No snapshot edits or fingerprint bypass were performed. Restored logical/physical frame lengths match; the pair receipt does not independently pin a byte-identical snapshot Merkle root.

| Observation | Model TTFT s | Visible TTFT s | Decode tok/s | Restore operation ms | Engine ms | Read I/O ms |
|---|---:|---:|---:|---:|---:|---:|
| buffered-current | 1.84982989999844 | 3.016243400001258 | 44.5666523717027 | 916.159 | 788.4892 | 778.7468 |
| unbuffered-prior | 1.7752975999974296 | 2.942747799999779 | 44.531228994703305 | 856.799 | 736.3665 | 727.0931 |

| Exact per-arm detail | Buffered current | Prior unbuffered profile |
|---|---:|---:|
| logical_bytes | 769040192 | 769040192 |
| physical_bytes | 769048576 | 769048576 |
| read_bytes | 934109184 | 934109184 |
| read_unique_bytes | 769040384 | 769040384 |
| read_reread_bytes | 165060608 | 165060608 |
| read_at_calls | 257039 | 257039 |
| visit_verified_calls | 95 | 95 |
| hash_leaf_work_wall_sum_ms | 419.46059999999983 | 429.77190000000013 |
| hash_cpu_ms | None | None |
| hash_wait_ms | 0.0 | 0.0 |
| native_prepare_ms | 458.368 | 422.31 |
| deserialize_ms | 27.712599999978522 | 25.399900000010234 |
| tensor_copy_bytes | 502732192 | 502732192 |
| tensor_copy_ms | 51.246400000000015 | 45.66259999999997 |
| copy_ms | 117.11440000008538 | 102.70690000008165 |
| verify_ms | 0.0572 | 0.0606 |
| workspace_peak_bytes | 127100016 | 127100016 |
| trace.io_requests | 3564 | 892 |
| trace.io_empty_ms | 178.11030000000005 | 325.99120000000005 |
| trace.io_submit_api_ms | 39.86390000000005 | 23.657399999999992 |
| trace.io_completion_wait_ms | 559.3467999999998 | 377.2017999999995 |
| trace.error_mutex_acquisitions | 771701 | 771700 |
| trace.error_mutex_wait_ms | 18.530299999970513 | 18.128599999971232 |
| trace.mean_outstanding | 6.032659909485347 | 4.016421143317148 |
| trace.peak_outstanding | 8 | 8 |

| Pair resource observations | Buffered current | Prior unbuffered profile |
|---|---:|---:|
| sample_count | 107 | 107 |
| owned_resident_peak_bytes | 1553362944 | 1272582144 |
| owned_private_commit_peak_bytes | 15099838464 | 15099236352 |
| minimum_windows_available_bytes | 6950031360 | 6825951232 |
| minimum_system_commit_headroom_bytes | 32151740416 | 32149377024 |
| guard_stop_observed | False | False |

**Original profile generations restored byte-exact: True.** File hashes before/after are retained; raw profile contents and identifiers remain private.

- One ordered pair only; not randomized/repeated, no causal profile speedup claim or95% acceptance.
- Both read and write profiles change: buffered256KiB/QD8 +unbuffered2MiB/QD8 versus unbuffered1MiB/QD8 +unbuffered4MiB/QD1.
- Same exact wire request/CID/cache namespace and restored frame lengths; no manual snapshot edits or fingerprint bypass. Byte-identical snapshot root was not independently captured in the pair receipt.
- read_at_calls is API-call count, not physical disk request count. Hash leaf work is summed worker wall time, not thread CPU time.
- Later engine/metadata batching candidate is not tested by these receipts.

All per-request timing fields (including first SSE, model, reasoning, visible and absent tool delta), token usage, native phases, resources and binary pins for both arms are retained in JSON. No later batching candidate result is inferred.
