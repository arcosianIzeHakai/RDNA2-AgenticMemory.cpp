# Native Q8 state I/O: CPU diagnostic

Three-repeat CPU native KV-memory serialization/parser/commit diagnostic versus independent framed-access raw I/O; not loaded-model, GPU or context C API.

**Phase 2 acceptance remains open.** Every native round trip passed exact readback.

| Size | Direction | Native median MB/s | Raw median MB/s | Median ratio |
| --- | --- | ---: | ---: | ---: |
| 107,163,648 B | save | 2,470.347 | 2,851.181 | 86.64% |
| 107,163,648 B | restore | 2,287.563 | 2,679.574 | 85.37% |
| 1,071,538,176 B | save | 2,683.156 | 2,841.022 | 94.44% |
| 1,071,538,176 B | restore | 2,815.544 | 3,155.037 | 89.24% |
| 3,214,598,144 B | save | 2,680.980 | 2,557.050 | 104.85% |
| 3,214,598,144 B | restore | 2,895.760 | 3,145.751 | 92.05% |

- Medians describe diagnostics; final acceptance requires every matched sample plus all integration gates.
- First-write outliers retained. Separate native and raw processes; not an interleaved causal experiment.
- A median ratio above 100% reflects separate measured runs; it does not establish throughput above a physical drive ceiling.
- Same initialized Q8 seed and entropy; raw buffer phase resets differ from native tensor phase resets.
- Native wall includes actual serializer, parser, verified copy and logical commit. Raw omits those operations.
- Hash worker wall sums overlap I/O; they are neither CPU time nor additive critical-path durations.
- Short finite samples do not qualify sustained thermal/SLC behavior.
- Default-chunk accounting, public/manual file paths and real GPU/archive matrix remain open.

[PNG](phase2-native-state-2026-12-11.png) | [SVG](phase2-native-state-2026-12-11.svg) | [All samples, stages and source pins](phase2-native-state-2026-12-11.json)
