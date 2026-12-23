# Fresh SSD restore (rolling)

![Verified rolling-cache results](rolling-cache.png)

[SVG](rolling-cache.svg) · [JSON](rolling-cache.json) · [Implementation and methods](../../docs/q4-and-rolling-cache.md)

| Model | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |
|---|---:|---:|---:|---:|---:|---|
| Huihui Qwythos | 28,910 | 86 | 45.16 t/s | 105 | 70.06 t/s | N/A |
| PINQWEN | 28,907 | 104 | 57.38 t/s | 62 | 74.10 t/s | N/A |
| Qwen2.5 Instruct | 28,594 | 67 | 11.73 t/s | 42 | 25.61 t/s | N/A |
| Qwythos standard | 28,953 | 140 | 72.46 t/s | 75 | 70.37 t/s | N/A |
| Qwythos Heretic | 29,022 | 131 | 63.90 t/s | 110 | 73.63 t/s | N/A |
| GLM Q4_K_S | 35,571 | 36 | 5.57 t/s | 16 | 21.39 t/s | N/A |

| Model | Weight quant | K / V | CPU peak | System RAM peak | Minimum free RAM | Prior Q4/Q4 VRAM peak | Vision |
|---|---|---|---:|---:|---:|---:|---|
| Huihui Qwythos | Q4_K | q4_0 / q4_0 | 7.0% | 1.23 GB | 3.35 GB | 13.13 GB | Prior vision test passed |
| PINQWEN | Q4_K_S | q4_0 / q4_0 | 7.0% | 1.25 GB | 3.64 GB | 12.85 GB | Prior vision test passed |
| Qwen2.5 Instruct | Q4_K_S | kvarn4 / kvarn4 | 11.0% | 3.21 GB | 4.89 GB | Not measured in this series | Text model |
| Qwythos standard | Q4_K_M | q4_0 / q4_0 | 7.0% | 1.26 GB | 3.57 GB | 13.13 GB | Prior vision test passed |
| Qwythos Heretic | Q4_K_S | q4_0 / q4_0 | 7.0% | 1.27 GB | 3.57 GB | 12.86 GB | Prior vision test passed |
| GLM Q4_K_S | Q4_K_S | kvarn2 / kvarn2 | 11.0% | 0.97 GB | 5.89 GB | Not measured in this series | Text model |

- Actual populated inputs were about 28,000–36,000 tokens; 750k was allocated, not filled.
- Engine-reported prefill includes synchronous snapshot work during prompt processing; these are not isolated GPU compute rates.
- CPU is percent of all 16 logical processors. Eight CPU threads remain configured.
- VRAM figures, where present, are prior verified Q4/Q4 workload peaks, not fresh rolling measurements.
- Full active persona/system instructions, nine skill catalogue entries and 123 tool definitions were included. Skill bodies enter context only when read.
- Each test read one real MCP file result, checkpointed it, survived a title request, reloaded the worker, restored SSD history and recalled its fact. Earlier multi-tool and vision checks remain separate evidence.
- Historical charts and tables are unchanged.
