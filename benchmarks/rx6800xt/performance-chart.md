# Observed cache results on RX 6800 XT

![Measured cache observations](performance-chart.png)

[SVG](performance-chart.svg) · [JSON](observations.json) · [14 cache rows](cache-phases.csv) · [Methods](../../docs/measurements.md)

| Model | Vision | Weight quantization | K / V cache | FP16 recent tail | Cold enabled miss, seconds | Fresh SSD restore, seconds | Restore cached / new / generated tokens | Restore VRAM / system RAM peak, GB |
|---|---|---|---|---:|---:|---:|---|---|
| Huihui Qwythos | Tested and passed | Q4_K | q4_0 / q3_1 | 0 | 69.94 | 5.97 | 28704 / 500 / 159 | 12.67 / 1.19 |
| PINQWEN | Tested and passed | Q4_K_S | q4_0 / q3_1 | 0 | 68.44 | 5.44 | 28704 / 466 / 139 | 12.40 / 1.27 |
| Qwen2.5 Instruct | Text model | Q4_K_S | kvarn4 / kvarn3 | 0 | 74.49 | 4.04 | 28445 / 46 / 14 | 14.96 / 1.08 |
| Qwythos standard | Tested and passed | Q4_K_M | q4_0 / q3_1 | 0 | 70.90 | 4.71 | 28730 / 464 / 83 | 12.67 / 1.21 |
| Qwythos Heretic | Tested and passed | Q4_K_S | q4_0 / q3_1 | 0 | 66.41 | 7.78 | 28781 / 503 / 308 | 12.40 / 1.20 |
| GLM Q4_K_S | Text model | Q4_K_S | kvarn2 / kvarn2 | 2048 | 123.37 | 5.22 | 35459 / 39 / 10 | 15.12 / 1.55 |

## Scope

Six accepted enabled-cache misses and six fresh SSD restores used an enabled persona, nine skill catalogue entries and 123 tool definitions. Current SSD-disabled controls are unmeasured. Two supplemental nonce omissions remain in the JSON/CSV, separate from accepted responses. All actual populated prompts were approximately 28,000–36,000 tokens inside a 750,080-token allocation. Earlier tool accuracy in the artwork is a tools-only baseline and was not rerun with the corrected complete setup.

## Capability icons

| Icon | Verified meaning |
|---|---|
| ![Text](icons/text.svg) | Text response observed |
| ![Tools](icons/tools.svg) | Four dependent tool calls passed in the earlier tools-only baseline |
| ![Vision](icons/vision.svg) | Image verification passed for four models |
| ![Reasoning](icons/reasoning.svg) | Separate reasoning output was recorded for four models; absence does not mean inability to reason |

## Additional Q8 long-context qualification

[Q8 long-context qualification report](q8-qualification.md) · [PNG chart](q8-qualification.png) · [JSON data](q8-qualification.json)

The follow-up records three direct 500K load/inference/cache passes and three separate workload checks. It does not change or replace the six-model 750K results above.
