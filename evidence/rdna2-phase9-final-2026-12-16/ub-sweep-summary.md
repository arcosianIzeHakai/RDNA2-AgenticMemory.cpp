# ub/b sweep summary

Prefill = prefill-heavy request tok/s; decode = decode-heavy request tok/s (128 tokens).
Each cell is the mean over its valid samples (n = sweep + rerun).
`dnf` = does not fit (OOM/launch failure/503/server exit), `-` = not run/skipped.

| model | ctx | ub64-b512 | ub128-b512 | ub512-b512 | ub512-b2048 | winner | gain | change |
| --- | ---: | --- | --- | --- | --- | --- | ---: | --- |
| B1-9B.Q8_0.gguf | 262144 | 878.3 / 52.6 (n=2) | 618.4 / 52.3 (n=1) | 1169.2 / 52.6 (n=2) | 1203.6 / 52.7 (n=2) | ub512-b512 | +33.1% | CHANGE |
| DeepSeek-V4-Pro-Qwen3.5-9B-Tema_Q-Abliterated.Q8_0.gguf | 262144 | 875.5 / 52.6 (n=2) | 678.1 / 52.5 (n=1) | 1175.4 / 52.7 (n=2) | 681.0 / 52.2 (n=1) | ub512-b512 | +34.3% | CHANGE |
| DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-q8_0.gguf | 262144 | 848.1 / 52.4 (n=2) | 632.0 / 52.2 (n=1) | 1036.2 / 52.4 (n=2) | 1147.7 / 52.4 (n=2) | ub512-b2048 | +35.3% | CHANGE |
| DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf | 262144 | 861.4 / 52.7 (n=2) | 664.2 / 52.0 (n=1) | 1019.4 / 52.5 (n=2) | 1202.3 / 52.4 (n=2) | ub512-b2048 | +39.6% | CHANGE |
| DeepSeek-V4-Pro-Qwen3.5-9B.Q8_0.gguf | 262144 | 876.6 / 52.5 (n=2) | 1149.7 / 52.8 (n=2) | 670.5 / 52.0 (n=1) | 659.6 / 52.0 (n=1) | ub128-b512 | +31.1% | CHANGE |
| empero-ai_Qwythos-9B-v2-Q8_0.gguf | 500000 | 229.5 / 13.3 (n=2) | 351.6 / 9.9 (n=1) | 761.5 / 13.6 (n=2) | 764.6 / 13.6 (n=2) | ub512-b512 | +231.8% | CHANGE |
| Gliese-Qwen3.5-9B-Abliterated-Caption.Q8_0.gguf | 262144 | 879.0 / 46.0 (n=2) | 624.0 / 51.9 (n=1) | 1176.1 / 52.2 (n=2) | 1203.1 / 52.3 (n=2) | ub512-b512 | +33.8% | CHANGE |
| Huihui-Ornith-1.5-9B-abliterated.Q8_0.gguf | 262144 | 870.6 / 52.4 (n=2) | 651.4 / 52.1 (n=1) | 1177.6 / 52.4 (n=2) | 605.8 / 52.1 (n=1) | ub512-b512 | +35.3% | CHANGE |
| Huihui-Qwen3.5-9B-abliterated.Q8_0.gguf | 262144 | 882.1 / 52.2 (n=2) | 634.9 / 49.2 (n=1) | 1642.6 / 50.2 (n=2) | 1697.4 / 52.7 (n=2) | ub512-b2048 | +92.4% | CHANGE |
| Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf | 131072 | 581.4 / 70.3 (n=2) | 212.9 / 0.5 (n=1) | 1285.8 / 41.5 (n=2) | 1942.9 / 70.3 (n=2) | ub512-b2048 | +234.2% | CHANGE |
| MiMo-V2.6-Distill-Qwen-9B-Q8_0.gguf | 262144 | dnf | - | - | - | - |  |  |
| omnicoder-9b-q8_0.gguf | 262144 | dnf | - | - | - | - |  |  |
| OpenSCAD-Code-Qwen3.5-Preview.Q8_0.gguf | 262144 | dnf | - | - | - | - |  |  |
| ornith-1.0-9b-Q8_0.gguf | 262144 | 1091.5 / 52.8 (n=2) | 1346.3 / 52.3 (n=1) | 1641.2 / 52.5 (n=2) | 1496.0 / 52.9 (n=2) | ub512-b512 | +50.4% | CHANGE |
| Ornith-1.5-9B-uncensored.Q8_0.gguf | 262144 | 1074.5 / 52.9 (n=2) | dnf | - | - | ub64-b512 | +0.0% |  |
| ornith-9b-mtp-kl-Q8_0.gguf | 262144 | 826.8 / 50.7 (n=2) | 1320.2 / 52.7 (n=2) | 1545.1 / 17.8 (n=1) | 666.8 / 52.0 (n=1) | ub128-b512 | +59.7% | CHANGE |
| Qwen3.5-9B-abliterated.Q8_0.gguf | 262144 | 855.2 / 52.2 (n=2) | 664.4 / 52.0 (n=1) | 1170.4 / 52.6 (n=2) | 1677.6 / 52.5 (n=2) | ub512-b2048 | +96.2% | CHANGE |
| Qwen3.5-9B-Claude-3xMerge-UNCENSORED-heretic.Q8_0.gguf | 500000 | 231.4 / 14.2 (n=2) | 402.6 / 13.5 (n=1) | 744.5 / 14.0 (n=2) | 844.5 / 14.1 (n=2) | ub512-b2048 | +264.9% | CHANGE |
| Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED.Q8_0.gguf | 262144 | 1101.3 / 52.9 (n=2) | 1302.1 / 52.5 (n=1) | 1653.9 / 52.8 (n=2) | 1687.8 / 52.7 (n=2) | ub512-b512 | +50.2% | CHANGE |
| Qwen3.5-9B-Coder.Q8_0.gguf | 262144 | 1009.0 / 52.8 (n=2) | 1283.0 / 52.8 (n=1) | 1654.7 / 52.7 (n=2) | 1291.2 / 52.9 (n=1) | ub512-b512 | +64.0% | CHANGE |
| Qwen3.5-9B-Heretic-Q8_0.gguf | 262144 | 1108.7 / 52.8 (n=2) | 1284.5 / 52.9 (n=1) | 1657.8 / 52.7 (n=2) | 1290.0 / 52.6 (n=1) | ub512-b512 | +49.5% | CHANGE |
| Qwen3.5-9B-Kimi-k3-Distilled.Q8_0.gguf | 262144 | 1133.7 / 52.8 (n=2) | 1294.0 / 52.8 (n=1) | 1649.5 / 52.9 (n=2) | 1262.2 / 52.8 (n=1) | ub512-b512 | +45.5% | CHANGE |
| Qwen3.5-9B-Q8_0-SINQ-w32-s1.gguf | 262144 | 1109.1 / 51.0 (n=2) | 1155.5 / 51.0 (n=1) | 567.7 / 51.0 (n=2) | 1380.5 / 51.1 (n=2) | ub512-b2048 | +24.5% | CHANGE |
| Qwen3.5-9B.Q8_0.gguf | 262144 | 1011.7 / 52.9 (n=2) | 1293.4 / 52.4 (n=1) | 1667.4 / 52.7 (n=2) | 1639.2 / 52.9 (n=1) | ub512-b512 | +64.8% | CHANGE |
| Qwen3.8-9B-Distill-Heretic-Uncensored-Q8_0.gguf | 262144 | 967.7 / 52.8 (n=2) | 1289.2 / 52.5 (n=1) | 1435.8 / 52.7 (n=2) | 1698.6 / 52.9 (n=2) | ub512-b2048 | +75.5% | CHANGE |
| Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf | 262144 | 988.5 / 78.8 (n=2) | 1129.1 / 78.2 (n=1) | 1163.3 / 78.7 (n=2) | 1254.3 / 78.8 (n=2) | ub512-b2048 | +26.9% | CHANGE |
| Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf | 262144 | 991.0 / 52.9 (n=2) | 1286.3 / 52.8 (n=1) | 1666.1 / 52.7 (n=2) | 1200.5 / 52.7 (n=1) | ub512-b512 | +68.1% | CHANGE |
| Qwen3.8-9B-heretic-uncensored.Q8_0.gguf | 262144 | 1138.9 / 52.9 (n=2) | 1303.2 / 52.9 (n=1) | 1641.3 / 52.9 (n=2) | 1471.8 / 52.8 (n=2) | ub512-b512 | +44.1% | CHANGE |
| Qwen3.8-9B-Q8_0.gguf | 262144 | 1054.0 / 52.9 (n=2) | 1348.7 / 52.5 (n=1) | 1361.5 / 52.8 (n=2) | 1625.6 / 52.8 (n=2) | ub512-b2048 | +54.2% | CHANGE |
| qwen35-9b-Q8_0.gguf | 262144 | 953.5 / 52.7 (n=2) | 1348.7 / 52.8 (n=1) | 1454.4 / 52.7 (n=2) | 1516.2 / 52.7 (n=2) | ub512-b2048 | +59.0% | CHANGE |
| Qwythos-9B-Claude-Mythos-5-1M-uncensored-heretic-Q8_0.gguf | 500000 | 224.3 / 13.4 (n=2) | 364.5 / 13.6 (n=1) | 748.0 / 13.5 (n=2) | 805.5 / 13.6 (n=2) | ub512-b2048 | +259.2% | CHANGE |
| ZoomGain-9B-Q8_0.gguf | 262144 | 1148.8 / 52.8 (n=2) | 1350.0 / 52.7 (n=1) | 1656.5 / 52.5 (n=2) | 1534.4 / 52.7 (n=1) | ub512-b512 | +44.2% | CHANGE |
| Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf | 262144 | 834.1 / 79.2 (n=2) | 1087.6 / 80.0 (n=1) | 1291.8 / 79.7 (n=2) | 1301.2 / 79.6 (n=2) | ub512-b512 | +54.9% | CHANGE |
| llama3-1_8b_mlfoundations-dev-stackexchange_reverseengineering.Q8_0.gguf | 131072 | 486.2 / 48.8 (n=2) | 612.2 / 48.9 (n=1) | 725.3 / 48.8 (n=2) | 732.5 / 48.8 (n=1) | ub512-b512 | +49.2% | CHANGE |
| Moon-Beam-2-8B-A1B-RP-Q8_0.gguf | 131072 | 2189.6 / 187.0 (n=2) | 2530.2 / 187.3 (n=1) | 3069.2 / 189.9 (n=2) | 3536.5 / 187.1 (n=2) | ub512-b2048 | +61.5% | CHANGE |
| Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf | 500000 | dnf | - | - | - | - |  |  |
