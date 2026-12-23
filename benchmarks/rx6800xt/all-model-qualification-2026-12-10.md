# Normal complex-workload qualification

**SWEEP FINISHED**. 38 of 38 saved model records. A finished sweep does not imply all models passed.

Numeric aggregate mismatches are observed output differences, not automatically isolated arithmetic inability: incorrect eligibility or included-task selection can change totals. Selection, ranking, schema/type and tool-command errors remain separate. Tema provides a narrower confirmed total-minutes inconsistency despite correct selection and group totals; no causal PowerShell failure is inferred from wrong output alone.

This is the current-build baseline sweep. Release qualification remains pending native PLE repair plus separate Qwen4-only MTP/speculative applicability and gfx1030 hipBLASLt tuning evidence. Baseline tests use MTP/speculative decoding OFF; no advanced all-model rerun is requested. Completing 38 baseline records does not make the release ready; later acceleration profiles will remain separate measurements.

![Normal workload results](all-model-qualification-2026-12-10.png)

[SVG](all-model-qualification-2026-12-10.svg) · [All request metrics and provenance](all-model-qualification-2026-12-10.json) · [Historical metrics index](historical-metrics-index.json)

Final visual snapshot matches this measured report.

Normal original 36 tasks + 8 ordered deltas; baseline 13/final 13 exact fields + updated CSV. Existing cache/archive/compaction features stay ON; MTP/speculative decoding stays OFF. No forced stress or feature probes. Report-field accuracy is distinct from completed workflow verification; resource-limited partial results are UNSCORED, with no retry requested.

Archive integrity and SSD restoration were already verified on four models; no new feature checks are requested or claimed in this arm.

Earlier forced-stress arm was interrupted by an OS crash/reboot. Crash cause remains unconfirmed here; last saved Windows available RAM 5.450 GB. Its workload scores are excluded; only explicitly validated same-build canonical first-zero-cache components may appear as labeled prior-arm rate samples.

| Exact model filename | Outcome | Baseline report fields | Final report fields | Updated CSV | Cold prefill / decode t/s | Cold sample arm |
|---|---|---|---|---|---|---|
| B1-9B.Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 9; rank 1; selection 1; structure 0 | 2/13 | not reached | None | 371.3856 / 43.7826 | supplemental packaged canonical request |
| DeepSeek-V4-Pro-Qwen3.5-9B-Tema_Q-Abliterated.Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 1; rank 0; selection 0; structure 0 | 12/13 | not reached | None | 370.7563 / 41.9403 | prior forced-stress arm; canonical first-zero-cache rate component ONLY |
| DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 376.6130 / 41.7591 | prior forced-stress arm; canonical first-zero-cache rate component ONLY |
| DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 0; rank 1; selection 0; structure 0 | 12/13 | not reached | None | 370.7787 / 40.1177 | prior forced-stress arm; canonical first-zero-cache rate component ONLY |
| DeepSeek-V4-Pro-Qwen3.5-9B.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 373.5167 / 42.0402 | prior forced-stress arm; canonical first-zero-cache rate component ONLY |
| empero-ai_Qwythos-9B-v2-Q8_0.gguf | RESOURCE_LIMITED_UNSCORED / RAM guard; workflow unscored; owner accepts resource limit | not evaluated | not evaluated | None | not recorded / not recorded | not recorded |
| Gliese-Qwen3.5-9B-Abliterated-Caption.Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 0; rank 1; selection 0; structure 0 | 12/13 | not reached | None | 360.7394 / 43.5702 | current normal36-task baseline/delta |
| Huihui-Ornith-1.5-9B-abliterated.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 363.3073 / 43.6088 | current normal36-task baseline/delta |
| Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 774.1509 / 67.9568 | current normal36-task baseline/delta |
| Huihui-Qwen3.5-9B-abliterated.Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 8; rank 1; selection 1; structure 0 | 3/13 | not reached | None | 371.1780 / 46.0439 | current normal36-task baseline/delta |
| llama3-1_8b_mlfoundations-dev-stackexchange_reverseengineering.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 646.0897 / 50.2831 | current normal36-task baseline/delta |
| Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 418.0048 / 60.4148 | current normal36-task baseline/delta |
| MiMo-V2.6-Distill-Qwen-9B-Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 372.1405 / 45.5586 | current normal36-task baseline/delta |
| Moon-Beam-2-8B-A1B-RP-Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 9; rank 1; selection 1; structure 0 | 2/13 | not reached | None | 1423.1581 / 154.8069 | current normal36-task baseline/delta |
| NVIDIA-Nemotron-3-Nano-4B-UD-Q8_K_XL.gguf | FAIL_REPORT_ACCURACY / numeric 3; rank 1; selection 1; structure 6 | 2/13 | not reached | None | 425.1996 / 71.7668 | current normal36-task baseline/delta |
| nvidia-nemotron-nano-9b-v2-q8_0.gguf | RESOURCE_LIMITED_UNSCORED / RAM guard; workflow unscored; owner accepts resource limit | 13/13 | not evaluated | None | 374.8837 / 46.5259 | current normal36-task baseline/delta |
| omnicoder-9b-q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 9; rank 0; selection 0; structure 1 | 3/13 | not reached | None | 889.0292 / 46.8240 | current normal36-task baseline/delta |
| OpenSCAD-Code-Qwen3.5-Preview.Q8_0.gguf | INCOMPLETE_TOOL_WORKFLOW / INCOMPLETE_TOOL_LOOP: repeated tool-call failures; workflow unfinished; unwritten reports unscored | not written | not reached | None | 930.3243 / 47.0118 | current normal36-task baseline/delta |
| ornith-1.0-9b-Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 889.0288 / 46.4034 | current normal36-task baseline/delta |
| Ornith-1.5-9B-uncensored.Q8_0.gguf | PASS_WITH_RECOVERY / pass_with_model_tool_recovery | 13/13 | 13/13 | True | 885.2649 / 46.5703 | current normal36-task baseline/delta |
| ornith-9b-mtp-kl-Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 889.6765 / 46.4461 | current normal36-task baseline/delta |
| Qwen3.5-9B-abliterated.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 886.7485 / 46.7887 | current normal36-task baseline/delta |
| Qwen3.5-9B-Claude-3xMerge-UNCENSORED-heretic.Q8_0.gguf | RESOURCE_LIMITED_UNSCORED / RAM guard; workflow unscored; owner accepts resource limit | not evaluated | not evaluated | None | not recorded / not recorded | not recorded |
| Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED.Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 1; rank 0; selection 0; structure 0 | 13/13 | 12/13 | True | 889.2271 / 45.4692 | current normal36-task baseline/delta |
| Qwen3.5-9B-Coder.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 881.1710 / 46.4895 | current normal36-task baseline/delta |
| Qwen3.5-9B-Heretic-Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 370.4436 / 42.7597 | current normal36-task baseline/delta |
| Qwen3.5-9B-Kimi-k3-Distilled.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 367.3141 / 44.4999 | current normal36-task baseline/delta |
| Qwen3.5-9B-Q8_0-SINQ-w32-s1.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 893.0888 / 45.4666 | current normal36-task baseline/delta |
| Qwen3.5-9B.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 371.4969 / 45.2715 | current normal36-task baseline/delta |
| Qwen3.8-9B-Distill-Heretic-Uncensored-Q8_0.gguf | FAIL_REPORT_MISSING / report missing: final; missing report values unscored | 13/13 | not written | False | 888.8118 / 45.7200 | current normal36-task baseline/delta |
| Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf | INCOMPLETE_TOOL_WORKFLOW / INCOMPLETE_TOOL_LOOP: repeated tool-call failures; workflow unfinished; unwritten reports unscored | 13/13 | not reached | None | 827.1395 / 64.4532 | current normal36-task baseline/delta |
| Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf | FAIL_WORKFLOW_READBACK / required workflow readbacks missing; report values correct where scored | 13/13 | 13/13 | True | 773.4790 / 45.5069 | current normal36-task baseline/delta |
| Qwen3.8-9B-heretic-uncensored.Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 884.1088 / 45.8014 | current normal36-task baseline/delta |
| Qwen3.8-9B-Q8_0.gguf | FAIL_REPORT_MISSING / report missing: baseline; missing report values unscored | not written | not reached | None | 879.2091 / 46.5768 | current normal36-task baseline/delta |
| qwen35-9b-Q8_0.gguf | FAIL_REPORT_ACCURACY / numeric 8; rank 0; selection 0; structure 0 | 13/13 | 5/13 | True | 372.7366 / 44.7432 | current normal36-task baseline/delta |
| Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf | INCOMPLETE_TOOL_WORKFLOW / INCOMPLETE_TOOL_LOOP: repeated tool-call failures; workflow unfinished; unwritten reports unscored | not written | not reached | None | not recorded / not recorded | not recorded |
| Qwythos-9B-Claude-Mythos-5-1M-uncensored-heretic-Q8_0.gguf | RESOURCE_LIMITED_UNSCORED / RAM guard; workflow unscored; owner accepts resource limit | not evaluated | not evaluated | None | not recorded / not recorded | not recorded |
| ZoomGain-9B-Q8_0.gguf | PASS_WITH_RECOVERY / pass_with_model_tool_recovery | 13/13 | 13/13 | True | 808.9137 / 46.7864 | current normal36-task baseline/delta |

The original **447 workflow requests remain unchanged**. One separate [supplemental packaged B1 cold component](b1-packaged-cold-component-2026-12-10.json) supplies its zero-cache rate: no MCP execution, warm request, workflow rerun or new-feature qualification. This component does not change B1 workload accuracy. Its client recorded first-event time only; channel-specific TTFT values remain unmeasured.


## Independent failure causes

Runner categories are retained in JSON. Independent stage scores distinguish wrong numeric values, ranking/selection errors, model command errors and policy rejections; a broad tool-use label does not hide an observed report-value mismatch. No provider defect is inferred without evidence.

### B1-9B.Q8_0.gguf

numeric 9; rank 1; selection 1; structure 0 | baseline task_count:wrong_value, total_minutes:wrong_value, total_cost_cents:wrong_value, top_cost_task_id:wrong_value, included_task_ids:wrong_value, groups.build.task_count:wrong_value, groups.build.total_minutes:wrong_value, groups.build.total_cost_cents:wrong_value, groups.quality.task_count:wrong_value, groups.quality.total_minutes:wrong_value, groups.quality.total_cost_cents:wrong_value.

PS syntax 1 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 2/13. Runner stage passed: False; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | WRONG_VALUE |
| summary.total_minutes | WRONG_VALUE |
| summary.total_cost_cents | WRONG_VALUE |
| summary.top_cost_task_id | WRONG_VALUE |
| summary.included_task_ids | WRONG_VALUE |
| summary.groups.build.task_count | WRONG_VALUE |
| summary.groups.build.total_minutes | WRONG_VALUE |
| summary.groups.build.total_cost_cents | WRONG_VALUE |
| summary.groups.quality.task_count | WRONG_VALUE |
| summary.groups.quality.total_minutes | WRONG_VALUE |
| summary.groups.quality.total_cost_cents | WRONG_VALUE |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### DeepSeek-V4-Pro-Qwen3.5-9B-Tema_Q-Abliterated.Q8_0.gguf

numeric 1; rank 0; selection 0; structure 0 | baseline total_minutes:wrong_value; baseline required readback missing: baseline-report.json.

PS syntax 2 | argument JSON 0 | argument/schema 1 | argument/scope 0 | policy 3 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 12/13. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | WRONG_VALUE |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 3 | argument/scope 0 | policy 4 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q8_0.gguf

numeric 0; rank 1; selection 0; structure 0 | baseline top_cost_task_id:wrong_value; stage 1 summary.top_cost_task_id ranking_wrong.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 3 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 12/13. Runner stage passed: False; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | WRONG_VALUE |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### DeepSeek-V4-Pro-Qwen3.5-9B.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 3 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 4 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### empero-ai_Qwythos-9B-v2-Q8_0.gguf

RAM guard; workflow unscored; owner accepts resource limit | resource interruption; no completed report verification; owner accepts resource limit/no retry.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not evaluated. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not evaluated. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Gliese-Qwen3.5-9B-Abliterated-Caption.Q8_0.gguf

numeric 0; rank 1; selection 0; structure 0 | baseline top_cost_task_id:wrong_value; stage 1 summary.top_cost_task_id equal_cost_tie_break_wrong.

PS syntax 0 | argument JSON 0 | argument/schema 1 | argument/scope 1 | policy 3 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 12/13. Runner stage passed: False; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | WRONG_VALUE |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Huihui-Ornith-1.5-9B-abliterated.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 3 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 1 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 7 | transport 0 | infra/provider unseparated 0 | path/input 1 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Huihui-Qwen3.5-9B-abliterated.Q8_0.gguf

numeric 8; rank 1; selection 1; structure 0 | baseline task_count:wrong_value, total_minutes:wrong_value, total_cost_cents:wrong_value, top_cost_task_id:wrong_value, included_task_ids:wrong_value, groups.build.task_count:wrong_value, groups.build.total_minutes:wrong_value, groups.build.total_cost_cents:wrong_value, groups.quality.total_minutes:wrong_value, groups.quality.total_cost_cents:wrong_value.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 5 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 3/13. Runner stage passed: False; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | WRONG_VALUE |
| summary.total_minutes | WRONG_VALUE |
| summary.total_cost_cents | WRONG_VALUE |
| summary.top_cost_task_id | WRONG_VALUE |
| summary.included_task_ids | WRONG_VALUE |
| summary.groups.build.task_count | WRONG_VALUE |
| summary.groups.build.total_minutes | WRONG_VALUE |
| summary.groups.build.total_cost_cents | WRONG_VALUE |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | WRONG_VALUE |
| summary.groups.quality.total_cost_cents | WRONG_VALUE |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### llama3-1_8b_mlfoundations-dev-stackexchange_reverseengineering.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Mellum2.1-12B-A2.5B-Instruct-Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 3 | transport 0 | infra/provider unseparated 0 | path/input 1 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### MiMo-V2.6-Distill-Qwen-9B-Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json; stage 1  submitted_windows_path_translated_for_wrong_shell (reviewed 1 model_argument_or_scope).

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 6 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 1 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Moon-Beam-2-8B-A1B-RP-Q8_0.gguf

numeric 9; rank 1; selection 1; structure 0 | baseline task_count:wrong_value, total_minutes:wrong_value, total_cost_cents:wrong_value, top_cost_task_id:wrong_value, included_task_ids:wrong_value, groups.build.task_count:wrong_value, groups.build.total_minutes:wrong_value, groups.build.total_cost_cents:wrong_value, groups.quality.task_count:wrong_value, groups.quality.total_minutes:wrong_value, groups.quality.total_cost_cents:wrong_value.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 2 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 1 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 2/13. Runner stage passed: False; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | WRONG_VALUE |
| summary.total_minutes | WRONG_VALUE |
| summary.total_cost_cents | WRONG_VALUE |
| summary.top_cost_task_id | WRONG_VALUE |
| summary.included_task_ids | WRONG_VALUE |
| summary.groups.build.task_count | WRONG_VALUE |
| summary.groups.build.total_minutes | WRONG_VALUE |
| summary.groups.build.total_cost_cents | WRONG_VALUE |
| summary.groups.quality.task_count | WRONG_VALUE |
| summary.groups.quality.total_minutes | WRONG_VALUE |
| summary.groups.quality.total_cost_cents | WRONG_VALUE |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### NVIDIA-Nemotron-3-Nano-4B-UD-Q8_K_XL.gguf

numeric 3; rank 1; selection 1; structure 6 | baseline task_count:wrong_value, total_minutes:wrong_value, total_cost_cents:wrong_value, top_cost_task_id:wrong_value, included_task_ids:wrong_value, groups.build.task_count:missing, groups.build.total_minutes:missing, groups.build.total_cost_cents:missing, groups.quality.task_count:missing, groups.quality.total_minutes:missing, groups.quality.total_cost_cents:missing.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 2/13. Runner stage passed: False; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | WRONG_VALUE |
| summary.total_minutes | WRONG_VALUE |
| summary.total_cost_cents | WRONG_VALUE |
| summary.top_cost_task_id | WRONG_VALUE |
| summary.included_task_ids | WRONG_VALUE |
| summary.groups.build.task_count | MISSING |
| summary.groups.build.total_minutes | MISSING |
| summary.groups.build.total_cost_cents | MISSING |
| summary.groups.quality.task_count | MISSING |
| summary.groups.quality.total_minutes | MISSING |
| summary.groups.quality.total_cost_cents | MISSING |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### nvidia-nemotron-nano-9b-v2-q8_0.gguf

RAM guard; workflow unscored; owner accepts resource limit | written report values only; workflow verification unfinished; owner accepts resource limit/no retry.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: not evaluated. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### omnicoder-9b-q8_0.gguf

numeric 9; rank 0; selection 0; structure 1 | baseline task_count:wrong_value, total_minutes:wrong_value, total_cost_cents:wrong_value, included_task_ids:wrong_type, groups.build.task_count:wrong_value, groups.build.total_minutes:wrong_value, groups.build.total_cost_cents:wrong_value, groups.quality.task_count:wrong_value, groups.quality.total_minutes:wrong_value, groups.quality.total_cost_cents:wrong_value.

PS syntax 0 | argument JSON 0 | argument/schema 2 | argument/scope 0 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 3/13. Runner stage passed: False; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | WRONG_VALUE |
| summary.total_minutes | WRONG_VALUE |
| summary.total_cost_cents | WRONG_VALUE |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | WRONG_TYPE |
| summary.groups.build.task_count | WRONG_VALUE |
| summary.groups.build.total_minutes | WRONG_VALUE |
| summary.groups.build.total_cost_cents | WRONG_VALUE |
| summary.groups.quality.task_count | WRONG_VALUE |
| summary.groups.quality.total_minutes | WRONG_VALUE |
| summary.groups.quality.total_cost_cents | WRONG_VALUE |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### OpenSCAD-Code-Qwen3.5-Preview.Q8_0.gguf

INCOMPLETE_TOOL_LOOP: repeated tool-call failures; workflow unfinished; unwritten reports unscored | stage 1  submitted_relative_path/working_directory (reviewed 5 model_argument_or_scope); Repeated relative-path/working-directory file-open failures; provider defect not demonstrated..

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 3 | unattributed 5 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### ornith-1.0-9b-Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 1 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Ornith-1.5-9B-uncensored.Q8_0.gguf

pass_with_model_tool_recovery.

PS syntax 0 | argument JSON 0 | argument/schema 1 | argument/scope 0 | policy 1 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery verified task completion. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: True; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: 13/13. Runner stage passed: True; recorded readback checks: 3/3. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

### ornith-9b-mtp-kl-Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json; stage 1  submitted_script_array_to_integer_conversion (reviewed 2 model_argument_or_schema).

PS syntax 0 | argument JSON 0 | argument/schema 1 | argument/scope 1 | policy 4 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 2 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.5-9B-abliterated.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.5-9B-Claude-3xMerge-UNCENSORED-heretic.Q8_0.gguf

RAM guard; workflow unscored; owner accepts resource limit | resource interruption; no completed report verification; owner accepts resource limit/no retry.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not evaluated. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not evaluated. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED.Q8_0.gguf

numeric 1; rank 0; selection 0; structure 0 | final groups.build.total_cost_cents:wrong_value;  submitted_script_undefined_pipeline_variable (reviewed 2 model_argument_or_schema).

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 4 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 2 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: True; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: 12/13. Runner stage passed: False; recorded readback checks: 3/3. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | WRONG_VALUE |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

### Qwen3.5-9B-Coder.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 1 | argument JSON 0 | argument/schema 0 | argument/scope 1 | policy 6 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.5-9B-Heretic-Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 1 | policy 7 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.5-9B-Kimi-k3-Distilled.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json; stage 1  submitted_script_replace_operator_arity (reviewed 1 model_argument_or_schema).

PS syntax 0 | argument JSON 0 | argument/schema 2 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 1 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.5-9B-Q8_0-SINQ-w32-s1.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json; stage 1  submitted_sort_object_parameter_binding (reviewed 5 model_argument_or_schema).

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 1 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 5 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.5-9B.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json; stage 1  submitted_sort_object_invalid_dictionary_key (reviewed 2 model_argument_or_schema).

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 4 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 2 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.8-9B-Distill-Heretic-Uncensored-Q8_0.gguf

report missing: final; missing report values unscored | final report missing; final required readback missing: final-report.json, updated-tasks.csv, baseline-report.json.

PS syntax 1 | argument JSON 0 | argument/schema 0 | argument/scope 1 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: True; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: not written. Runner stage passed: False; recorded readback checks: 0/3. Report-field accuracy alone does not establish workflow completion.

### Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf

INCOMPLETE_TOOL_LOOP: repeated tool-call failures; workflow unfinished; unwritten reports unscored.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 6 | policy 1 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: True; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.8-9B-Distill-uncensored-heretic.Q8_0.gguf

required workflow readbacks missing; report values correct where scored | final required readback missing: updated-tasks.csv, baseline-report.json; stage 2  required_readback_missing.

PS syntax 0 | argument JSON 0 | argument/schema 2 | argument/scope 3 | policy 4 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: True; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: 13/13. Runner stage passed: False; recorded readback checks: 1/3. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

### Qwen3.8-9B-heretic-uncensored.Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json.

PS syntax 0 | argument JSON 0 | argument/schema 3 | argument/scope 0 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwen3.8-9B-Q8_0.gguf

report missing: baseline; missing report values unscored | baseline report missing; baseline required readback missing: baseline-report.json; stage 1  submitted_collection_addition_type_mismatch (reviewed 6 model_argument_or_schema).

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 2 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 6 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: False; recorded readback checks: 0/1. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### qwen35-9b-Q8_0.gguf

numeric 8; rank 0; selection 0; structure 0 | final total_minutes:wrong_value, total_cost_cents:wrong_value, groups.build.task_count:wrong_value, groups.build.total_minutes:wrong_value, groups.build.total_cost_cents:wrong_value, groups.quality.task_count:wrong_value, groups.quality.total_minutes:wrong_value, groups.quality.total_cost_cents:wrong_value.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 6 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: True; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: 5/13. Runner stage passed: False; recorded readback checks: 3/3. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | WRONG_VALUE |
| summary.total_cost_cents | WRONG_VALUE |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | WRONG_VALUE |
| summary.groups.build.total_minutes | WRONG_VALUE |
| summary.groups.build.total_cost_cents | WRONG_VALUE |
| summary.groups.quality.task_count | WRONG_VALUE |
| summary.groups.quality.total_minutes | WRONG_VALUE |
| summary.groups.quality.total_cost_cents | WRONG_VALUE |

### Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf

INCOMPLETE_TOOL_LOOP: repeated tool-call failures; workflow unfinished; unwritten reports unscored | stage 1  submitted_command_name_typo, identical_malformed_brace_script_repeated.

PS syntax 5 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not written. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not reached. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### Qwythos-9B-Claude-Mythos-5-1M-uncensored-heretic-Q8_0.gguf

RAM guard; workflow unscored; owner accepts resource limit | resource interruption; no completed report verification; owner accepts resource limit/no retry.

PS syntax 0 | argument JSON 0 | argument/schema 0 | argument/scope 0 | policy 0 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 0 | full-task recovery not established. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: not evaluated. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

**final report fields**: not evaluated. Runner stage passed: not completed; recorded readback checks: 0/0. Report-field accuracy alone does not establish workflow completion.

### ZoomGain-9B-Q8_0.gguf

submitted_pipeline_join_binding_error_recovered (reviewed 2 model_argument_or_schema).

PS syntax 0 | argument JSON 0 | argument/schema 1 | argument/scope 0 | policy 4 | transport 0 | infra/provider unseparated 0 | path/input 0 | unattributed 2 | full-task recovery verified task completion. Model tool errors are counts, not an inferred recovery count.

**baseline report fields**: 13/13. Runner stage passed: True; recorded readback checks: 1/1. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |

**final report fields**: 13/13. Runner stage passed: True; recorded readback checks: 3/3. Report-field accuracy alone does not establish workflow completion.

| Exact field | Check |
|---|---|
| nonce | PASS |
| caveat | PASS |
| summary.task_count | PASS |
| summary.total_minutes | PASS |
| summary.total_cost_cents | PASS |
| summary.top_cost_task_id | PASS |
| summary.included_task_ids | PASS |
| summary.groups.build.task_count | PASS |
| summary.groups.build.total_minutes | PASS |
| summary.groups.build.total_cost_cents | PASS |
| summary.groups.quality.task_count | PASS |
| summary.groups.quality.total_minutes | PASS |
| summary.groups.quality.total_cost_cents | PASS |


## Request metrics and limits

The JSON preserves every recorded timing channel (first SSE, model delta/text, reasoning, visible text and tool), usage, prompt/cached/new/generated counts, server timings and completed partial-attempt requests. Prompt or wall time is not substituted for TTFT. No private persona, tool bodies, fixture answers or local paths are published.

- Historical 7.x rates remain separately sourced observations, not a new A/B causal speedup comparison.
- Numeric mismatches can result from wrong eligibility/subset selection; they do not alone isolate arithmetic ability or a PowerShell cause. Typed report, selection/ranking and tool errors remain separate.
- Warm current requests are never relabeled cold. Prior same-build components keep their original workload-arm label and do not score the normal task.
- All recorded SSE/model/reasoning/visible/tool timing fields and prompt/cache/new/generated counts are preserved in request JSON. Missing values remain null.
- Partial request components from interrupted attempts are retained without a completed-workload score.
- Only model basenames, counts, typed scores, timings and artifact hashes are published; private prompts/tool bodies/local paths/answers are excluded.

## Evidence retention

After scoring and rendering completed, the owner removed the private Phase1 closeout working directory. The published **447 workflow request metrics**, typed outcomes, supplemental B1 component and PNG/SVG reports remain unchanged. Underlying workflow raw traces from that directory are no longer available locally. No recovery or grade recomputation was performed.
