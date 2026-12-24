# Windows Q8 model presets

The portable Windows launcher reads its 36 per-model configurations from
[`packaging/windows/presets/models.json`](../packaging/windows/presets/models.json).
The catalog is exported from the configured model profiles and includes each
model's context, GPU layer count, K/V cache types, batch settings, sampling
values, output limit, and projector filename when required. Absolute local
paths are replaced with model/projector placeholders; model files are not
distributed.

| Configured context | Preset count | Per-model values |
| ---: | ---: | --- |
| 131,072 | 3 | Configured 131K profiles |
| 262,144 | 29 | Most configured profiles at their saved context |
| 500,000 | 4 | 1M-class models with verified 500K profiles |

All 36 profiles use `q8_0` for both K and V, `spec-type: none` by default in `v0.2.5+`
(opt in per preset with `"spec-type": "sssd"`), temperature `0.4`, eight CPU threads, and `32768`
maximum output tokens. Twenty-two entries include vision projector configs. The preset preserves the configured
GPU-layer count and vision projector requirement for each model. A matching
projector is requested only for entries that declare one.

All 36 models were loaded at their configured settings. The catalog describes
those load profiles; it does not imply that every model passed the same complex
workload. See the [Q8 qualification report](../benchmarks/rx6800xt/q8-qualification.md)
for the measured model-specific outcomes, and the [v0.2.5.2 release notes](releases/v0.2.5.2-windows-hip.md) (historical v0.2.4 measurements: [v0.2.4](releases/v0.2.4-windows-hip.md))
for cache, compaction and restart evidence.

To print the available entries without loading a model:

```powershell
Start-RDNA2.cmd -ListPresets
```

The launcher validates the package identity and runtime hashes before listing
or loading presets. It applies the selected profile unchanged and generates
that model's SSD policy before starting inference.
