# Focused Qwen4 speculative components

These persistent source helpers replace the removed working harness dependencies. They do not reconstruct the deleted all-model evidence tree. Private inputs/results stay under `D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase1-20261210\qwen4-spec-qualification`.

- `run-qwen4-spec-ab.py`: preparation by default; a native server starts only with `--execute`.
- `qwen4_spec_support.py`: owned-process resource guard and lossless SSE capture, with six distinct first-token/event channels. Reasoning remains in its recorded field, not converted into conversation history.
- `qwen4-spec-report.py`: offline numeric/public-safe JSON/Markdown extraction. It performs no model/API calls or heavy rendering.

Use the existing `C:\Python315\python.exe` with `psutil`. Preparation fetches only three small authentic rows from [NVIDIA SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench), `throughput_1k/test`, checking the official rows API's `x-revision` against `9a5e0b3efca111030a2c0fbaa05180d33f06d0d4`. This is a bounded component sample, not a complete official SPEED-Bench result. No model download is performed by the harness.

```powershell
C:\Python315\python.exe -B tests\rdna2\run-qwen4-spec-ab.py --prepare-only --download-data
```

The canonical private 134-tool request is read from the surviving packaged-runtime-smoke input. Its system/persona/skills and tool definitions are retained; the last user turn is replaced by an actual selected benchmark turn. No persona, raw tool catalog or response bodies are committed to source. The saved Qwen4 preset supplies 500,000 context, NGL 99, Q8 K/V, lazy PLE, batch 512, micro-batch 64, eight threads, temperature 0.4 and maximum output 32,768. The accepted Qwen4 low-thinking request settings are retained.

Runtime execution requires explicit native and matching TheRock dependency locations. The frozen R2 `runtime-env.json` preserves graphs ON/Lt0. No global environment or DLL copy is performed. Loaded modules must come from the explicit native/runtime bins or Windows; actual hashes are retained privately.

After root clears GPU ownership, the command shape is:

```powershell
C:\Python315\python.exe -B tests\rdna2\run-qwen4-spec-ab.py --execute `
  --server D:\Codex\work\RDNA2-16GB-Runtime\build\live-rocm102\bin\llama-server.exe `
  --runtime-bin D:\Codex\work\RDNA2-16GB-Runtime\toolchain\rocm-10.2.0-gfx103x\bin `
  --runtime-env D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase1-20261210\release-v0.2.3-prepared-r2\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.3\config\runtime-env.json `
  --modes off,ngram-mod --ngram-match 24 --ngram-min 48 --ngram-max 64 `
  --case-count 3 --prefix-restore-check
```

For the separate MTP component, use `--modes draft-mtp --draft-max 3 --draft-model D:\models\mtp-Qwen4-35B-A3B-Q8_0.gguf_file --draft-ngl 99`. Draft K/V is explicitly Q8/Q8. NgRAM uses separate documented native defaults match 24 / min 48 / max 64, independent of MTP draft depth 3.

`--prefix-restore-check` repeats exactly one identical request after restarting only the owned server, retaining that mode's namespace. It requires both native SSD-restore log evidence and positive cached-token usage. It does not perform archive lookup, compaction stress, all-model replay or any MCP execution. This component is recorded separately from throughput cases. The guard retains the 14 GB decimal resident ceiling, 2 GiB Windows Available reserve and 192 MiB commit headroom; a guard stop is unscored.

After actual results exist:

```powershell
C:\Python315\python.exe -B tests\rdna2\qwen4-spec-report.py `
  --run-dir D:\path\to\the\owned\run-directory `
  --output-stem D:\path\to\public-safe-component-report
```

The postprocessor preserves per-request TTFT/count/rate fields, exposes final native `draft_n`/`draft_n_accepted` counters and measured acceptance ratios, and separates restart measurements. Missing counters stay null. HTTP completion, matching input payloads and a focused cache proof do not establish semantic-quality acceptance or default-profile promotion. Baseline 38-model / 447-request results and the supplemental packaged B1 cold component remain separate.
