# Isolated Windows media loader optimization

This candidate is separate from the installed runtime and published release. No installation, launcher, preset, cache or archive changes were made.

The non-mapped tensor loader used `std::ifstream::read`. The installed MSVC 14.51 `__msvc_filebuf.hpp` implements that path through repeated 4,095-byte `fread` calls. The candidate uses per-thread Windows handles and reads tensor payloads with `ReadFile` calls of up to 8 MiB. Mapped and ZIP paths retain their behavior. No numerical kernels or weights changed.

## Matched measurements

Same local model files and GPU, 512x320, 25 frames, 24 fps, 4 steps, seed 42, guidance 1.0, diffusion=disk,te=disk, mmap disabled, identical placement. Process I/O counters and wall-clock timings. OS caches are not flushed. Two runs per arm; no confidence interval claimed.

Baseline run 1 is excluded because it overlapped candidate compilation. Medians below use two later baseline runs and two candidate runs.

| Metric | Baseline median | Candidate median | Reduction |
|---|---:|---:|---:|
| wall_seconds | 111.618 | 100.675 | 9.80% |
| load_seconds | 48.814 | 47.917 | 1.84% |
| generate_seconds | 62.797 | 52.409 | 16.54% |
| generate_read_ops | 15189353.000 | 20616.000 | 99.86% |

Times are seconds. I/O operations are process counters. Read operation reduction describes transfer call overhead and does not measure physical NVMe requests.

All four compared runs produced byte-identical AVI output with SHA-256 `dfee9e4e248a8c21b67dee9d332d315533a4ae1e570b94114c26be80ff0098e5`. This checks output parity for this clip, without establishing every model or workload. Candidate peak working set median is 4.842 GiB versus 5.345 GiB. No memory-footprint improvement is claimed.

The local reader fixture passed multi-chunk, unaligned, backward-seek, EOF, recovery, offset-overflow and missing-file cases. The candidate HIP worker built successfully. The reproducible dependency patch is [stable-diffusion-loader.patch](../../tools/stable-diffusion-worker/stable-diffusion-loader.patch). [Full comparison data](media-loader-2026-12-25.json) records exact worker hashes and stage measurements. Raw receipts and logs remain in the isolated workspace's `evidence/loader-*.json` and `evidence/loader-*.log` files.

Component hashing still uses the existing stream path, and loader overlap/read-ahead tuning remains possible. Further model-family qualification and any installation or release decision are separate work.

## Follow-up qualification limit

Later runs produced different AVI hashes even with the unchanged published baseline. The four identical outputs above remain the recorded outcome of their original cohort. Timing gains and output reproducibility must not be generalized beyond it. [Follow-up diagnostics](media-loader-followup-2026-12-25.md) record the hashing controls, matched placement test and unresolved reproduction issue.
