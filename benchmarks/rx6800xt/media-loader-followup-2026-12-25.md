# Media loader follow-up diagnostics

The hash-startup experiments are unqualified and have been removed from active worker source. Their exact patches and raw traces remain in the isolated workspace evidence directory. The original tensor payload reader patch remains in source. No installation, launcher, preset, cache, archive or release changes were made.

## Measurements

PowerShell Get-FileHash SHA-256 of the 22,755,540,000-byte LTX diffusion file took 26.077 seconds, or 0.873 decimal GB/s. Its digest matched the full digest reported by both workers.

Official Microsoft DiskSpd 2.3 was downloaded with its published SHA-256 verified. Read-only commands used 8 MiB blocks, one thread, 10 seconds measured after 2 seconds warmup, software caching disabled and no file creation or writes. Queue depth 1 measured 1496.11 MiB/s. Queue depth 4 measured 1549.10 MiB/s. These results describe this file and these conditions. They do not justify applying a historical 2.7 GiB/s cache-restore rate to this workload.

## Hash experiments and output parity

Both experiments retained complete SHA-256 verification. One used independent component hashing concurrently, and one kept serial component order with direct large-block reads. Empty, abc, and an 8 MiB-plus-17-byte fixture matched independent hashlib SHA-256 results.

The parallel candidate loaded in 39.048 seconds and finished in 93.729 seconds, with 11,117 initial-loading read calls. Its AVI hash differed from the initial reference. A fresh unchanged published baseline also differed from that reference. A subsequent serial large-read hash candidate had matching component digests but a different AVI hash.

A further control explicitly limited placement to 8 GiB VRAM and 1 GiB host RAM in both arms. Recorded resolved placement and all five component digests matched. The published baseline took 125.121 seconds (45.934 load, 79.181 generate), while the serial hash candidate took 94.843 seconds (31.503 load, 63.334 generate). The AVI hashes still differed. These times are diagnostics and are not a qualified speedup or evidence that hashing caused the output mismatch. No five-pair timing conclusion is claimed. The requested extended A/B series was withheld pending output reproducibility.

## Production path distinction

The runtime already implements an in-process digest cache in tools/server/server-media-gen.cpp::hash_file_held, keyed by volume/file ID, length and NTFS change time. It retains deny-write handles for the media job and passes verified identities to the worker. Repeated standalone-worker full-file hashing is therefore different from the integrated runtime's warm identity path. Metadata-bound digest reuse retains its documented trust limitations.

## Safety routing correction

Published v0.2.6.2 tools/server/server-tools.cpp creates a restricted token at line 419 and calls CreateProcessAsUserW with it at line 455. These are in the published tag, not a local-only repair. That path is distinct from AppContainer isolation. This inspection is not a security certification.

## Remaining work

Resolve output reproducibility with matching full execution traces before expanding performance claims. A same-job no-I/O control, per-step copy/queue-wait telemetry and an extended A/B series have not been completed. Global cache flushing, Defender exclusions and system configuration changes were not used. See the adjacent JSON for exact binary identities, stages, fixtures and receipts.

## Addendum 2026-12-26 (closure)

Superseded by media-loader-repro-ab-2026-12-26.md in this directory. Root cause isolated to the
segmented prefetch pipeline async upload ordering; proven pinning is the catalog LTX placement
with disable_prefetch=true plus the settings.json RAM ceiling/floor env (LLAMA_RAM_CEILING_BYTES=
14000000000, LLAMA_RAM_FLOOR_BYTES=2147483648), single-worker lock, and free-RAM gate.
Under that pinning 12/12 valid-capped repeats are byte-identical (qualified 5-pair interleaved
A/B 10/10, evidence/ab-capped-off-2026-12-26.json). Prefetch-on still diverges (candidate 3/5
capped-on). Earlier uncapped receipts in the JSON above are superseded-evidence.
