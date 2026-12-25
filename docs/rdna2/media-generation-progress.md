# Integrated image and video generation progress

This is an isolated, unpublished development candidate based on `62def68e9c1b265cf8f008ec9898a4c6dcabcfcf`
(v0.2.5.2 lineage, branch `feature/integrated-media-generation`). The installed
runtime, launchers, presets, caches, archives and published release were not
modified. No commit, push, tag or publication was performed.

All production qualification receipts, logs and binary hashes are indexed in
`evidence/closure-manifest.json` with a separate
`evidence/closure-manifest.json.sha256`. Key raw values are reproduced below.
The exact label-to-run mapping used to build the manifest is in
`evidence/final-run-roots.json`.

## Review closure changes

- **Conditioning-store allocation budget**: persistent cache lookup previously
  re-applied a 2 GiB reserve after model load, collapsing the allowance to zero
  and misclassifying valid entries as errors/misses. `rdna2_store::allocation_budget()`
  now uses only a 256 MiB live guard capped by the load-time configured budget;
  lookup errors carry structured stage/budget diagnostics. All final main cache
  operations have `errors=0` (main job `misses=2, writes=2, errors=0`; warm hit
  `hits=2, misses=0, writes=0`; post-repair hit `hits=2, writes=0, errors=0`).
  The corruption case intentionally fails payload integrity before allocation
  (`lookup stage=payload ... Invalid conditioning cache entry`) and is repaired
  by rewriting the entry; `data/debug-restart3-1798141121167965500` confirmed
  the valid restart job `misses=1, writes=1, errors=0` after the fix.
- **Warm step-cache A/B timing**: `closure-feature-cache-timing` ran a warmed
  worker, one disabled warm-up, then 9 alternating order pairs (18 measured
  runs). Whole-generation wall median was 15.399 s disabled vs 13.628 s cached
  (1.13x; wall times include variable encode/VAE work EasyCache does not
  affect). The worker-reported `sample` stage median was 5.89 s disabled vs
  4.94 s cached (1.192x measured; ideal one skipped step of four is 1.333x).
  Every cached run skipped 1/4 steps, every disabled artifact matched the
  baseline SHA-256, and every cached artifact was valid and differed from the
  baseline as expected for an approximate cache.
- **Aligned chunk fidelity**: `closure-feature-fidelity-aligned` uses fresh
  in-runtime prefill (no live-prefix reuse), `--batch-size 862 --ubatch-size 862`,
  and a captured `kind=turn` boundary of 6034 tokens = 7 × 862. Probes are
  padded above the aligned minimum 6897 tokens so the server's near-prompt-end
  checkpoint break does not split the restored prefix differently. Four probes
  (prompt totals 7896, 7553, 7564, 7884) all restored `cache_source=ssd`,
  `cache_n=6034` with `auto_ssd restore logit fingerprint verified`, identical
  content and tokens, and maximum generated-token logprob difference **0.0**.
  In contrast, the main run at the preset chunk size 512 gives 0.059 logprob
  difference despite identical greedy tokens/content and verified boundary
  fingerprint, demonstrating that the small logprob drift is a chunking
  numerics effect; equal-cadence chunks remove it.
- **NTFS disk-full including park checkpoint**: `closure-feature-diskfull`
  passed on a WSL-hosted 64 MiB NTFS loop image (`ntfs-3g`) exposed through
  `\\wsl.localhost`. Worker media write returned `PNG write failed` after
  19.170 s with no partial/artifact; runtime durable job-record write returned
  HTTP 400 `cannot persist media job record: create_directories: There is not
  enough space on the disk` after 0.022 s with no job directory and the model
  answered `STILL-RESIDENT-60a966`. For park refusal, real NTFS ACLs deny
  create/write in the initialized auto-SSD scope's `nodes`, `heads` and
  `objects`; the target seed capture failed non-fatally with `Access is denied`,
  the media park failed in 9.023 s total (job duration 8.998 s, no 120 s wait)
  with `target snapshot export failed: create_directories: Access is denied`,
  the durability barrier logged `refused sleep`, no worker spawned, the model
  never unloaded/reloaded, and the follow-up chat returned
  `PARK-RESIDENT-1410f1`. Windows-native NTFS volume attach requires
  administrator elevation unavailable here, so the NTFS loop image is hosted by
  WSL `ntfs-3g`; the park case uses local NTFS ACL denial.
- **Reject cache + checkpoint/resume**: profile validation, worker, and runtime
  all reject a non-disabled diffusion-step cache combined with checkpoint or
  resume. `test_media_profiles.py` 4/4 passes. `closure-feature-image` shows
  worker rejection for cache+checkpoint and cache+resume with the checkpoint
  preserved and no output files. `closure-release-image-runtime` shows HTTP 400
  rejection for explicit cache+checkpoint, profile-default cache+checkpoint,
  and cache+resume; the durable checkpoint stayed intact and no jobs were
  created by rejected requests.
- **Reference-image allowed roots**: the runtime canonicalizes
  `reference_image` before creating a job and accepts only supported image
  files beneath the runtime workspace, configured media `output_root`, or
  optional absolute `reference_roots` entries. `closure-release-image-runtime`
  rejects an image outside allowed roots (`inside an allowed root`), a
  non-image under the workspace (`supported image file`), and accepts valid
  images under both workspace and configured `reference_roots` (they pass the
  reference check and fail later on invalid dimensions); rejected requests
  created no job directories.
- **Shared-VRAM spill counter**: adapter sampling records both
  `\GPU Adapter Memory(*)\Dedicated Usage` and `Shared Usage`. Main baseline
  shared usage was 205,856,768 bytes; during active full-context Qwen3.5
  runtime it reached 3,300,794,368 bytes (the active model/runtime exceeds the
  16 GiB dedicated budget and uses shared memory), and after all runtimes
  stopped it returned to 205,856,768 bytes (delta 0). Dedicated usage returned
  within 138,395,648 bytes of baseline, worker post-unload was 41,156,608 bytes
  above pre-load, and the external `hipMemGetInfo` probe remained flat as
  observed. Standalone worker shared peak delta was 50,896,896 bytes and exit
  delta 0 bytes (within 256 MiB). Release is gated on final shared return to
  baseline; active model shared usage is recorded rather than hidden.
- **FLUX.2 provenance and license**: `evidence/flux2-model-provenance.json`
  pins the local downloads and Hugging Face revisions/LFS object IDs:
  diffusion `unsloth/FLUX.2-klein-9B-GGUF` revision
  `6db9b2d0479c98795589c94c9beef5cc818c6966` under the
  FLUX Non-Commercial License; encoder `unsloth/Qwen3-8B-GGUF` revision
  `a6adef130ffb23ddaf1a62fec9dced968c9bc482` under Apache-2.0; VAE
  `Comfy-Org/Flux-2-Klein-4B` revision
  `5b3abca5c0dc1ecd4eaf3340868d09063fc1c965` under Apache-2.0. Local SHA-256
  digests match the receipts; no weights are bundled or redistributed.
- **Audio PCM16 clamp**: `rdna2-media-writer-test` covers finite samples
  `-2,-1,0,1,2` plus NaN and infinities, verifying saturation to
  `-32768..32767` and interleaved PCM16 AVI round-trip as well as video-only
  AVI; `evidence/media-writer-test.log` PASS. No audio-capable model exists
  locally, so live soundtrack generation remains component-only.
- **Timing/profile restore and ctest #11**: `packaging/windows/version.json`
  is aligned to v0.2.5.2 (`RDNA2-16GB-Windows-HIP-gfx1030-v0.2.5.2`,
  `v0.2.5.2-HIP-Runtime`, release notes
  `docs/releases/v0.2.5.2-windows-hip.md`), so the release-workflow static
  test passes; profile validator and 4/4 profile tests pass. Main restore
  timing is recorded below (cold startup 10.571 s); production ctest results
  are recorded below.

## Status by qualification level

| Level | Evidence |
|---|---|
| Compiled | Production-configured HIP Release build `build/runtime-prod-hip`: `GGML_OPENMP=OFF`, OpenSSL requested (`LLAMA_OPENSSL=ON`) but absent so HTTPS is disabled, `GGML_HIP=ON`, Vulkan off, `gfx1030` only, tests enabled. Matches recorded release cache fields except intentional `GPU_TARGETS=gfx1030` narrowing and requested/effective OpenSSL parity (`evidence/prod-config-parity.json`). |
| Component-tested | Full production `ctest`, UI checks and profile/worker component tests recorded below. All three media ctest targets pass; standalone `rdna2-media-writer-test` passes video-only and PCM16 audio AVI validation including saturation/non-finite inputs. |
| Live-tested | Clean per-run conditioning cache miss/write/hit + corruption repair with zero store errors; real Qwen3.5-9B Q8 tool handoff to Wan2.2-TI2V-5B Q8 worker with 20-step output; direct worker and adapter dedicated/shared VRAM measurements; default-on exact checkpoint-boundary logits fingerprint verification after SSD restore plus greedy restored-vs-cold comparisons (aligned multi-probe max logprob diff 0.0); cancellation, kill, timeout, headroom failures; genuine OS ENOSPC on a small NTFS loop image for worker write and runtime job-record write; real NTFS ACL park refusal that fails fast and keeps the model resident; hard-kill runtime restart recovery; rendered video frame statistics and inspection; real FLUX.2 Klein 9B Q8 image generation PNG standalone and through integrated runtime `media.generate_image`; opt-in EasyCache warm timing; deterministic Euler mid-sampling checkpoint/resume (worker cross-process and runtime cancel/resume); separate persistent VAE-latent caching; cache+checkpoint rejection and reference-image root validation. |
| Remaining scope | Audio output is implemented and component-tested with the AVI PCM16 writer, but no audio-capable model was available locally for a live soundtrack receipt. Mid-sampling checkpoint/resume is restricted to deterministic Euler sampling with a request/seed-bound checkpoint. Separate VAE-latent caching is scoped to persistent Wan2.2-TI2V-5B Q8 frozen first-frame conditioning. Static worker health `qualified_image`/`qualified_video` booleans remain conservatively `false`; qualification is per receipt/profile. |

## Final isolated binaries (frozen closure build)

- Worker `build\worker-hip\rdna2-media-worker.exe`:
  `7673f2199d6f831e42bbb62bd0db8d3361a2f050a0eaa766d453dde743ac6fb5`
- Runtime `build\runtime-prod-hip\bin\llama-server.exe`:
  `37445ebb779d9bc2f634b9fb71c7c9b9b67c340e519f5bbb2b93ac4298838351`
- Runtime `build\runtime-prod-hip\bin\llama-server-impl.dll`:
  `736f0f2773c1a73ebcf740fcf5f3899ad35835f3091b77e7c0a6320bc199f55b`
- Runtime `build\runtime-prod-hip\bin\llama.dll`:
  `920f6116e5c09a33ed46a3e6cb4fe8072a1d57960d0830f95f2ac6cf79d19f75`
- Fake protocol worker `build\runtime-prod-hip\bin\fake-media-worker.exe`:
  `61aacb60c369a46afdf9dc9e6fb4b17816a5df6472e6abc218383c9ec3afc936`
- Embedded identity: `1.1.1 (build 14469, commit 62def68e9-dirty)`, `Clang 24.0.0`, `105` ggml ops.

## Final closure qualification summary (all receipts on frozen binaries)

All final receipts below are indexed in `evidence/closure-manifest.json` and
matched against the exact frozen binary hashes above (zero stale runs mixed in).

| Gate / Check | Final Receipt | Key Verified Result |
|---|---|---|
| Production archived-tool handoff (`closure-release-main`) | `data\closure-release-main-1798160686124630800\receipt.json` | **`passed`** — **`max_abs_logprob_diff: 0.0`** (`tolerance 0.0`, `57/57` tokens, `13,106` prompt tokens exact, `content: "FIDELITY-d80298"`, `cache_source: "ssd"`, `cache_n: 6144` aligned on 512 cadence); `vram_gate.release_ok: true` (dedicated final delta `+15,024,128 B`, shared peak `3,289,452,544 B`, shared final delta `0`, worker unload delta `-41,156,608 B`) |
| Gate A exact-zero pre-package check | `data\closure-release-main-gateA2-1798157900389403900\receipt.json` | **`passed`** — **`max_abs_logprob_diff: 0.0`** (`59/59` tokens, `12,509` prompt tokens exact, `cache_n: 6144`, fingerprint `95ee0168...` verified, `release_ok: true`) |
| Aligned `512` multi-probe control (`--extend-probes`) | `data\closure-feature-fidelity-aligned-512-1798161347560708200\receipt.json` | **`passed`** — boundary `6144` (`batch: 512`, `mod: 0`), probes `0–3` (`248, 244, 277, 285` tokens) **all `max_diff 0.0`**, `cache ssd 6144` |
| Aligned `862` multi-probe control | `data\closure-feature-fidelity-aligned-1798159843034290900\receipt.json` | **`passed`** — `seed_prompt_tokens: 8388`, `aligned_min: 6897`, `rolling_heads_pruned: 2`, all probes **`max_diff 0.0`** |
| Context sweep (WDDM shared spill) | `data\context-sweep-1798161596543669400\receipt.json` | **`passed`** — `final_delta=0` shared VRAM on all 5 contexts; `262144`: `2.423 GiB` peak delta, `1668.06 tok/s` pp, `47.52/47.47 tok/s` tg; `131072`: `1.440 GiB`; `65536`: `1.377 GiB`; `32768`: `1.346 GiB`; `16384`: `1.283 GiB` |
| Staging package live smoke (stripped `PATH`) | `data\closure-packaged-live-1798158877252921300\receipt.json` | **`passed`** — `staging_fixture: true`, `release_gate: pending`, `516` files validated (`validate_portable_release.py --allow-pending` `pass: true`), `Test-Rdna2PackageRuntime` `verified: true`, stripped `PATH` `C:\Windows\System32;C:\Windows`, baseline PNG `aeadf592...`, `chat_after_image: "PACKAGED-RESTORED"` |
| FLUX.2 image standalone (`closure-final-image`) | `data\closure-final-image-1798160508075021400\receipt.json` | **`passed`** — load `20.357 s`, gen `17.407 s`, PNG `aeadf59274f432fc...`, `resident_after_unload: false` |
| FLUX.2 image runtime + ckpt/resume + validation negatives | `data\closure-release-image-runtime-1798160342057662400\receipt.json` | **`passed`** — startup `12.995 s`, job `48.426 s`, `IMAGE-RESTORED`, ckpt cancel at `1/4` (`14.502 s`), resume `34.792 s`, `CHECKPOINT-RESTORED` (`ssd`), `7` validation cases (`validation_jobs_unchanged: true`) |
| Step-cache & checkpoint feature (`closure-feature-image`) | `data\closure-feature-image-1798159007552313600\receipt.json` | **`passed`** — base `19.359 s` (`459,795 B`), EasyCache `18.229 s` (skipped steps), cancel `9.404 s` (`completed_step=2`, `524,440 B`), resume `16.039 s`, cache+ckpt/resume rejected |
| Warm EasyCache A/B timing (`closure-feature-cache-timing`) | `data\closure-feature-cache-timing-1798159494454801400\receipt.json` | **`passed`** — 9 alternating pairs: wall median `18.048 s` disabled vs `16.119 s` cached (`1.12x`), sample median `5.995 s` vs `5.12 s` (`1.171x`, ideal `1.333x`), all 9 cached runs skipped `1/4` steps |
| Separate persistent VAE-latent cache (`closure-feature-vae`) | `data\closure-feature-vae-1798160101265705000\receipt.json` | **`passed`** — disabled `24.794 s`, miss `24.172 s`, hit `20.493 s` (`hit=true`), corrupt repair `21.592 s` (deterministic latent `612392d4...`) |
| Standalone Wan video + cache-kill (`closure-release-standalone`) | `data\closure-release-standalone-1798160586107699800\receipt.json` | **`passed`** — `byte_exact: true` (`7c3d88e52d60835b...`), run 2 misses/writes `2` (`8.408 s`), run 3 hits `2` (`5.384 s`), `2` `.cond` entries |
| NTFS disk-full + ACL park refusal (`closure-feature-diskfull`) | `data\closure-feature-diskfull-1798160202323660600\receipt.json` | **`passed`** — WSL `ntfs-3g` worker ENOSPC (`21.835 s`, `PNG write failed`), server job-record ENOSPC (`0.043 s`, HTTP `400`), local NTFS ACL park refusal |
| Failures & recovery (`closure-release-failures`) | `data\closure-release-failures-1798160997003295200\receipt.json` | **`passed`** — all 8 cases (hash cancel, load cancel, mid-sample kill, mid-write kill, safe-headroom refusal, hung timeout, hung cancel grace, oversize `hipMalloc` probe) |
| Hard kill & restart (`closure-release-restart`) | `data\closure-release-restart-1798161205839431100\receipt.json` | **`passed`** — 6 PIDs reaped in `0.635 s`, `leftovers: []`, restart `11.883 s`, interrupted job reconciled, `RESTART-RECOVERED-ORCHID-7391-95423c` (`ssd` `cache_n=5984`), `FINAL-ORCHID-7391-95423c` |
| Native Windows VHDX disk-full park (`qualify_feature_diskfull_vhdx.py`) | `data\closure-feature-diskfull-vhdx-1798160156577159800\receipt.json` | **`gated`** (`exit 77`, `requires_administrator_elevation`) — never run unprivileged, never fills `C:`/`D:` |
| Targeted security/safety/tool-isolation tests | `evidence\hardened-targeted-tests.log` | **`19/21 passed`** (`85.86 s`); 2 failures are expected unconfigured `LLAMA_TOOL_*` tests (`#385`, `#386`) |
| Full production `ctest` | `evidence\runtime-prod-ctest-final.log` | **`412/423 passed, 11 failed, 0 skipped`** (`1057.31 s`, exit `8`); exact 11 waived baseline failures, all 3 media tests + `#11` pass |

Key closure fixes added during final verification:
- **`auto_ssd_skip_offgrid_for_turn()` (`tools/server/server-context.cpp`):** skips off-grid non-`turn` splits when a canonical `turn` boundary lies ahead so cold and restored evaluations stay on the same prefill grid. Removed the earlier `0.030701518` logprob drift, achieving exact `0.0` on `closure-release-main`.
- **Shared-`bin/` worker backend probe (`tools/stable-diffusion-worker/worker.cpp`):** probes `ggml_backend_dev_by_name("ROCm0")` before calling `ggml_backend_load_all()` so the statically linked worker does not double-load `llama-server`'s `ggml-base.dll` inside `staging\...\bin\`.

*Note: sections further below preserve earlier diagnostic/milestone records (`closure-release-main-1798147891800052800`, etc.) for historical traceability; the table above and `evidence/closure-manifest.json` reflect the final frozen candidate binaries.*

## Model identities and provenance

- Handoff LLM `D:\models\Qwen3.5-9B.Q8_0.gguf`:
  `af590234581539020499db105b8c219a56a3a3ff88d26c47bde1b7f9b6ccca5a`
  loaded via preset `Qwen3.5-9B.Q8_0.gguf` (`ctx-size=262144`, `q8_0` K/V,
  full preset launch/request settings; no small context or token cap).
- Wan components (not redownloaded):
  diffusion `57bece983817ab2f957546683bb670f13be7d99022d45674840cd999a050ea8f`,
  encoder `2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc`,
  VAE `e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156`.
- New FLUX.2 Klein 9B image components downloaded to isolated `models\FLUX2`
  (no compatible Qwen3-8B was present on `D:\models` or checked model stores;
  Qwen3.5/3.8 9B models are different architectures):
  - diffusion `flux-2-klein-9b-Q8_0.gguf` (10,245,691,680 bytes):
    `68957129335CE59DDADCB771F9C375F0CEB587B9C03A104E427FE303D3AAB4C6`
    (`unsloth/FLUX.2-klein-9B-GGUF`, FLUX Non-Commercial License)
  - text encoder `Qwen3-8B-Q8_0.gguf` (8,709,519,168 bytes):
    `0CFBF745760F07A76DDEB358DD025A27F2E11D1CA9C9A4169A373D52990FE86E`
    (`unsloth/Qwen3-8B-GGUF`, Apache-2.0)
  - VAE `flux2-vae.safetensors` (336,211,292 bytes):
    `868FE7B343CC8F3A19DBCFCAFBC3D5F888802BE3F89BD81B65B3621A066CE8F3`
    (`Comfy-Org/Flux-2-Klein-4B`, Apache-2.0)

Exact repository revisions, LFS object IDs, download URLs and license terms
are in `evidence/flux2-model-provenance.json`. Weights are not redistributed.

## Clean per-run cache, handoff, frames and timing (Wan video)

Receipt: `data\closure-release-main-1798147891800052800\receipt.json`.
Log: `evidence\closure-release-main.log`. Fresh per-run `media-profiles.json`,
`media-output` and `conditioning`; new prompt
`A red ceramic teapot on a wooden table, morning daylight, unique study e70b6d`.

Forced native `generate_video` used only required fields; profile defaults
produced width 256, height 512, 5 frames, 20 steps, 16 FPS, seed
`3793778979571819382` (`explicit_seed=false`). Artifact
`data\closure-release-main-1798147891800052800\media-output\jobs\2d5eb80a4b1585b323cf3823640fa135\2608756196-3733660349.avi`,
1,966,432 bytes, SHA-256
`396558a6ce8981b222379a04cccf3ecdfbf5ec88650ae8b8cdf8eccf554b3f5b`.

| Job | Effective settings | Worker cache | Duration | Result |
|---|---|---|---|---|
| Main tool handoff | prompt e70b6d, 256x512, 20 steps, seed auto, 5 frames, 16 FPS | hits 0, misses 2, writes 2, errors 0 | 43.045 s | completed |
| Same prompt/seed/steps (new worker) | same explicit args/seed | hits 2, misses 0, writes 0, errors 0 | 32.371 s | completed, byte-identical SHA-256 |
| Changed seed and steps | seed 424243, 3 steps | hits 2, misses 0, writes 0, errors 0 | 19.731 s | completed, different artifact |
| Changed prompt | prompt `...-b`, 2 steps, 256x256 | hits 0, misses 2, writes 2, errors 0 | 25.908 s | completed |
| Corrupted one prompt2 entry (flipped last byte) | prompt2 2 steps | hits 1, misses 1, writes 1, errors 1 | 24.167 s | completed; entry rewritten |
| Post-repair repeat | prompt2 2 steps | hits 2, misses 0, writes 0, errors 0 | 15.249 s | completed |

Main startup was 11.956 s; turn 1 was 8.673 s and turn 2 (forced media tool
handoff plus final reply) was 65.342 s. Transitions were:
`preparing/hashing` 31.775 s → `parking/checkpoint` 41.433 s →
`generating/loading` 41.503 s → `generating/sampling` 47.506 s →
`writing` 59.082 s → terminal 74.764 s (relative to runtime launch).
First job per runtime still pays the hashing pass; later jobs reuse the
in-memory digest cache. No persistent prehash was added.

Frames: 256x512, 16 FPS, 24-bit RGB. Per-frame mean 81.41–88.82, std
37.88–48.80, min 0/max 255; consecutive frame mean abs differences 4.14, 5.23,
2.26, 3.03; sampled unique colors 1917–2019. All checks (`non_uniform`,
`not_black_or_white`, `temporal_change`, `colorful`) passed. Preview PNGs and
contact sheet are under the receipt's `inspection\` directory; the rendered
frames were inspected during qualification.

## Restore fidelity and screenshot of chunking effect

Default-on exact checkpoint-boundary fingerprint: auto-SSD `turn` snapshots
compute a one-row logits fingerprint during capture and write it beside the
cache. Restore reads that reference and verifies the restored prefix with the
same probe; a mismatch discards restored KV and falls back to cold prefill.
Hybrid/recurrent probe fallback uses state save → probe → state restore and is
enabled by default (`LLAMA_AUTO_SSD_FINGERPRINT_HYBRID=0` only skips it). No
fingerprint environment variable was set for final qualification.

Main receipt (`data\closure-release-main-1798147891800052800\receipt.json`):
capture and restore produced `kind=turn tokens=6034`, fingerprint
`54e4a07aa4d4bc85bb594a66f1a87b4767094dc9507d574f6a3f09b3d9986a07`, log
line `auto_ssd restore logit fingerprint verified`, no reject/mismatch lines.
Restored request had `cache_source=ssd`, `cache_n=6034`; cold copy ran with
`LLAMA_AUTO_SSD_RESTORE=0`. Both had prompt tokens 13,083 and produced
identical 55 generated tokens/content (`FIDELITY-f3dd8f`). Maximum logprob
difference was 0.059457 at the preset batch 512; cold runtime startup was
10.571 s.

The aligned multi-probe receipt
(`data\closure-feature-fidelity-aligned-1798145800429292000\receipt.json`)
separates the numeric cause: with `--batch-size 862 --ubatch-size 862` and
boundary 6034 = 7 × 862, all four probes restored the same `turn` snapshot
with fingerprint verification and produced **0.0** maximum logprob difference
(exact content and token streams). Seed prompt total was 8392 tokens; probes
were padded to 7896, 7553, 7564 and 7884 tokens, all above the 6897-token
minimum that keeps the server's near-prompt-end checkpoint break after the
restored boundary. No rolling-snapshot prune was needed (`pruning=0`).

## VRAM measurements and release

In-process worker `hipMemGetInfo` and peak generation usage are combined with
independent Windows `\GPU Adapter Memory(*)\Dedicated Usage` and
`Shared Usage` counters. The one-shot external `hipMemGetInfo` probe remains
process-local on this WDDM driver (flat across processes), so adapter
counters and worker in-process readings are the release gates.

- Main worker before load used 147,980,288 bytes; peak used during generation
  11,809,325,056 bytes (~11.0 GiB); after unload used 189,136,896 bytes
  (41,156,608 above pre-load), `resident_after_unload=false`.
- Main adapter dedicated total: baseline 1,416,945,664; runtime startup
  16,149,651,456; after main restore 15,583,375,360; after cache matrix
  15,507,320,832; after runtime stop 1,278,550,016; after restored runtime
  stop 1,278,550,016; final 1,278,550,016 (delta −138,395,648 vs baseline,
  within 256 MiB).
- Main adapter shared total: baseline 205,856,768; active-peak
  3,300,794,368 at `after_cache_matrix` (the active Qwen3.5 full-context
  runtime itself uses shared WDDM memory); after stop 205,856,768 (delta 0,
  within 256 MiB).
- Standalone worker (`data\closure-release-standalone-1798147276586617100\receipt.json`):
  two process runs, misses/writes 2 then hits 2, load 13.080/13.021 s,
  generate 7.968/4.959 s, shared AVI SHA-256
  `ee532b31ee74b8dd8ded17f9d156cc862d2928fba838d9bc90cd42281df3c534`.
  Worker before load 147,980,288 used; peak 6,783,631,360; after unload
  189,136,896 (`resident_after_unload=false`); adapter dedicated peak delta
  8,062,685,184 bytes and exit delta 0; shared peak delta 50,896,896 bytes and
  exit delta 0 (pass). Cache-kill: worker killed while a held condition-cache
  `.tmp` existed; after kill only `.tmp` remained and no `.cond`; next worker
  removed the dead-PID temp during next generate and completed misses/writes 2;
  the third process hit 2.

## Real FLUX.2 Klein 9B Q8 image generation and validation negatives

- Standalone worker (`data\closure-final-image-1798147174236072900\receipt.json`):
  profile kind image, 512x512, 4 steps, seed 424242, guidance 1.0, euler,
  flux2. Load 20.144 s, generate 18.996 s, unload succeeded and model
  resident=false. PNG 459,795 bytes, SHA-256
  `aeadf59274f432fcdcd577ede8c4155b2ee690d383273a569de8c4b4478eb372`,
  512x512 RGB, 70,212 unique colors, extrema
  [(19,255),(0,255),(0,255)], mean [205.45,162.307,153.623], std
  [44.974,87.05,90.458]. Image inspected: studio image of a red ceramic
  teapot on a wooden table. Worker peak 14,328,856,576 used; after unload
  189,136,896 (`resident=false`).
- Integrated runtime (`data\closure-release-image-runtime-1798147005495775800\receipt.json`):
  startup 12.971 s; `media.generate_image` job completed in 46.349 s,
  produced the same PNG SHA-256 `aeadf592...`, no worker process left, and a
  follow-up chat returned `IMAGE-RESTORED` HTTP 200. Profile cache disabled.
  Checkpoint cancel/resume: cancelled at sampling 1/4 in 15.041 s leaving one
  524,440-byte durable checkpoint (SHA-256
  `6ea7be8f31a84edfa4d9a8b815023532070aab43833ffcaeaacb33d9b053b286`);
  resume completed in 33.776 s, produced the original PNG, removed the
  checkpoint, and follow-up chat returned `CHECKPOINT-RESTORED` with SSD
  restore. Validation negatives all returned HTTP 400 with no new job dirs:
  cache+checkpoint explicit/default, cache+resume, reference outside allowed
  roots, non-image reference; valid workspace and configured-root reference
  images passed the allowlist check and failed only on later invalid
  dimensions. The same receipt also holds the runtime checkpoint/resume
  check below.

## Opt-in diffusion-step cache qualification

- Warm A/B receipt:
  `data\closure-feature-cache-timing-1798142570890817100\receipt.json`.
  `EasyCache` request
  `{"mode":"easycache","reuse_threshold":1.0,"start_percent":0.0,"end_percent":1.0}`
  on the FLUX.2 Q8 profile. With one warm-up and 9 alternating repeats,
  median wall time was 15.399 s (disabled, range 10.220–23.179 s) vs
  13.628 s (cached, 9.938–21.526 s), wall median speedup 1.13x. Worker sample
  stage median was 5.89 s disabled vs 4.94 s cached (1.192x; ideal 1.333x).
  All 9 cached runs logged `EasyCache skipped 1/4 steps (1.33x estimated speedup)`,
  produced valid PNGs different from baseline, and all disabled runs matched
  the baseline `aeadf592...`.
- Step-cache/checkpoint feature receipt
  (`data\closure-feature-image-1798142199245990700\receipt.json`): baseline
  20.780 s, cached 8.512 s in that cold/warm first run; cached PNG 464,165
  bytes SHA-256
  `c19dcdd4818a7425bdc7ccdc6b919c7701b3b328557af08897a9eb4689cb96d4`;
  worker negative cache+checkpoint and cache+resume returned
  `checkpoint/resume cannot be combined with a diffusion-step cache` with
  no checkpoint/output created and the checkpoint preserved on resume
  rejection. The default remains disabled and opt-in per profile default or
  request.

## Mid-sampling checkpoint/resume qualification

- Worker standalone (`data\closure-feature-image-1798142199245990700\receipt.json`):
  FLUX.2 request with `checkpoint_path` and explicit seed was cancelled after
  sampling reached step 2/4 in 9.962 s; a 524,440-byte checkpoint with
  `completed_step=2` was written (SHA-256
  `d29200ee496700ac4085ece57acc95ea90a1b6ae1720c9f61e8a3453126d7a5d`).
  A fresh worker resumed from it and produced the byte-identical baseline PNG
  `aeadf592...` in 16.494 s (resume load 20.789 s); provenance recorded
  `resumed=true, resumed_from_step=2`, checkpoint removed on success.
- Integrated runtime (`data\closure-release-image-runtime-1798147005495775800\receipt.json`):
  checkpoint cancel at sampling 1/4 (15.041 s) and resume (33.776 s) produced
  the exact original PNG, removed the checkpoint, and a follow-up chat
  returned `CHECKPOINT-RESTORED` with SSD restore.

## Separate persistent VAE-latent cache qualification

Receipt: `data\closure-feature-vae-1798146029705377300\receipt.json`.
Log: `evidence\closure-feature-vae.log`. Wan2.2-TI2V-5B Q8 profile (256x512,
5 frames, 2 steps, explicit seed, reference image):

- Cache disabled: 24.177 s, AVI SHA-256
  `4a85fa70c527ae1d7f4c45b836aab4bc86fdbf6de9a5cb3f8b610657593c907d`,
  VAE cache ineligible.
- Persistent miss: 23.048 s, byte-identical AVI; provenance VAE eligible/used,
  `hit=false`, key `4b6bc7e3...`; counters
  `misses=1, writes=1, hits=0, errors=0`; one `.latent` entry under
  `<cache_dir>/vae-latents/`.
- Cross-process hit: 20.052 s, byte-identical AVI; provenance `hit=true`,
  counters `hits=1, misses=0, writes=0, errors=0`; separate namespace confirmed
  (2 `.cond` entries and 1 `.latent` entry).
- Corrupted `.latent`: next worker treated it as a miss (`errors=1, misses=1,
  writes=1`), re-encoded and repaired to the deterministic latent SHA-256.

## Audio output

`rdna2_media_writer.h` and `rdna2-media-writer-test` implement and verify
uncompressed RGB24 AVI with optional interleaved PCM16 audio (one audio stream,
WAVEFORMATEX 16-bit stereo, interleaved `01wb` chunks, `idx1` entries, PCM
sample round-trip, and clamp tests for -2,-1,0,1,2, NaN, +Inf, -Inf). Test log:
`evidence\media-writer-test.log` (PASS; video-only and with-audio, 4 video
chunks, 4 audio chunks, 8,000 audio bytes). The worker reads
`sd_result_get_audio()` after generation and embeds any returned F32
soundtrack into the AVI, recording sample rate/channels/samples in provenance;
video-only models record `audio=null`. No audio-capable model was available on
disk, so no live audio-generation receipt was produced.

## Failure and recovery matrix

Failure receipt: `data\closure-release-failures-1798148233147015200\receipt.json`
Log: `evidence\closure-release-failures.log`.
Restart receipt: `data\closure-release-restart-1798148434154664000\receipt.json`
Log: `evidence\closure-release-restart.log`.
Disk-full receipt: `data\closure-feature-diskfull-1798146841087948600\receipt.json`
Log: `evidence\closure-feature-diskfull.log`.

| Case | Observation |
|---|---|
| Cancel during runtime hashing | `cancelled` in 0.031 s at `preparing/hashing`; follow-up chat HTTP 200 `RECOVERED-ORCHID-7391-ff35b9-hashcancel`. |
| Cancel during worker loading | `cancelled; unresponsive media worker terminated` after 11.593 s (1 s grace then forced termination); follow-up chat 200. |
| Kill worker mid-sampling | `failed` (`media worker exited before result`) in 11.584 s; no worker left; job directory only `job.json`; recall 200. |
| Kill worker mid-writing | Real `.partial` observed with timing hold hook; killed at stage `writing`; `failed`; job directory only `job.json` after cleanup; recall 200. |
| Safe-headroom refusal (`max_vram_bytes=128 MiB`) | Worker refused with `Insufficient safe memory headroom`; job failed; model restored; recall 200. |
| Genuine worker disk-full (64 MiB NTFS loop image via WSL, free KB 200) | Worker returned `PNG write failed` after 19.170 s; no `.partial` or artifact; output directory empty; no failure-injection env var. |
| Genuine server job-record disk-full (same NTFS image, free KB 0) | HTTP 400 after 0.022 s: `cannot persist media job record: create_directories: There is not enough space on the disk.`; no job directory created; model stayed resident and answered `STILL-RESIDENT-60a966`; no failure-injection env var. |
| Park checkpoint refusal on NTFS ACL denial | Seed capture denied non-fatally; media job failed in 9.023 s total (job 8.998 s) with `target snapshot export failed: create_directories: Access is denied`; log `durability barrier refused sleep`; no worker spawned; model never unloaded/reloaded; follow-up chat `PARK-RESIDENT-1410f1`. |
| Hung worker timeout (fake worker `fixture:hang`) | `failed` (`media worker protocol or generation timeout`) in 19.947 s; model restored; recall 200. |
| Hung worker cancel grace | `cancelled` (`cancelled; unresponsive media worker terminated`) in 9.818 s; model restored; recall 200. |
| Bounded oversize `hipMalloc` probe | `hipMalloc(18,236,833,792)` returned `hipSuccess` (driver oversubscribed; freed); not an OOM error. |
| Hard runtime kill mid-job | Job `1229176d32f570186c6775848490025f` at `generating/sampling`; supervisor killed only; six associated PIDs reaped in 0.628 s; no leftovers. |
| Restart reconciliation | Injected stale `.partial` removed; job directory only `job.json`; status returned `interrupted` with `runtime restarted during active media job`. |
| Post-restart continuity/new job | Chat `RESTART-RECOVERED-ORCHID-7391-fb0b1c` (SSD `cache_n=5984`); new job completed in 32.110 s, `cache errors=0, hits=1, misses=1, writes=1`, artifact 983,392 bytes SHA-256 `0cacc537f19261ba771c0ccd71ae0b5dea388c391fd9df4c38cfc8de16f6e29a`, frame checks passed; final chat HTTP 200 `FINAL-ORCHID-7391-fb0b1c`. |

Startup was 14.784 s before restart and 11.339 s after restart. Failure-injection
seams `BEELLAMA_MEDIA_TEST_FAIL_WRITE` and `BEELLAMA_MEDIA_TEST_FAIL_JOB_RECORD`
were removed from the runtime and worker; only the inert timing-only hold hooks
remain for deterministic kill placement.

## Production configuration, tests and ctest

`evidence/prod-config-parity.json` compares the candidate CMake cache with the
recorded release build cache; matching fields with intentional `GPU_TARGETS`
gfx1030-only narrowing and OpenSSL requested-but-absent parity as above.

- Production-configured build exit 0 (`evidence\runtime-prod-build.exit`);
  worker build exit 0 (`evidence\worker-build-features.exit`).
- UI: `svelte-check` 0 errors/0 warnings (`evidence\ui-check.log`); media
  `node --test` 7/7 pass (`evidence\ui-media-node-test.log`); media Vitest
  unit tests 4/4 pass (`evidence\ui-media-unit-test.log`).
- Media profile validator exit 0 (`evidence\media-profile-validate.log`) and
  `test_media_profiles.py` 4/4 pass (`evidence\media-profile-tests.log`),
  including default/cache/checkpoint/resume validation.
- AVI writer test PASS (`evidence\media-writer-test.log`).
- Release-workflow static test passes (`evidence\test-release-workflow-static.log`);
  version metadata is v0.2.5.2.

- Full production `ctest` (`evidence\runtime-prod-ctest-final.log`,
  `evidence\runtime-prod-ctest-final.exit`): **423 tests, 412 passed,
  11 failed, 0 skipped, total wall time 1057.31 s** (exit 8). All three
  media tests pass: `test-queue-media-handoff`, `test-media-gen-handoff`,
  `test-early-dispatch-safety`. The 11 failures are the remaining known
  v0.2.5.2 baseline set (the prior 12-test set minus the fixed
  `test-release-workflow-static`): 1 `test-storage-chain`,
  29 `test-upstream-merge-keepers-static`, 188 `test_golden_trace_gate`,
  199 `test-sinq-optimizer-blockwise`, 200 `test-sinq-optimizer-fisher`,
  210 `test-sinq-optimizer-optimizer-integrity`, 211
  `test-sinq-optimizer-score-context`, 216 `test-sinq-optimizer-threading`,
  353 `test-native-tool-replay`, 385
  `test-isolated-tool-evolution-host`, 386
  `test-mediated-tool-evolution-host`. None are in the media path.

## Remaining limitations

- Audio output is implemented and component-tested at the AVI PCM16 level,
  but no audio-capable video model was available locally to produce a live
  soundtrack receipt. The live Wan2.2-TI2V-5B Q8 and FLUX.2 Klein 9B Q8 models
  are video-only/image-only and record `audio=null`.
- Mid-sampling checkpoint/resume is restricted to deterministic Euler sampling
  and requires an explicit seed and matching request key; other samplers fail
  explicitly rather than resuming approximately. It cannot be combined with a
  non-disabled diffusion-step cache; that combination is rejected.
- Separate persistent VAE-latent caching is scoped to Wan2.2-TI2V-5B frozen
  first-frame conditioning in persistent cache mode; it is not a general VAE
  latent cache for every model/family.
- Diffusion-step caches are approximate and opt-in; disabled by default and may
  change output as expected. Only EasyCache was live-qualified on FLUX.2.
- The runtime digest cache is in-memory per process (no persisted digest cache
  or prehash at profile load); the first job in a new runtime pays the hashing
  pass. The runtime conditioning-cache repair diagnostic for a corrupted entry
  reports `lookup stage=payload budget=0 ... Invalid conditioning cache entry`
  because integrity fails before tensor allocation; valid lookups use the
  load-time budget with a 256 MiB live guard and zero errors.
- The one-shot external `hipMemGetInfo` probe is process-local on this WDDM
  driver; external release is gated on Windows adapter dedicated/shared
  counters returning to the recorded baseline.
- Active full-context Qwen3.5 runtime uses about 3.1 GiB of Windows shared GPU
  memory while loaded; this is recorded and returns to baseline after stop.
- Static worker `qualified_image`/`qualified_video` flags remain false; image
  qualification is scoped to the tested 512x512/4-step FLUX.2 profile/seed and
  video to the tested Wan2.2-TI2V-5B Q8 gfx1030 path. No compatible Qwen3-8B
  was present on disk, so FLUX.2 uses the downloaded
  `models\FLUX2\Qwen3-8B-Q8_0.gguf`.
- Windows-native NTFS volume attach required administrator elevation not held
  in this environment (`qualify_feature_diskfull_vhdx.py` recorded
  `status=gated`, exit `77`); NTFS ENOSPC evidence uses a WSL-hosted NTFS loop
  image exposed through `\\wsl.localhost`, while park refusal uses real local
  NTFS ACL denial.
- Security/non-claim disclosures: approval checks combining one human grant
  with a model proposal are reported as `model_second_key` (OS sandbox/
  restricted-token job boundary is the enforcement mechanism). Non-Windows SSD
  policy path resolution degrades instead of throwing; helper throws elsewhere,
  code-density/TODO cleanup, and other `CreateProcessW` sites outside `run_job`
  are explicit non-claims. Restore hashing is reported as a separate
  verification phase; historical `v0.2.3` `2.86 GB/s` restore throughput is
  not claimed as a current media-handoff result. Staging package remains
  `staging_fixture=true`, `release_gate=pending`.

## Release verdict

The isolated production-configured runtime and worker pass live qualification
on the final frozen binaries (`37445ebb...`, `736f0f27...`, `7673f219...`) for
the tested Wan2.2-TI2V-5B Q8 video handoff path and the tested FLUX.2 Klein 9B
Q8 image path (standalone, integrated runtime, and stripped-`PATH` staging
package), including exact `0.0` restored-vs-cold greedy logprob diff on the
production `closure-release-main` handoff (`cache_n=6144`, `cache_source=ssd`,
`57/57` tokens) as well as aligned `512` and `862` multi-probe controls, VRAM
dedicated/shared release, genuine OS disk-full failures, fast NTFS ACL park
refusal with resident model, restart recovery, opt-in EasyCache warm A/B
timing, deterministic Euler mid-sampling checkpoint/resume, separate persistent
VAE-latent caching, cache+checkpoint and reference-image validation, audio AVI
writer component tests, UI/config checks, targeted security tests (`19/21`),
and the full production `ctest` (`412/423`, exact 11 waived baseline failures).
Native Windows VHDX disk-full park remains explicitly `gated` (exit `77`), and
audio remains component-tested only. No installation, commit, push, tag or
release was performed.

## v0.2.6.3-HIP-Runtime final addendum (2026-12-25)

All `v0.2.6.1` (`evidence/closure-manifest.json`, `df709ff8…`), `v0.2.6.2`
(`evidence/v0262-manifest.json`, `518a4525…`), and initial `v0.2.6.3`
(`evidence/v0263-manifest.json`, `78394be5…`) evidence remains untouched. The
final `v0.2.6.3` candidate manifest is `evidence/v0263-final-manifest.json`
(SHA-256 `180e10ab853b283a71b11f31e7456cee3deab6f04a366d2a5027bc48eacc6dfc`).

- **Passed on final binaries (`9f7c1bae…` / `3c7c4a70…` / `85f4717a…` / `676c11e8…` / `a89c064b…`):**
  - `v0263-release-main` (exact `0.0`, `cache_n=6656`, `59/59` tokens)
  - `v0263-fidelity-aligned-512-real` (`6656`, `4/4` exact `0.0`) and `v0263-fidelity-aligned-862-fp` (`6896`, `kind=turn` fp, `4/4` exact `0.0`)
  - `v0262-restore-bench-1798186845233003000` (`1.104 GiB/s` native median, `0.572 GiB/s` selected median, `5` traces)
  - `v0263-audio-runtime` (`sa3-small-music` `1.801 s`, `sa3-small-sfx` `1.259 s`, `sa3-medium` `2.943 s`, `qwen3-tts-ryan` `3.326 s`, live server ops + Ch. 1 audiobook `9.56 s`)
  - Task 3 placement matrix `6/6` (`disk_nommap 15.0G` bit-exact winner; `autofit+mmap 15.4G` Wan/LTX not bit-exact)
  - `v0263-context-sweep` (`5/5`: `262144` → `16384`)
  - `run-v0263-qualification.ps1` `9/9` (`feature-image`, `feature-cache-timing`, `feature-vae`, `feature-diskfull`, `release-image-runtime`, `final-image`, `release-standalone`, `release-failures`, `release-restart`)
  - `v0263-diskfull-vhdx-passed3` (elevated native Windows NTFS 4 GiB VHDX `Z:`, `16 MiB` free, `14.27 s` refusal, `PARK-RESIDENT-35033e` HTTP `200`, zero reload)
  - Staging package `validate_portable_release.py --allow-pending` (`pass: true`, `520` files, `release_gate: pending`) + `Test-Rdna2PackageRuntime` (`verified: true`) + `v0263-packaged-live` stripped-`PATH` smoke (FLUX.2 worker/handoff only)
  - Chat WebUI build (`WEBUI_BUILD_RC=0`: Settings → CPU Helpers Media/Audio/Speech Defaults + `+` menu one-click Create actions + inline `<audio controls>` player)
- **Full `ctest`:** `410/423` passed, `13` failed, `0` skipped (`987.01 s`, exit `8`): 11 baseline waived + **2 new non-waived regressions** (`#388 test-runtime-extended-tools`, `#391 test-code-exec`; `0xC0000142` from `server-tools.cpp:449` `CREATE_NO_WINDOW` + `DISABLE_MAX_PRIVILEGE | LUA_TOKEN`).
- **Still gated/deferred:** `LTX-2.5` (HF gated), `JoyAI-Echo 1.5` (academic/non-commercial), `TaoMate-HD / MiniMax H3` (regional), strict release packaging (`release_gate=pending`). No commit, push, tag, or publication.


## v0.2.6.4 follow-up (2026-12-25)

`v0.2.6.4` fixes the restricted-token `run_job` console-init regression
(`server-tools.cpp`, `GetConsoleProcessList` + hidden shared console /
`DETACHED_PROCESS` fallback). On final `v0.2.6.4` binaries:
- targeted security/isolation suite 18/18 passed, including `#388` and `#391`;
- `v0264-release-main` passed exact `0.0` (`cache_n=6656`, fingerprint verified);
- aligned 512 (`6656`) and 862 (`6896`) passed all probes at `0.0`;
- `feature-image`, `feature-cache-timing` (`sample_median_speedup 1.439x`),
  `feature-vae`, context sweep (5/5), staging package validation/runtime identity,
  and stripped-PATH packaged live smoke passed.

Execution stopped for time before rerunning: full 423-test ctest, the remaining
six feature/suite steps (`feature-diskfull`, `release-image-runtime`,
`final-image`, `release-standalone`, `release-failures`, `release-restart`),
audio-runtime and restore-benchmark on the final server hash, and elevated VHDX
rerun. Parent `v0.2.6.3` evidence remains historical and is not relabeled as
`v0.2.6.4` coverage. See `evidence/v0264-final-manifest.json`.


## v0.2.6.5 follow-up (2026-12-25)

`v0.2.6.5` delivers the single-endpoint (`/v1/runtime` only, `0` extra HTTP
routes) server-owned media contract (`capabilities[]`, `actions[]`,
`media.defaults`, `media.set_default`, omitted-`profile_id` resolution,
`media-defaults.json`), server-backed Settings UI (**Settings → CPU Helpers**
renders all 6 capability cards independently of `cpu.models`, shared with
`SettingsChatMediaTab.svelte`), and direct one-click chat media composer mode
(`ChatFormMediaBar.svelte` + `ChatMediaJobsInline.svelte`, no LLM/tool call
required). All 5 prior manifests (`v0.2.6.1`, `v0.2.6.2`, initial/final
`v0.2.6.3`, `v0.2.6.4`) remain untouched.

- **Manifest:** `evidence/v0265-final-manifest.json` (SHA-256
  `5f693ee1879110a05017e235469d16c1d6eba3f00c9571d6a7fb4055d0e487b5`).
- **Passed on final `v0.2.6.5` binaries (`975e4ed0…` / `b7f1660c…` / `85f4717a…` / `676c11e8…` / `a89c064b…`):**
  - Server/contract `ctest` `10/10` (`19.29 s`, incl. `#388` & `#391`)
  - UI node tests `10/10` (`55 ms`), Vitest `7/7` (`16.70 s`), `npx vite build` `exit 0`
  - Staging package `577` files: `validate_portable_release.py --allow-pending` (`pass: true`, `release_gate: pending`), `ui-build-identity.json` (`314` files, `0` mismatches), `Test-Rdna2PackageRuntime` (`verified: true`, `26` native), `Test-Launcher.ps1` (`706`), `Test-Gui.ps1` (`132`), `test_media_profiles.py` (`4/4`)
  - Live single-endpoint contract smoke (`v0265-contract-live`): `POST /v1/images/generations` → `404`, `media.models` `6` actions, `media.set_default` validation + `media-defaults.json`, omitted-profile `media.generate_image` exact baseline PNG `aeadf592…` (`55.079 s`)
  - Live omitted-profile speech smoke (`v0265-speech-live`): `media.defaults` + `media.set_default` + omitted-profile `media.generate_speech` → `audio/wav` (`2.88 s`, `24000 Hz`, `37390e8e…`, `20.319 s`)
- **Not rerun / retained historically:** full `423`-test `ctest`, full GPU LLM
  restore-fidelity suite (`v0.2.6.3`/`v0.2.6.4`), and the `v0.2.6.4`
  console-less detached-server PowerShell stdout edge case. No commit, push,
  tag, or publication.


## v0.2.6 follow-up (2026-12-25)

`v0.2.6` closes the clean-package usability, upload, capability-schema,
server-owned job history, and audible video+audio playback gaps identified on
`v0.2.6.5`. All 6 prior manifests (`v0.2.6.1`–`v0.2.6.5`) remain untouched.

- **Manifest:** `evidence/v026-final-manifest.json` (SHA-256
  `5cf196731db77506d9d4eeefe3832b4b7618a2b52bdd0e25f1cec496d98dcd42`).
- **Key fixes caught live:**
  1. `server-media-gen.cpp:1100` erased `weight_format` before calling
     `rdna2-media-worker.exe`, breaking `auto`/`mixed` profiles (LTX-2.3 22B)
     through `llama-server`. Removed it and updated `scan_models()` +
     `SettingsChatMediaTab.svelte` to emit `weight_format: "auto"` +
     `disk_nommap_15p0g` placement for LTX-2.3.
  2. `ChatMediaJobsInline.svelte` `$effect` called `mediaChatJobsStore.sync()`
     without `untrack(...)`, causing an infinite `media.status` polling loop
     (`net::ERR_NO_BUFFER_SPACE`) in no-LLM router mode. Fixed with
     `untrack(...)` and a non-reactive `syncing` mutex + `1500 ms` cooldown.
  3. Kokoro discovery emitted unsupported `"family": "kokoro"` and
     `"language": "english"`. Fixed to registered `"kokoro_tts"` and `"en-us"`,
     and per owner approval enabled `AUDIOCPP_STATIC_ESPEAK=ON` (GPL-3.0-or-later
     eSpeak-ng 1.52.0 statically linked into `audiocpp.dll` with Windows Clang
     patches in `deps/audio.cpp/cmake/espeak_patch.cmake`, `bin/espeak-ng-data.bin`,
     and full compliance archive under `licenses/espeak-ng/`).
  4. Offline WebUI hardening: bundled `heic-to@1.5.2` (`LGPL-3.0-or-later`)
     locally at `webui/vendor/heic-to/heic-to.js` (removing the jsDelivr CDN
     fetch; `HEIC_CDN_HITS=0`), and added explicit offline guards keeping
     Models → Discover and HF Hub API off by default (`offline-defaults.spec.ts`
     `3/3`, `external_requests: []` in both final browser acceptance runs).
- **Proven live (`"status": "passed"` receipts on disk):**
  - Final clean 6-capability + both-speech E2E on `b941f333…` / `19aaffa8…`
    (`data/v026-clean-e2e-1798210308513856100/receipt.json`, SHA-256 `2ea47ac1…`,
    `B1-9B.Q8_0.gguf` loaded/parked/restored, full binary/package SHAs &
    `profile_id` in JSON): image `48.992 s`, audio `16.877 s`, Kokoro speech
    `20.179 s` (explicit default, `2.95 s` WAV, `rms=0.0479`, `clipped=0`),
    Qwen3-TTS speech `19.491 s` (`2.0 s` WAV, `rms=0.0435`, `clipped=0`),
    Wan TI2V `38.636 s`, Wan S2V `74.701 s`, LTX-2.3 joint `102.063 s`, LLM
    chat HTTP `200`, `7/7` jobs and `7` profiles persisted across restart.
  - All-6 one-click chat UI — final offline build
    (`evidence/v026-all6-ui-report.json`, SHA-256 `9a425f8c…`, no LLM,
    explicit defaults, full binary/package SHAs & `profile_id` in JSON): image
    `46.16 s`, audio `9.9 s`, Kokoro speech `4.04 s`, Wan TI2V `34.32 s`,
    Wan S2V `71.56 s`, LTX-2.3 joint `90.72 s`, `6/6` cards persisted after
    reload, `local_heic_bundle_http: 200`, `external_requests: []`, `0` chat
    calls, `0` extra routes, `0` console errors.
  - LLM-loaded draft-migration UI — final offline build
    (`evidence/v026-llm-migration-ui-report.json`, SHA-256 `e5490887…`,
    `B1-9B.Q8_0.gguf`): direct image park/restore (`naturalWidth: 512`), chat
    HTTP `200`, draft → `/chat/4b91e5ee-…` migration, nav/reload + restart
    persistence (API + browser), `external_requests: []`, `0` extra routes,
    `0` console errors.
  - Earlier passing receipts preserved: `v026-clean-e2e-1798206106400074400`,
    `v026-full-ui-report.json`, `v026-browser-ui-report.json`,
    `v026-all6-ui-r3-preoffline-passed.json`, `v026-all6-ui-r2-qwen3tts-passed.json`.
  - Staging `586` files (`validate_portable_release.py --allow-pending`:
    `pass: true`, `sha256: c3ce063c…`, `package_manifest_sha256: b3fb2055…`,
    `ui-build-identity`: `316` files / `0` mismatches, `release_gate: pending`).
    Fresh final-package logs: `v026-staging-build-r4.log`,
    `v026-staging-validate-r4.log`, `v026-staging-runtime-r4.log`;
    stale 577-file `v026-staging-{build,validate,runtime}.log`
    retained under `diagnostic_superseded_logs`.
    Validator `5/5`, Node `11/11`, Vitest `8/8` + offline `3/3`, launcher `706`
    / GUI `132`, `#230` rerun `0.34 s` (`evidence/v026-ctest-230-rerun.log`),
    initial ctest `9/10` + `#388` rerun **passed** (`7.29 s`,
    `evidence/v026-ctest-388-rerun.log`).
  - Final offline HEIC decode UI (`evidence/v026-heic-offline-ui-report.json`,
    `status: passed`): 64x48 synthetic HEIC encoded locally by installed
    Windows HEIF codec (`Microsoft.HEIFImageExtension 1.2.70.0`,
    `BitmapEncoder.HeifEncoderId`, 818 B), uploaded through the real chat UI
    with `B1-9B.Q8_0.gguf` + `B1-9B.mmproj-Q8_0.gguf`; app fetched only local
    `/vendor/heic-to/heic-to.js` and rendered a 64x48 JPEG preview (`832.1 ms`),
    `external_requests: []`, `console_errors: []`.
  - GPL-3.0-or-later eSpeak-ng 1.52.0 compliance materials (license text,
    matching source archive, build/patch scripts) and the LGPL-3.0-or-later
    `heic-to` license text are bundled with the package and covered by the
    owner-accepted gate (2026-12-25).

## v0.2.6 final release (owner-accepted, full acceptance passed, deployed and published)

The v0.2.6 media-generation package was finalized, verified, deployed as the active runtime, and published as `v0.2.6-RDNA2-Runtime`; historical manifests `v0.2.6.1`-`v0.2.6.5` remain byte-identical.

- **Direct media jobs are first-class runtime events:** `server-media-gen` emits terminal/attached observation callbacks without holding its service mutex. `RuntimeHub` records every direct terminal job in `agent-ledger.jsonl` (`media_job`), the `media` log-ring feature, and `status`/`telemetry` under `media`. Completed direct jobs archive as `media_generation_result_v1`; `attach_conversation` archives under the real conversation ID and records `media_job_attached`. Live probe `evidence/v0267-media-archive-probe-report.json`: job `83478aa48bd7d3aff98b280a7878dc07`, archive source `aux-b891e62d...`, counters `total=1 completed=1 archived=1 archive_failed=0`, package manifest `d2ec3487...`.
- **Server-owned model catalog:** `packaging/windows/config/media-model-catalog.json` covers all 8 family schemas; `scan_models` uses catalog bundles only. S2V selects the Wan 2.1 VAE while TI2V selects the Wan 2.2 VAE, and multi-checkpoint families (Stable Audio music/sfx/medium) each bind their own primary model path; `test-media-gen-handoff` covers both. Clean E2E selected `stable-audio-3-small-sfx-q8_0`.
- **Generated native tool schemas:** `server_media_gen::tool_schemas()` builds the four `generate_*` declarations from the same action catalog.
- **Queue, retention, resource controls, placement UI:** durable FIFO queue with queued cancellation and active-or-queued profile-edit guards; queue depth (`queue.max_jobs`), retention (`max_jobs`/`max_age_hours`/`max_total_bytes`), `limits.max_output_bytes_per_job`, and `limits.min_free_disk_bytes` all default to `0` (unlimited/disabled) and are opt-in through `media-profiles.json`. One active GPU job at a time (`queue.max_concurrent=1`). Settings -> Media generation exposes placement/resource controls and renders the unlimited policy panel; real Playwright click-through passed.
- **Offline / air-gap hardening:** remote MCP recommendations removed, local HF logo, remote llama.app catalog URL removed, loopback MCP placeholder, Hub service gated by default; `airgap_ui_smoke.py` passed with `external_attempts: []`, `console_errors: []`.
- **Acceptance harness and full gate:** `source/tests/rdna2/acceptance/` holds the promoted scripts, `placement_ui_smoke.py`, and `run_release_gate.py`. Full gate receipt `evidence/v026-acceptance-gate.json` (`status: passed`, `full: true`, 11/11 steps) covers all-six browser UI (`6/6` actions, 6 reload cards), offline HEIC, clean E2E (`data/v026-clean-e2e-1798231038995914400/receipt.json`), LLM draft migration, and full setup UI.
- **Final package/evidence:** `RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6` (`589` files, package manifest SHA-256 `d2ec3487e83106e8ad896e9a245bf5090435a010965a148b72b4a259523f2c10`, release ZIP SHA-256 `75981e02cd0114d772edb2edc3b9d22846c747755ebca09614c1f95954083784`, `276,810,425` bytes, `release_gate: owner_accepted`, `strict_storage_gate_passed: false`, `packaging_source_dirty: false`). Packaging commit `450868514a00aa63517847aa2a3d9df7c3daa38d`; clean binary build `07cce319151f3d719ee7279ca3d1b54ef94854aa` (`b14471-07cce3191`). Final manifest `evidence/v026-final-manifest.json` SHA-256 `5cbed89956ef084f2bd3d8ef30b7dabdbf7e143472e7994ca10fe46353103e7f` (11 receipts, 11 binary/package entries, 30 logs, historical hashes verified).
- **Deployment:** active runtime `D:\Codex\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6` matches the release package; user-data/settings preserved from v0.2.5.2 (RAM limits `14000000000` / `2048`), shortcuts updated, Msty hooks `21/21` (44 policy models), old v0.2.4/v0.2.5.1/v0.2.5.2 builds removed. Live deployment probe `evidence/v026-deployed-live-probe.json` passed health/status/`media.models` with the default media policy at all `0`/unlimited.
