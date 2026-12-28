# Cache, disk offload, and LLM MoE expert offloading — what is separate

Three different mechanisms in this runtime are easy to conflate because all
of them say "cache" or "offload". They live in different processes, are
configured differently, and do not share allocations:

| Mechanism | Owner process | What is staged | Configured by |
| --- | --- | --- | --- |
| Media worker disk streaming (`placement`) | `rdna2-media-worker.exe` / `rdna2-audio-worker.exe` (isolated workers) | Diffusion/encoder **weights**, streamed from NVMe/SSD into a bounded VRAM working set per segment | Profile `placement` fields; catalog `placement` defaults in [`media-model-catalog.json`](../../packaging/windows/config/media-model-catalog.json) |
| LLM auto-SSD + memory archive | `llama-server` (main runtime) | Serialized **KV prefix/cache state** and conversation archive records, on SSD | Launcher SSD policy (`RDNA2.Cache.ps1`, auto-SSD policy); `/v1/runtime` archive/checkpoint ops |
| LLM MoE expert offloading | `llama-server` (main runtime) | Individual **MoE experts** of an LLM, host-resident with a device-side expert cache | CLI/env only: `--moe-cache-mib`, `--moe-cache-cpu-share`, `--fit-plan` / `--fit-apply` / `--fit-remeasure`, `--moe-router-delta` |

## 1. Media worker disk placement (weights, per segment)

The media workers load diffusion/video/audio weights under explicit placement
budgets instead of assuming the whole weight set fits in VRAM. Profile
`placement` fields (editable in **Settings -> Media generation**, passed to
the worker with the profile; see
[`media-generation-configuration.md`](media-generation-configuration.md) and
[`tools/stable-diffusion-worker/README.md`](../../tools/stable-diffusion-worker/README.md)):

- `params_backend` — per-component residence, e.g. `diffusion=disk,te=disk`
  keeps transformer and text-encoder weights on disk and streams slices into
  VRAM.
- `max_vram_bytes` / `max_ram_bytes` — bounded allocation budgets. These are
  placement limits, not cache identity: they are excluded from the persistent
  conditioning-cache key.
- `segmented_compute` — `"on"` partitions execution into VRAM-bounded
  segments; `"off"` runs unsegmented; `"auto"` lets the worker choose from
  detected free VRAM.
- `disable_prefetch` — `false` overlaps next-segment SSD reads with GPU
  compute (the worker's prefetcher); `true` serializes reads for minimal peak
  host RAM.
- `enable_mmap` — `false` uses explicit buffered/aligned disk reads
  (avoiding Windows WDDM/OS page-cache pressure on 16 GiB RAM systems);
  `true` maps files into virtual address space.
- `auto_fit` — `false` enforces the explicit budgets verbatim; `true`
  derives budgets from live free device memory.

Catalog defaults illustrate the split: `wan_ti2v` ships
`diffusion=disk,te=disk` under a 15 GiB VRAM / 2 GiB RAM cap with segmented
compute on, prefetch enabled, mmap off; `ltx2` ships the same backend under
15 GiB VRAM / 6 GiB RAM. Measured examples are recorded in
[`audio-streaming-and-next-models.md`](audio-streaming-and-next-models.md)
(e.g. LTX-2.3 22B, 36.68 GiB on disk, streamed under an 8/6 GiB cap).
Separately, the media worker also has *conditioning* caches (encoded
text/image conditioning, VAE latents, and approximate diffusion-step caches) —
those cache activations/latents, not weights, and are documented in
[`media-generation-configuration.md`](media-generation-configuration.md).

## 2. LLM auto-SSD and memory archive (KV state + records, parked around media jobs)

The main runtime's automatic SSD persistence stores serialized KV-cache
prefix/state snapshots (transfer chunks of at most 8 MiB, streamed rather
than held wholesale in RAM) and the append-only conversation/document
archive. Around a media job the runtime parks the LLM (checkpoint + unload),
runs the isolated media worker, then restores the parked state — the
auto-SSD snapshot is what makes that restore exact (logits-fingerprint
verified; see [`docs/auto-ssd-limitations.md`](../auto-ssd-limitations.md),
[`docs/ssd-streaming.md`](../ssd-streaming.md), and the SSD/checkpoint ops in
[`features-explained.md`](features-explained.md)). This layer stages
conversation state, **not model weights and not MoE experts**, and its
policies/quotas are launcher-generated owned-cache policy, unrelated to the
media profile `placement` budgets above.

## 3. LLM MoE expert offloading (per-token experts, CLI-configured)

For Mixture-of-Experts LLMs, `--moe-cache-mib` / `--moe-cache-cpu-share`
configure a device cache for host-resident experts, and
`--fit-plan` / `--fit-apply` / `--fit-remeasure` run a fingerprinted expert
placement planner; `--moe-router-delta` applies an identity-bound logit delta
before gating ([`features-explained.md`](features-explained.md), "MoE"
section). Routing is per token: which experts run on device changes with the
input. There is no dedicated `/v1/runtime` op for MoE placement — it is
CLI/env-configured and reported through `telemetry`/`status`.

## What is shared, and what is not

- **Shared concepts only:** bounded VRAM working sets, host/disk staging,
  prefetch of the next needed slice, and per-step/per-op telemetry exist in
  both the media placement subsystem and LLM MoE offloading — by design
  analogy, not by shared code or shared caches.
- **Not shared:** the media worker's `placement`/`disk_streaming` subsystem
  serves the isolated diffusion/audio workers only; it does not read the LLM
  MoE expert cache, the auto-SSD KV snapshots, or the memory archive, and
  vice versa. Media jobs run in separate worker processes under the runtime's
  park/restore handoff precisely so the two residence/footprint systems do
  not contend in one address space.
- **Not interchangeable in configuration:** media `max_vram_bytes` /
  `max_ram_bytes` do not size the MoE expert cache, and `--moe-cache-mib`
  does not bound media segmentation. Setting one does not imply anything
  about the other.
