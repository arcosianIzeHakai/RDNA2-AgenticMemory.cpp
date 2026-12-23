# Hardware facts — RX 6800 XT benchmark host

These are the **RX 6800 XT benchmark host's specifications**. The project targets **compatible 16 GB RDNA 2 GPUs**, with the current `gfx1030` package covering the RX 6800 / 6800 XT / 6900 XT / 6950 XT architecture. These host specifications describe the measurements, rather than imposing an RX 6800 XT-only restriction.

Recorded on 2026-12-04. The local inventory read used Windows CIM only; no model, cache or performance tests were run.

| Item | Correct description | Evidence |
|---|---|---|
| GPU | AMD Radeon RX 6800 XT, conventional **16 GB GDDR6** product specification, `gfx1030` | Existing runtime observations; [AMD specification](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6800-xt.html) |
| GPU memory bandwidth | **Up to 512 GB/s**, a nominal specification rather than measured inference bandwidth | AMD specification above; replace the attachment's approximately 516 GB/s |
| CPU | AMD Ryzen 7 7800X3D: **8 physical cores / 16 logical processors** | Windows `Win32_Processor`; [AMD specification](https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-7-7800X3d.html) |
| CPU allowance | **Eight logical processors**, eight generation threads and eight batch threads | Saved presets and launcher affinity mask 255; this is not an eight-thread CPU description |
| Installed system RAM | Conventional **16 GB DDR5** kit: two 8 GB modules | Windows `Win32_PhysicalMemory`: two OCPC `MMPT2K16GD552C36` modules, each 8,589,934,592 bytes, SMBIOS memory type 34 |
| Configured RAM rate | Firmware reports **5200**; describe as DDR5-5200, not a measured memory-bandwidth result | Both modules report `Speed=5200`, `ConfiguredClockSpeed=5200` |
| Reported memory usage | Decimal **GB = 1,000,000,000 bytes** | Published observation exports; keep this separate from conventional hardware capacity labels |
| Current launcher & runtime limits (`v0.2.5+`) | **Unlocked by default** (`0` = disabled/uncapped) in both launcher and C++ guards. Optional opt-in limits via `settings.json` (`MaxSystemRamBytes`, `MinFreeRamMiB`) or env vars (`LLAMA_RAM_CEILING_BYTES`, `LLAMA_RAM_FLOOR_BYTES`, `LLAMA_COMMIT_FLOOR_BYTES`). The model and its KV cache may use the full **16 GB of VRAM**. *(Historical v0.2.4 and earlier enforced 14 GB decimal / 2,048 MiB free.)* | Current `v0.2.5` source (`RDNA2.Launcher.ps1`, `server-phase3-guard.h`) |

CPU percentages in the observations are normalized across all 16 logical processors. Eight allowed processors do not mean the reported percentages were normalized to eight. The launcher controls its owned process job; it cannot cap unrelated applications' CPU or RAM use.

VRAM figures describe the measured model process's dedicated allocation. They are not global free-VRAM measurements. Do not subtract them from the conventional 16 GB product label to claim exact headroom or infer a bandwidth bottleneck.
