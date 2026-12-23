# Fresh independent raw component at exact engine-framed file lengths

![Initial raw-storage measurements](phase2-matched-raw-storage-2026-12-10.png)

[SVG chart](phase2-matched-raw-storage-2026-12-10.svg) | [All measured bytes, timings, resources and provenance](phase2-matched-raw-storage-2026-12-10.json)

**Provisional raw component only. No runtime 95% acceptance claim.**

D: X15 SSD 1TB, reported NVMe, NTFS; official signed Microsoft DiskSpd v2.3. Sequential 1 MiB blocks, queue depth8, one thread, unbuffered (-Su), normal I/O priority, five seconds per direction/size. XML confirms OS caching disabled.

| File size | Read MB/s | Write MB/s | Separate final flush (ms) |
|---|---:|---:|---:|
| 104,865,792 bytes | 3212.912 | 3150.761 | 0.921 |
| 1,073,750,016 bytes | 3213.959 | 3138.807 | 0.479 |
| 3,221,241,856 bytes | 3220.238 | 3116.845 | 0.747 |

Decimal MB/s uses measured transferred bytes/time. The file is repeatedly swept during each window; transferred bytes exceed file size. All exact transferred-byte totals are retained in the JSON. Initializations used aligned unbuffered writes and final flush, outside timing. Newly owned scratch files were removed after measurement.

Exact resource minima/peaks are retained in the JSON. Combined tool+harness resident guard192MiB and2GiB available reserve passed. Native calibration was not running concurrently.

- One geometry-matched raw set only; final native95%release evidence remains incomplete.
- Exact file lengths/block/QD/mode match engine component geometry, but DiskSpd uses repeated whole-block timed sweeps, not a finite framed export/restore lifecycle.
- -Su disables OS caching, not write-through. Explicit post-write final FlushFileBuffers durations are separate, not silently included in the disk-only timed rate.
- No long sustained/SLC exhaustion/thermal claim, and no definitive SSDGC or software attribution.
- Only D NVMe benchmarked; C PCIe3x4 inventory remains unbenchmarked.
- Native emergency guard and stronger outer qualification guard are distinct. Actualouterminima are recorded; no standalone native/model memory claim.

Raw XML hashes and official asset/executable pins are retained in the JSON. No prompt/persona/credentials or private filesystem paths are included. [Official Microsoft release](https://github.com/microsoft/diskspd/releases/tag/v2.3).

## Verified PCIe links

D:X15 and C:CorsairMP400 both negotiate PCIe3.0 x4, matching their reported controller maximum. D measured read around3.2GB/s is consistent with that interface; no lower-generation/narrow-link fallback is reported. This does not independently isolate the bottleneck. C was not benchmarked; no C throughput is inferred. Exact sanitized properties and receipt hash are in the JSON.

* Exact physical lengths:104,865,792 /1,073,750,016 /3,221,241,856 bytes (100MiB+8KiB /1GiB+8KiB /3GiB+16KiB), matching the prior CPU engine component geometry. One fresh5second window per direction/size, same1MiB/QD8/unbuffered profile. This demonstrates nearby raw sample rates, not controlled attribution of native stalls or sustained SSD behavior. DiskSpd repeats whole-block sequential sweeps and amortizes setup/flush; engine snapshots are finite framed exports with integrity, copy, publication and durableflush. Those access/lifecycle differences remain explicit; this alone cannot close the95%end-to-end gate. Native engine reference source is the separate initial component; this raw set contains no native save/restore or GPU/model measurements.
