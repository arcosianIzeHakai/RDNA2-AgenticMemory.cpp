# Initial independent raw-storage component

![Initial raw-storage measurements](phase2-initial-raw-storage-2026-12-10.png)

[SVG chart](phase2-initial-raw-storage-2026-12-10.svg) | [All measured bytes, timings, resources and provenance](phase2-initial-raw-storage-2026-12-10.json)

**Provisional raw component only. No runtime 95% acceptance claim.**

D: X15 SSD 1TB, reported NVMe, NTFS; official signed Microsoft DiskSpd v2.3. Sequential 1 MiB blocks, queue depth8, one thread, unbuffered (-Su), normal I/O priority, five seconds per direction/size. XML confirms OS caching disabled.

| File size | Read MB/s | Write MB/s | Separate final flush (ms) |
|---|---:|---:|---:|
| 104,857,600 bytes | 3212.627 | 3146.147 | 0.580 |
| 1,073,741,824 bytes | 3212.494 | 3150.960 | 0.489 |
| 3,221,225,472 bytes | 3217.031 | 3138.821 | 0.552 |

Decimal MB/s uses measured transferred bytes/time. The file is repeatedly swept during each window; transferred bytes exceed file size. Timed totals:48,242,884,608 read bytes and47,274,000,384 write bytes; independent untimed initialization4,399,824,896 bytes. Initializations used aligned unbuffered writes and final flush, outside timing. Newly owned scratch files were removed after measurement.

Minimum Windows available RAM10,294,386,688 bytes; DiskSpd peak resident25,296,896 bytes. Combined tool+harness resident guard192MiB and2GiB available reserve passed. Native calibration was not running concurrently.

- Initial agreed candidate only, not native selected calibration profile or matched runtime95%gate.
- Timed repeated sequential sweeps; bytes transferred exceed file size. Not a matched single-pass snapshot export/restore.
- -Su bypasses OS caching but does not enforce write-through; explicit final FlushFileBuffers time recorded separately after process exit.
- One5-second window per size/direction; no sustained/SLC-exhaustion/thermal-throttling qualification or absence claim.
- No runtime snapshot save/restore, integrity-fault/cancel test, GPU or model inference in this component.
- No second SSD interface type qualified; two installed SSDs both reportNVMe.

Raw XML hashes and official asset/executable pins are retained in the JSON. No prompt/persona/credentials or private filesystem paths are included. [Official Microsoft release](https://github.com/microsoft/diskspd/releases/tag/v2.3).

## Verified PCIe links

D:X15 and C:CorsairMP400 both negotiate PCIe3.0 x4, matching their reported controller maximum. D measured read around3.2GB/s is consistent with that interface; no lower-generation/narrow-link fallback is reported. This does not independently isolate the bottleneck. C was not benchmarked; no C throughput is inferred. Exact sanitized properties and receipt hash are in the JSON.


Resource guard scope: initial raw samples recorded2GiBAvailable and192MiBcombined tool/harnessRSS enforcement; systemcommitheadroom was not captured, so the full finalacceptance guard is not proven by this initial raw set. Native I/O separately uses512MiBemergencyfloor/14GBRSS/shared192MiBtickets. Future runtime qualification applies the stricter OUTER2GiBAvailable+192MiBsystemcommit-headroom guard and records its receipt/minima. No initial metric was rerun or reconstructed.
