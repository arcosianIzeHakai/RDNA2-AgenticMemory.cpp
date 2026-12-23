# Memory archive and 262,144-context compaction

![Memory archive and 262,144-context compaction report](memory-archive-compaction.png)

This report records the supplied long-context run for `Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf` on the RX 6800 XT. The owner reports that repeated compaction, long-turn completion, post-restart SSD restore, and exact planted-fact recall all passed. The report uses the measured values present in the run record; it does not infer missing TTFT, peak-memory, or final-turn throughput values.

## Run configuration and recall check

| Item | Recorded value |
| :--- | :--- |
| Device | AMD Radeon RX 6800 XT (`ROCm0`) |
| Model | `Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf` |
| Allocated context | 262,144 tokens |
| Compaction trigger | 85% of allocated context, at safe request boundaries |
| First prompt | 27,730 newly processed tokens; initial cache creation |
| Final recall | `ZETA-9918`; `C:\plant\valves_262k.json`; `+/-0.4 bar cold drift` |
| Owner-reported checks | Repeated compaction, long-turn completion, restart restore, exact fact recall: pass |

## Recorded cache and compaction metrics

| Stage | Event | Cached/restored or captured tokens | New tokens | Time / throughput | Snapshot size |
| :--- | :--- | ---: | ---: | :--- | ---: |
| Turn 2 | Setup restore | 190 | — | 54.6 ms | — |
| Turn 2 | Turn checkpoint saved | 26,663 | — | 1.19 s | — |
| Turn 2 | Rolling snapshot saved | 99,417 | — | 3.54 s | approx. 1.94 GB |
| Turn 3 | SSD turn checkpoint restore | 26,663 | 144,305 | 439.7 ms; 320.9 tok/s prefill | — |
| Turn 3 | Rolling snapshot saved | 170,959 | — | 6.06 s | approx. 3.24 GB |
| Turn 4 | Compacted request and setup restore | 190 setup tokens | 39,739 | 51.1 ms restore; 85.87 s prefill; 462.77 tok/s | 39,929 requested tokens |
| Following cycle | Compacted request and setup restore | 190 setup tokens | — | 53.7 ms restore | 32,882 requested tokens |
| Later long turn | SSD turn checkpoint restore | 98,213 | 74,193 | 1.488 s restore | 1.765 GB |
| Later long turn | Rolling snapshot saved | 172,397 | — | 6.435 s | approx. 3.322 GB |
| Later compaction cycle | Rolling snapshot saved | 76,246 | — | 2.808 s | approx. 1.540 GB |

The historical progress record also reports a 39,937-token compacted projection and subsequent 32,890- and 76,255-token requests. These are request sizes, not additional cache-hit measurements.

## Reading these results

- The initial 27,730-token prompt was a cold cache creation. Subsequent exact setup and turn checkpoints restored from SSD as listed.
- Compaction changes the active chat projection. The unchanged setup prefix and valid checkpoints can be restored; tokens in a changed suffix must be evaluated again.
- The run record includes one intermediate available-RAM-reserve fallback to normal prefill. The prompt and previous snapshot were preserved. The owner reports the final workflow passed, but a zero-fallback rate is not claimed here.
- TTFT and peak-memory values for this 262,144-context run were not supplied and are not estimated.

The original v0.1.9 six-model Q8 load/inference table and all historical cache/TTFT metrics remain in the [README](../../README.md) and the [Q8 qualification report](q8-qualification.md).

## Fresh-reboot follow-up

The streamed test on the rebuilt server recorded **1.201 s live-follow-up TTFT** and **3.106 s after-restart TTFT**. After restart, 5,024 of 5,106 tokens were restored from SSD, the remaining 82 were processed, and the planted code/path/caveat were recalled. Complete-log review of the separate earlier full-context run found two available-RAM-reserve restore refusals. See the [fresh-reboot report](rolling-cache-reboot-2026-12-07.md), [JSON](rolling-cache-reboot-2026-12-07.json), [PNG](rolling-cache-reboot-2026-12-07.png), and [SVG](rolling-cache-reboot-2026-12-07.svg).

## Oversized tool-result and long-document checks

These focused live checks used a fresh temporary SSD cache, `Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf`, `q8_0/q8_0` KV, and a 32,768-token context. The document and tool result were each 283 KB and included a planted record in the middle. TTFT is measured to the first generated text or tool-call token; total request duration is not substituted for TTFT.

| Scenario | Prompt tokens | Cached tokens | New tokens | TTFT | Generated | Result |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Live tool call | 330 | 0 | 330 | 1.592 s | 33 | `read_text_file` called with the requested path |
| 283,458-byte tool result | 1,290 | 310 | 980 | 2.412 s | 69 | Exact middle record ID, path, and caveat returned |
| Tool-result follow-up after restart | 1,379 | 902 | 477 | 3.284 s | 55 | Exact fields recalled; 902 of 905 common-prefix tokens restored (3-token recurrent alignment) |
| 283,548-byte document | 3,259 | 22 | 3,237 | 148.163 s | 142 | Processed as 9 ordered chunks; exact middle record returned |
| Document follow-up after restart | 4,245 | 3,255 | 990 | 4.199 s | 61 | Exact record recalled; rolling SSD state restored |

The document request's TTFT includes the nine internal chunk-reading passes before the final response began; the 3,259-token usage count describes the compacted final request, not the total tokens evaluated across those internal passes. The restart follow-ups restored the compacted rolling state and answered from its retained evidence.

Each isolated run began with an empty test cache, so its first request was a cold prefill. This is expected cache creation, not an SSD-disabled request. Later requests and restart follow-ups used SSD checkpoints. New or changed prompt suffixes still require evaluation; only identical valid prefixes can be restored.

## Multiple documents, each larger than context

A live direct-server run sent two separate text document parts in one user message. Each document was independently larger than the configured 32,768-token context. The server archived the complete original message, processed the combined text as eight ordered chunks, fit the final prompt inside context, and returned the planted exact values for both documents. The same values were recalled after a full server restart, with a rolling SSD snapshot restore. The run used NGL 99, batch 512, micro-batch 16, 8 threads, Flash Attention, and a 256-token output cap; it was not an Msty UI test.

| Measurement | Recorded result |
| :--- | :--- |
| Model / context / KV | `Qwen3.8-9B-distill-heretic_nvfp4_q8_0.gguf`, 32,768 tokens, `q8_0/q8_0` |
| Document-worker settings | 96-token note cap; initial chunk target `min(2 MiB, max(32 KiB, 4 × context tokens))`, halved when rendered prompt needs more room |
| Document A / B tokenized size | 35,073 / 35,069 tokens (each individually exceeds context) |
| Chunk processing | 3 ordered chunks; no context-size error |
| First response | HTTP 200; exact IDs, paths, and caveats returned; 151.549 s TTFT |
| First final prompt usage | 2,517 prompt tokens, 20 reported cached tokens, 137 generated tokens |
| Full-source archive | Verified by retrieving the archived source and checking both planted records |
| Restart follow-up | HTTP 200; exact values returned; 3.489 s TTFT |
| Restart prompt usage | 3,217 prompt tokens; 2,513 cached/restored; 704 new; 144 generated |
| Rolling snapshot | Restored after restart; snapshot payload 98,949,492 bytes |

A separate tool-boundary run passed a 37,556-token tool result (larger than the same 32,768-token context) through the compacting path. It returned HTTP 200 with the exact planted ID, path, and caveat in 3.557 s TTFT; the active prompt was 1,343 tokens with zero cached tokens on this new conversation. The tool result was represented by an archive pointer plus exact requested fields. Full values are in the [tool-result JSON](oversized-tool-result-2026-12-07.json).

The first-response TTFT includes all three internal chunk-reading passes before the final answer began; the 2,517-token usage count is only the compacted final request and excludes those internal passes. The 151.549-second TTFT is therefore a real latency cost of synchronous same-model document processing. Compared with the initial eight-chunk implementation run, the updated chunk sizing reduced the worker count to three while preserving exact recall; the same-model passes still dominate TTFT. The test cache was empty initially, so the initial request was cold. It demonstrates that two text documents individually above context can complete without a context-length rejection and preserve exact labeled facts across restart. It does not establish the same result for every model, every context size, arbitrary image/PDF attachments that are not text-extracted by the client, or arbitrary semantic recall. See the [focused data](oversized-multidoc-2026-12-07.json), [PNG](oversized-multidoc-2026-12-07.png), and [SVG](oversized-multidoc-2026-12-07.svg).
