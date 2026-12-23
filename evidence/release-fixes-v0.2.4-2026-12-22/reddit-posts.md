# Reddit posts and demo recording scripts

**Ready for owner review.** Copy the desired title and body into Reddit. Nothing has been posted to Reddit.

## r/LocalLLaMA

### Title

I built a Windows llama.cpp runtime for the RX 6800 XT with persistent SSD caching and a conversation archive

### Body

I’ve been working on RDNA2 AgenticMemory.cpp, a Windows HIP runtime tuned for 16 GB RDNA2 cards, especially the RX 6800 XT (gfx1030).

The v0.2.4 portable package includes a launcher, a browser chat UI and an OpenAI-compatible API. Bring your own GGUFs. The 36 presets use Q8 KV and temperature 0.4, with 29 at 262,144 context, four at 500,000 and three at 131,072. Configured context is a limit, and actual memory use and speed depend on the model and prompt.

A few things worth showing

- **Persistent prefix caching** saves compatible checkpoints to SSD. Restore checks the model, adapters and scales, and causal prefix. Keep the same persistent data directory across sessions.
- **Conversation archive** preserves original messages and tool results as sources. Compaction can remove older turns from the working prompt while the originals remain available for retrieval. The context and output budgets determine when compaction runs.
- **CPU helpers** can handle embeddings, reranking and small-model reasoning alongside the GPU model. You need to supply compatible helper models.
- **Runtime controls** include cache status, logs and telemetry. The UI has a Glass box view and an optional desktop HUD.
- **Msty** has an optional setup for an existing supported installation. The shared router must stay running, and the local provider needs its printed API URL.

For some numbers from recorded tests

- A historical B1-9B Q8 run used 262,144 configured context with 3,441 populated prompt tokens. It decoded 512 tokens at 47.80 tok/s while the three CPU helper requests overlapped generation. Their observed times were about 469, 469 and 480 ms.
- A paired Qwen3.8-9B Q8 SSSD test used Q8 KV, flash attention and 128 output tokens, with A/B/B/A repeated three times. Agent replay reached 107.12 vs 42.11 tok/s (2.54×). Adversarial content reached 26.59 vs 27.78 tok/s (−4.3%). SSSD is enabled in all 36 presets and has an acceptance gate.

These are historical measurements on specific binaries and workloads. Their binary hashes differ from the current package. They do not predict performance at a fully populated 262K context.

The runtime also has a gated CPU training loop for a small runtime MLP head. It does not fine-tune the base LLM, and a loaded head alone does not establish a serving-quality gain.

Source: https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp

If you try it on a 6800 XT or another 16 GB RDNA2 card, I’d be interested in your model, driver, prompt length and results, especially after restarting a long conversation.

## r/AMD

### Title

Windows HIP llama.cpp runtime for the RX 6800 XT with SSD prefix caching

### Body

I’ve been building RDNA2 AgenticMemory.cpp for 16 GB RDNA2 cards on Windows, with the RX 6800 XT (gfx1030) as the main target.

The portable v0.2.4 package includes a launcher, browser chat and an OpenAI-compatible API. Models are separate GGUF downloads. It has persistent SSD prefix checkpoints and a conversation archive for retrieving older sources after compaction.

One historical B1-9B Q8 test reached 47.80 tok/s with 3,441 populated prompt tokens and a 262,144 context limit, while three CPU helper requests overlapped generation. A separate paired Qwen3.8-9B Q8 SSSD test measured 2.54× on agent replay and −4.3% on adversarial content. These runs used older binary hashes and specific workloads. SSSD is enabled in the presets with an acceptance gate.

I’d like to hear how other RDNA2 owners get on, particularly which driver and model you use and whether cache restore works after a restart.

## Recording scripts

Record actual runtime behavior with a non-private test conversation. These are shot lists for a roughly 60-second clip each, not completed recordings. Verify the observed result before adding a caption.

### Demo 1 — Archive and restart

- 0–10 s: Show the launcher URL, selected preset and browser chat. Hide local paths and API keys.
- 10–23 s: Send a short message containing a harmless unique fact, then several follow-up turns.
- 23–38 s: Show the archive or runtime status available in the UI. Restart with the same data directory if practical. Cut the loading wait and label the cut.
- 38–52 s: Reopen the same conversation and ask for the original fact. Show the retrieved source or cache status if the runtime reports it.
- 52–60 s: Caption the model, configured context, populated prompt length if available, and what was actually verified. A short chat does not demonstrate compaction.

### Demo 2 — Runtime controls and AMD setup

- 0–12 s: Show the RX 6800 XT and driver version in a system information view, then the chosen preset in the launcher.
- 12–25 s: Send a short generation in the browser and show the live activity.
- 25–40 s: Open Glass box and show available cache or telemetry fields. Keep the model and actual observed rate visible if shown.
- 40–52 s: Enable advanced Settings and show CPU models or Runtime. Avoid changing settings during the recording.
- 52–60 s: Caption the hardware and model. Explain that the historical benchmark numbers were measured separately.
