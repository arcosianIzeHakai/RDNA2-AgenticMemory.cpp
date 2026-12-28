# Model-family license matrix

Scope: the eight media model families declared in the server-owned catalog
[`packaging/windows/config/media-model-catalog.json`](../../packaging/windows/config/media-model-catalog.json)
(catalog version `2026-12-25.1`), plus the non-catalog families recorded as
deferred/gated in this tree. Package identity: `v0.2.6.2`
([`packaging/windows/version.json`](../../packaging/windows/version.json)).

> **No model weights are bundled or redistributed** in the runtime package.
> The catalog "matches local files only; nothing is downloaded", profiles
> reference local files the user obtained themselves, and the package license
> manifest records `model_weights_projectors_templates_bundled: false`
> ([`dependency-license-manifest.json`](windows-release/dependency-license-manifest.json)).
> Runtime support is not a license grant. Each row below records only what is
> verifiable in this source tree; where primary evidence (license text,
> upstream repository/revision) is not recorded in-tree, the row says so
> explicitly instead of asserting terms.

Evidence grades used below:

- **Complete** — license name, upstream repo + revision and terms are recorded
  in-tree (or in the provenance record the in-tree docs cite).
- **Asserted in-tree** — a license name is recorded in in-tree docs, but no
  license text, repository/revision pin, or per-component split is recorded in
  this source tree. The missing primary evidence is named per row.
- **Unknown** — no verifiable license assertion in-tree beyond a hedged note.

Preset files checked: `packaging/windows/examples/media-profiles.example.json`
(placeholder paths only, no license fields),
`packaging/windows/config/audio-profiles.example.json` (Stable Audio 3 /
Qwen3-TTS example profiles, no license fields), and the 36 LLM presets in
`packaging/windows/presets/models.json` (no license/redistribution fields;
LLM model licenses are therefore out of scope here and are not asserted).

## Catalog families (8)

| Catalog family (`kind`) | Components in catalog | License (in-tree evidence) | Grade | Bundled / redistribution | Source URL / revision evidence |
| --- | --- | --- | --- | --- | --- |
| `flux2` — FLUX.2 image bundle (`image`) | `diffusion_path` (.gguf), `encoder_path` (.gguf, Qwen3), `vae_path` (.safetensors) | Diffusion (FLUX.2 Klein 9B Q8): **FLUX Non-Commercial License** — non-commercial only. Encoder (Qwen3-8B Q8): **Apache-2.0**. VAE (FLUX.2 Klein VAE): **Apache-2.0** | **Complete** for the qualified local checkpoint set recorded in [`media-generation-progress.md`](media-generation-progress.md) (FLUX.2 provenance section: repos, revisions `6db9b2d0…` / `a6adef13…` / `5b3abca5…`, LFS ids, SHA-256s; full record in the workspace `evidence/flux2-model-provenance.json` cited there) | Not bundled; not redistributed. Users obtain weights from the upstream repos below under each license | Diffusion: `unsloth/FLUX.2-klein-9B-GGUF` @ `6db9b2d0479c98795589c94c9beef5cc818c6966`. Encoder: `unsloth/Qwen3-8B-GGUF` @ `a6adef130ffb23ddaf1a62fec9dced968c9bc482` (base `Qwen/Qwen3-8B`, Apache-2.0). VAE: `Comfy-Org/Flux-2-Klein-4B` @ `5b3abca5c0dc1ecd4eaf3340868d09063fc1c965` |
| `qwen_image` — Qwen-Image bundle (`image`) | `diffusion_path` (.gguf), `encoder_path` (.gguf/.safetensors), `vae_path` (.safetensors) | **Unknown per component.** The only in-tree note ([`media-generation-configuration.md`](media-generation-configuration.md), license matrix) says "Apache-2.0 (verify specific checkpoint)" — a hedged assertion, not evidence | **Unknown** | Not bundled; not redistributed (catalog matching is local-file only) | **Missing:** no upstream repo, revision, or license text for any component is recorded in this source tree. Owner must record the specific checkpoint repo/revision + license text per component before any license claim is made |
| `wan_ti2v` — Wan 2.2 TI2V video bundle (`video`) | `diffusion_path` (.gguf), `encoder_path` (umt5 .gguf), `vae_path` (.safetensors) | **Apache-2.0 (Wan 2.2)** asserted in-tree for the family, naming `wan2.2_vae.safetensors` and `umt5-xxl-encoder-Q8_0.gguf` ([`media-generation-configuration.md`](media-generation-configuration.md)) | **Asserted in-tree** | Not bundled; not redistributed | **Missing:** no repo/revision pin or license text in this source tree for diffusion, encoder, or VAE |
| `wan_s2v` — Wan 2.2 S2V audio-driven video bundle (`video`) | `diffusion_path` (.gguf), `encoder_path` (umt5 .gguf), `vae_path` (.safetensors), `audio_encoder_path` (wav2vec .safetensors) | **Apache-2.0 (Wan 2.2)** asserted in-tree for the family, naming `wan_2.1_vae.safetensors` and `wav2vec2_large_english_fp16.safetensors` ([`media-generation-configuration.md`](media-generation-configuration.md)) | **Asserted in-tree** | Not bundled; not redistributed | **Missing:** no repo/revision pin or license text in this source tree for any component (diffusion, umt5 encoder, VAE, wav2vec2 audio encoder) |
| `ltx2` — LTX joint video + audio bundle (`video`) | `diffusion_path` (.gguf), `encoder_path` (gemma .gguf), `vae_path`, `audio_vae_path`, `embeddings_connectors_path` (.safetensors) | **LTX-2.x Community License** (recorded with a < \$10M USD revenue condition) for LTX-2.3 22B distilled; **Gemma encoder under Gemma Terms of Use** ([`audio-streaming-and-next-models.md`](audio-streaming-and-next-models.md), [`media-generation-configuration.md`](media-generation-configuration.md)) | **Asserted in-tree** | Not bundled; not redistributed | **Missing:** no repo/revision pin or license text in this source tree; per-component split (diffusion vs VAEs vs connectors) and the exact Gemma version/terms are not recorded in-tree beyond "Gemma 3 12B encoder" |
| `stable_audio` — Stable Audio 3 model (`audio`, task `gen`) | `model_path` (.gguf); variants in [`audio-profiles.example.json`](../../packaging/windows/config/audio-profiles.example.json): small-music, small-sfx, medium | **Stability AI Community License** ([`audio-streaming-and-next-models.md`](audio-streaming-and-next-models.md) per-variant table; [`media-generation-configuration.md`](media-generation-configuration.md)) | **Asserted in-tree** | Not bundled; not redistributed | **Missing:** no repo/revision pin or license text in this source tree; commercial revenue/registration thresholds under the Community License are not recorded in-tree (the in-tree note only says to verify them) |
| `qwen3_tts` — Qwen3-TTS speech model (`speech`, task `tts`) | `model_path` (.gguf) | **Apache-2.0** ([`audio-streaming-and-next-models.md`](audio-streaming-and-next-models.md); [`docs/releases/v0.2.6.3-windows-hip.md`](../releases/v0.2.6.3-windows-hip.md) license notices) | **Asserted in-tree** | Not bundled; not redistributed | Partial: recorded as `audio-cpp/audio.cpp-gguf` @ `b0cc520b36eb` (short pin) in [`audio-streaming-and-next-models.md`](audio-streaming-and-next-models.md). **Missing:** full revision and license text in this source tree |
| `kokoro_tts` — Kokoro speech model (`speech`, task `tts`) | `model_path` (.gguf); runtime additionally uses the bundled static eSpeak-ng 1.52.0 phonemizer (runtime component, not weights) | Weights: **Apache-2.0** asserted in-tree ([`audio-streaming-and-next-models.md`](audio-streaming-and-next-models.md), [`media-generation-configuration.md`](media-generation-configuration.md)). Runtime phonemizer: **GPL-3.0-or-later eSpeak-ng 1.52.0** statically linked in `audiocpp.dll` — see [`AUDIO-LICENSES.md`](../../AUDIO-LICENSES.md) and [`THIRD_PARTY_NOTICES.md`](windows-release/THIRD_PARTY_NOTICES.md) | **Asserted in-tree** (weights); **Complete** for the runtime phonemizer (license text + source offer in-tree/package) | Weights not bundled; not redistributed. The eSpeak-ng runtime *is* bundled (binary + data + source offer), under GPL-3.0-or-later | Weights: **missing** repo/revision pin and license text in this source tree. Phonemizer: see THIRD_PARTY_NOTICES inventory (pinned tarball hash `bb433810…`) |

## Non-catalog families recorded in-tree (not supported, not bundled)

These appear in in-tree feasibility/qualification docs but have **no entry in
`media-model-catalog.json`** and no profile support. They are listed so the
matrix is complete against the tree's own records; no license terms beyond
what is recorded in-tree are asserted.

| Family | Status | License as recorded in-tree | Grade / missing evidence |
| --- | --- | --- | --- |
| LTX-2.5 22B | Gated, not qualified; HF-gated companions requiring account license acceptance + token ([`audio-streaming-and-next-models.md`](audio-streaming-and-next-models.md)) | LTX-2.x Community License (same recorded < \$10M condition) | **Asserted in-tree**; no license text/revision in-tree; access evidence missing by design (gated) |
| JoyAI-Echo 1.5 | Deferred, not ported/bundled/qualified | "Restricted academic / non-commercial" | **Asserted in-tree** (label only); **missing:** license text, repo, any terms |
| TaoMate-HD / MiniMax H3 | Deferred, not ported/bundled/qualified | "Regional license restrictions (US/EU/UK/KR)" | **Asserted in-tree** (label only); **missing:** license text, repo, region terms |
| Stable Video Infinity (SVI) LoRA | Optional/deferred LoRA chaining on Wan 2.1/2.2; not a catalog family | "Upstream LoRA license" | **Unknown** beyond that label; **missing:** which LoRA, repo, license text |

## Summary counts

- Catalog families: 8. **Complete: 1** (`flux2`, for its recorded qualified
  checkpoint set). **Asserted in-tree: 6** (`wan_ti2v`, `wan_s2v`, `ltx2`,
  `stable_audio`, `qwen3_tts`, `kokoro_tts` weights). **Unknown: 1**
  (`qwen_image`).
- Non-catalog rows: 4 (3 asserted-in-tree labels, 1 unknown).
- Bundled weights: none, for every row.

To upgrade an "Asserted in-tree" row to "Complete", the owner must add, per
component, the upstream repo + revision and a copy or pinned URL of the
license text to this tree (e.g. alongside the catalog) — the catalog format
carries no license fields, and none are invented here.
