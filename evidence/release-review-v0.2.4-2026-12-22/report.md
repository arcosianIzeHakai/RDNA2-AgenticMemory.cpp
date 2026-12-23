# v0.2.4 release review

Reviewed on 2026-12-22 America/New_York, finishing 2026-12-23 UTC.

The review covers `D:\Codex\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4`, its pending README/Reddit draft, current production source, packaged launchers and UI, provenance, and supporting receipts. Three independent reviewers examined runtime behavior, UI/integrations, and benchmark/documentation evidence.

The package integrity checks pass and its empty-model server/UI work. Publication still needs the specific integration, packaging and documentation corrections below. A manifest pass alone establishes file integrity. It does not establish every feature's end-to-end behavior.

## Verified current contents and behavior

- All **1,452 manifest entries** match their recorded size and SHA-256. The immutable package contains **1,453 files**, including the manifest. There are no unlisted files outside `user-data/`.
- The launcher's native identity check passes for **43 executables/DLLs**. The principal server, implementation, llama and HIP modules match the current `build/phase7-rocm102/bin` copies.
- The directory validator returns `pass: true`, `release_gate: owner_accepted`, `strict_storage_gate_passed: false` with `--allow-pending --ignore-user-data`. The owner-accepted storage waiver is explicitly historical.
- All **36 presets** pass the shipped preset validator. Every preset uses Q8 K/V, temperature 0.4 and SSSD. Their contexts are **29 × 262,144**, **4 × 500,000**, and **3 × 131,072**.
- All **21 packaged PowerShell scripts** parse successfully.
- All **309 packaged web UI files** match the current `ui/apps/chat/dist` bytes.
- The shipped executable starts in private router mode with an empty model directory. Fourteen HTTP responses cover models, root UI, runtime index, capabilities, status, CPU models, config, feature status, logs and activity, plus rejection behavior. No model was listed or loaded. Process exit was zero.
- Browser review reached Library, Settings, CPU-model cards, Runtime and Glass box. Runtime showed **84 ops**. Static route review confirms **109 method combinations**. Library and Glass box use hash routes, `/#/library` and `/#/glassbox`. A bare `/library` returning 404 is outside that UI routing scheme.
- CPU cards accurately reported all three deliberately unavailable private model paths as not configured/not loaded. The UI's `/tools` 403 was expected because this private router was launched without native tools.
- Current source implements automatic transcript-based archive identity, token-budget-aware compaction, adapter/scale-bound SSD identity, and CPU-only helpers. The historical LoRA SSD bypass described in an older progress entry is superseded by the current adapter-aware path.

Exact review evidence is in [package-review.json](package-review.json) and [smoke-receipt.json](smoke-receipt.json). The validator and parser results are recorded in [validation-summary.json](validation-summary.json).

## Findings requiring correction

### 1. The optional Msty setup points at a policy/sidecar the portable launcher does not generate

**High priority, concrete static integration mismatch.**

`scripts/msty/Setup-Msty.ps1:49` writes the locator with `<package>/auto-ssd-cache/policy.json`. The injected reader in `patch-model-selection-autoload.cjs:37–41` requires a basename of `policy.json` and reads sibling `model-presets.json`. The portable launcher instead calls `New-Rdna2CachePolicy` without an override at `RDNA2.Launcher.ps1:477`, and `RDNA2.Cache.ps1:297` writes `<data>/auto-ssd-policy.json`. Neither expected legacy file exists in this package. `refresh-policy.py` can generate the old sidecar, but the reviewed launcher/setup flow does not call it.

The setup also patches an existing Msty installation. It does not install this package's native binaries into Msty's runtime folder. The bundled `docs/msty-integration.md` describes a separate manual copy procedure and an older machine-specific deployment.

Required correction is a single consistent locator, policy and preset-sidecar lifecycle for a fresh installation, plus explicit runtime selection/install behavior. Qualify that targeted flow on a disposable supported Msty fixture or an owner-approved installation. This review did not patch or launch the installed Msty app.

### 2. The release folder includes live installation data outside the distributable manifest

**High priority for publishing this directory or a ZIP made from it.**

The directory contains **1,945 files / 4,788,933,548 bytes**. Its **492 unlisted `user-data/` files total 4,038,970,056 bytes**, including approximately 4.03 GB of SSD cache, 79 archive files, launch logs, saved paths/settings, temporary files, and a copied web UI.

The immutable release is 749,963,492 bytes. The validator's ignore-user-data mode validates that immutable portion only. Distribute that clean file set through the package builder or an equivalent manifest-controlled export. Preserve this existing live installation's data. This finding does not authorize deleting the owner's cache or archive.

### 3. Binary identity reports describe superseded native files

**High priority for evidence correctness.**

Five rows in `reports/binary-identity.json` differ from actual current artifacts. For example:

| Artifact | Actual current SHA-256 | Stale report SHA-256 |
| --- | --- | --- |
| llama-server.exe | `38b664dde870378e0e33694155bc13a1992870712e7e90e7a3a3d1b3d0bb29b7` | `a35e3336551653d0a4dfa47865cfc8029fb823b7da7cd2f5e5f0f5084cbca14a` |
| llama-server-impl.dll | `6c03a422ba2dbe19246eb6330f42b3b24a262c16ee5b4a03bd1f1be652cf7725` | `d65c9789f7414b041ee61a0eff3e62e853ade55a54558d3e444867f23c94fe07` |

`package-manifest.json` and the current `final_native_build.artifacts` in `build-provenance.json` agree with the actual files. `MANIFEST.md`, `docs/msty-integration.md` and some prose identity tables still describe the previous files. Regenerate current identity tables and label older receipts with the binaries actually measured.

The final-native provenance explicitly says its hashes were captured from the package itself after `--version`; the inherited storage gate was measured on earlier artifacts. Preserve that distinction when describing qualification of the latest package.

### 4. The README/Reddit draft incorrectly calls self-training a stub

**Medium priority, materially understates the implemented code.**

Draft lines 92 and 171 say the shipped trainer is a stub and produces no weights. Current `server-self-trainer.cpp:330` implements dataset training and serialized runtime-head output. `server-runtime-hub.cpp:2738–2741` installs that trainer, and `3827–3851` handles gated training/loading.

Describe the actual CPU runtime-head training and its gates. Distinguish its small runtime MLP output from base-LLM/LoRA fine-tuning. The review found only the declaration and definition of `self_training_score`, so the presence of a loaded head alone does not establish a downstream serving-quality benefit.

### 5. Benchmark numbers are real but the draft changes their scope

**Medium priority.**

| Claim | Evidence-backed wording |
| --- | --- |
| 47.80 tok/s with three CPU helpers | Historical B1-9B Q8 test, **262,144 configured context**, **3,441 populated prompt tokens**, **512 generated tokens**. Helper calls overlapped generation and took 469.11/468.86/479.60 ms. The measured binary hashes differ from the latest package. |
| 282/276 ms versus 2,068 ms | Real multimodal image-cache result on **synthetic digit/disc PNGs with changed question text**. The measurement was not an actual desktop screenshot timing. |
| SSSD 2.54× and −4.3% | Paired Qwen3.8-9B Q8 test, Q8 KV, FA enabled, **128 output tokens**, A/B/B/A × 3. Agent replay was 107.12 versus 42.11 tok/s. Adversarial content was 26.59 versus 27.78 tok/s. |

Sources include `evidence/cpu-model-workers-2026-12-14/concurrent-flash-on-stream/concurrent-live-results.json`, `docs/design/cpu-memory-workers.md:54–70`, and progress entries GPU-77 and GPU-99. Retain these numbers with those conditions and their historical identities. Replace “repeated screenshot” in draft line 169 with the measured image experiment.

### 6. The Settings walkthrough describes the old grouping

**Medium priority.**

In the reviewed UI, General and Logs are immediately visible. Enabling advanced settings reveals Writing, Messages, Models, Sampling & Penalties, Voice, Runtime, CPU models and Developer in the empty-router configuration. Agent/Tools visibility depends on agent support, and MCP/Skills has its own dialog controlled through MCP enablement.

The draft lists Display, Data and MCP/Skills as ordinary Settings sections. Rewrite the walkthrough around the current rendered layout and its feature-dependent sections. Direct import/export controls are in General. Include the advanced-settings switch before instructing readers to open CPU models or Runtime.

### 7. Current-facing version labels and SSSD explanations conflict

**Medium priority.**

- `README-FIRST.txt:1` says v0.2.3.
- `presets/models.json:3` says `v0.2.3-HIP-Runtime`.
- All 36 actual presets select SSSD. The draft's “SSSD is enabled” statement is correct, while Reddit line 169's “opt-in-friendly” needs clarification.
- Historical `reports/final-report.md` still says 44 presets with speculation off, and some gate/report sections retain superseded open items. Keep the evidence and explicitly mark the older decisions as superseded by the newer result.

### 8. Packaged documentation contains unresolved paths and provenance references

**Medium priority.**

The link scan found **271 unresolved local Markdown targets**, predominantly historical/source-only paths in the copied progress ledger. Fix current user-facing links first and convert historical source references to stable repository links or clearly labelled source-tree paths.

Examples include the v0.2.4 release document's `../rdna2/logs.md`, `../remoe-router-delta.md` and `../beellama-features.md`. The pending draft uses source-tree paths `packaging/windows/presets/models.json`, `tools/browser-extension`, `docs/releases/v0.2.4-windows-hip.md` and `benchmarks/rx6800xt/`, while the portable package uses `presets/models.json`, `browser-extension/`, `docs/v0.2.4-windows-hip.md` and `reports/`.

`THIRD_PARTY_NOTICES.md:45` references absent `source-equivalence.json` and `runtime-copy-manifest.json` and describes four modified modules plus a v0.5.1 distribution. Reconcile that origin paragraph with the current provenance. The listed license files and license hashes pass package validation.

The old GitHub memory quickstart URL does resolve through a redirect to the current repository. It is not counted as a dead link.

### 9. Integration instructions need clear defaults and prerequisites

**Lower priority, usability.**

- Port 8080 is a default. The launcher selects another free port when needed, so use the URL it prints.
- The OpenCode provider configuration described in the draft is a host example. The package contains `config/opencode-agents.json`, and does not ship the cited ready-to-use provider `opencode.json`.
- `Setup-Msty.cmd` currently executes tool-guard installation before the identity/autoload patches. Its Python prerequisite applies to that combined flow, even though prose calls the guard optional.
- A 262K preset is not the context of every model. Use the actual 29/4/3 distribution above.

## Cache and compaction scope

Current code supports anonymous Chat Completions identity from transcript lineage and validates exact causal prefixes before restoring. Follow-ups must include the appropriate transcript or durable identity and use the same persistent storage.

The compaction trigger considers both 85% of configured context and reserved output budget. There remain explicit refusals for an irreducible pinned prefix/active turn that cannot fit. SSD transactional admission also has supported task-geometry and speculative-state conditions. The current single-slot release presets satisfy the usual geometry, but the README should state the supported automatic path accurately. This review does not certify zero misses for every possible request, rewritten prefix, model identity or arbitrary client configuration.

## Review boundaries and disposition

The review made no release, launcher, model, preset, cache, archive or application installation edits. It created only review evidence and temporary isolated router data. No model was loaded and no new throughput benchmark was run. Browser inspection changed only local preferences for the private ephemeral origin. The private server was stopped and its browser tab closed.

The current source contains considerably more implementation than the older marked catalog described in the previous conversation. The newest receipts and actual code were used here; older “not established” classifications were not treated as current failures.

After the private router exited, its superseded scratch fixture was moved to `D:\RDNA2-Delete-Pending\release-review-v0.2.4-20261222`. The report, reproduction script, response receipt and server log remain in this evidence directory. [Cleanup mapping](cleanup.json) records the original location. The release folder's `user-data/` was left in place. The package manifest SHA-256 remained `1f26ca361969534777b61297b74d8df9dd9bca08fd24e5f085ad14af3d218cd5` through the review.

The release has a working core and current built UI. Resolve findings 1–3 and reconcile the draft/current-facing documentation before approving its public claims. Keep the pending-review marker and owner publication approval gate. A clean manifest-controlled distributable and the targeted Msty integration evidence are the remaining release-review deliverables.
