# Publication repair — 2026-12-23

The published source snapshot `8fa5369` omitted the newer Argus workflow, inference bridge, related UI changes and packaging helpers. Those source inputs have been recovered from recorded edits and captured file output. The current source includes the four-model mission workflow, per-model results and reviews, Definition of Done integration, checkpoint corrections and production UI packaging.

The [source recovery receipt](rdna2/windows-release/v0.2.4-source-recovery.json) records 47 restored files, their hashes and provenance. Some interface declarations and CMake registrations were reconstructed against the recovered definitions. The compiler check also restored the shared special-token helper and corrected diagnostic logging calls for MSVC. These repairs are identified in the receipt.

Validation completed with CPU-only CMake configuration, syntax checks of six server translation units, 42 passing inference component checks, and syntax/import checks for the five packaging modules. No GPU model was loaded and no new ROCm binary was built during this repair. A byte-identical rebuild of the earlier dirty working tree is not claimed.

The [published artifact receipt](rdna2/windows-release/v0.2.4-published-artifacts.json) records the shipped native identities. The updated release ZIP corrects Msty instructions, browser-extension installation paths and release metadata. All 613 manifest entries were verified. Native binaries, UI payloads and presets remain byte-identical to the original published ZIP.

The release text and original assets were preserved. The corrected asset is `RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4-updated.zip`, with its matching `.sha256` file. The original release tag remains identified separately from the recovered source and the dirty embedded build identifier. The historical approximately 90% storage waiver remains separate from a strict technical pass.
