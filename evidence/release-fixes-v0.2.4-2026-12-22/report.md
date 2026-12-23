# v0.2.4 release corrections

The corrected portable directory and ZIP are prepared locally under
`D:\Codex\releases\v0.2.4`. Publication remains pending owner approval.

## Deliverables

- Directory: `D:\Codex\releases\v0.2.4\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4`
- ZIP: `D:\Codex\releases\v0.2.4\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4.zip`
- ZIP SHA-256: `c8a4ccfcf098a77636035289e088fc7f37d5234b238ced2bf88305a237001372`
- Checksum sidecar: the ZIP name followed by `.sha256`.

## Review findings addressed

| Review finding | Correction |
| --- | --- |
| Msty policy and preset disconnect | Separate shared-router launcher, full per-model native INI, persistent policy/archive paths and a schema-2 locator. The router starts the package's identified native runtime with one resident model and automatic loading disabled until selection. |
| Fresh Msty autoload | Copied Msty Studio 3.0.1 ASAR passed guard, identity and selection patches. Actual injected IPC handler sent a single load request for concurrent selections. Read-only setup preflight rejects incompatible adapters before modifying the app. |
| Installed state mixed into distribution | Clean output copies manifest-verified immutable files only. It contains no `user-data/`, model weights, installed cache, conversation archive, launch logs or saved settings. |
| Stale binary identities | All 43 native rows and the package identity table are regenerated from the actual unchanged files. Current provenance and historical measurements are explicitly distinguished. |
| Incorrect trainer description | Draft describes the real CPU runtime-head trainer and its verification gates. Base-model fine-tuning and unproved serving-quality benefits are not claimed. |
| Benchmark scope | Retained measured values with model, configured/populated context, output length, historical binary and workload conditions. Image timings identify the synthetic PNG test. |
| Outdated Settings walkthrough | Describes the current rendered groups, advanced-settings switch, conditional agent tools, separate MCP dialog, Library and CPU cards. |
| Version/default conflicts | README-FIRST and catalog metadata identify v0.2.4. All original per-model request/native settings remain semantically identical. Historical speculation decisions are marked as historical. |
| Missing links and notices | Zero unresolved local Markdown destinations. Existing source-only targets link to a verified path at the pinned commit. Unavailable historical targets remain readable source-tree references. Current user-facing docs are included locally. Notices refer to the actual provenance/dependency files. |
| Integration prerequisites | Documents the shared Msty router flow, qualified 3.0.1 adapter, combined Python prerequisite, printed port and host-example OpenCode configuration. |

## Verification

- Clean directory and ZIP both pass `validate_portable_release.py --allow-pending` without ignoring user data. Each has **1,464 files**, of which 1,463 are manifest rows.
- Publication gate is `pending`. The inherited approximate-90% storage acceptance is retained as a historical receipt and is not relabelled as a new storage pass.
- Native launcher identity passes for **43 binaries**. All 43 regenerated identity report rows match actual hashes. Native runtime bytes were not rebuilt or modified.
- All **36 presets** validate and retain every original model setting. Context remains 29 × 262,144, four × 500,000 and three × 131,072. All retain Q8 K/V, temperature 0.4 and their existing SSSD settings.
- The ordinary launcher regression passes **704 assertions**. All **12 clean-package PowerShell files** parse.
- The router fixture checks every field for all 36 catalog entries, resolves auxiliary paths and excludes missing dependencies with a diagnostic. The actual release executable parses that INI and lists all 36 models unloaded.
- The copied real ASAR patch chain verifies **12,886 unrelated entries**. Actual injected-handler HTTP checks cover duplicate suppression, repeat selection, unknown IDs and unrelated hosted endpoints. Schema-2 hook validation passes **21 checks**.
- The package launchers share the per-package mutex. The router preserves saved limits and model settings, uses the native owned-job guard, and prevents unrelated HF cache models entering its catalog.
- Router cache-policy checks prove fresh creation, three-ID refresh union, existing entry retention and per-model/global limit preservation using raw UTF-8 JSON and atomic replacement.
- Link helper passes **four tests**, including pinned-commit availability and preservation of code examples. The final package scan reports **zero missing local Markdown links**.

Actual model inference and Msty GUI interaction were not repeated in this round.
The Msty qualification covers the real patched application code against a controlled
HTTP endpoint and the real native router's production catalog/parser. Reasoning
template extraction was stubbed in the synthetic router catalog fixture. These
checks are recorded at their actual scope.

## Preservation and cleanup

The existing installation at
`D:\Codex\RDNA2-16GB-Windows-HIP-gfx1030-v0.2.4` remains in place. Its installed
`user-data/` still has **492 files / 4,038,970,056 bytes**, matching the review
inventory. No installed app patch, cache deletion, archive migration, desktop
shortcut change, model load, commit, push, tag or publication was performed.

All source/script fixes and documentation are in the current main source tree.
The README/Reddit draft keeps its pending-review marker, and the main repository
README has not been replaced by that draft.

Superseded review candidates and disposable fixtures are staged under
`D:\RDNA2-Delete-Pending\release-fixes-v0.2.4-20261222`. The separate Msty fixture
holding paths are recorded in [msty/cleanup.json](msty/cleanup.json). Required
receipts remain beside this report.

## Evidence

- [Final packaging and ZIP validation](prepare-package-final.log)
- [Clean directory identity and parser checks](clean-directory-checks.json)
- [Ordinary launcher receipt](launcher-tests.json)
- [Router cache-policy receipt](router-policy-receipt.json)
- [Msty qualification](msty/report.md), [raw results](msty/test-results.json), [version preflight](msty/preflight-result.json), [schema-2 validation](msty/validator-result.json)
- [Link-helper tests](links/unit-tests.log)
- [Cleanup mappings](cleanup.json)
