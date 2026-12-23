# Msty and shared router qualification

The qualified adapter is Msty Studio 3.0.1. A read-only setup preflight accepts
both its original and patched seams and refuses the incompatible legacy factory
adapter before app patches. The shared router and ordinary launcher use the
same package mutex, so they cannot independently start two model services.

The separate shared router uses the package's native bin and a generated per-model INI. It leaves the normal single-model launcher unchanged. The operator configures Msty's local llama.cpp provider with the URL printed by Start-RDNA2-Router.cmd. No runtime binaries are copied into Msty. Setup validates the release native identity, retains the existing locator as a recovery copy, and writes a UTF-8 schema-2 locator pointing to the persistent policy and archive. The shared router owns its environment and model settings.

## Results

- A read-only copy of the installed Msty 3.0.1 ASAR passed guard, chat identity, and auto-load preparation in installation order. The final patch verified 12,886 unrelated entries. JavaScript syntax and idempotence checks passed.
- The patched main-process handler was exercised over loopback HTTP against a mock managed router. Concurrent requests produced one load, repeat selection produced no extra load, unknown IDs were rejected, and hosted endpoints were untouched.
- All 36 release presets were rendered using isolated synthetic GGUF headers. Every preset field and resolved dependency path was checked. Removing a model excluded it with a diagnostic. Reasoning template extraction was stubbed for this test.
- The actual v0.2.4 release binary started with the production router arguments and generated INI. Its status endpoint reported model-selection support and its model catalog returned 36 unloaded entries with SSSD and Q8 settings. No model load was requested. Synthetic GGUF headers cause expected metadata-read errors in the native log.
- No installed app, model weights, cache, or archive was modified. Real model inference and real Msty GUI operation were not tested.

## Reproduction

Run scripts/msty/test-setup-chain.cjs with a read-only ASAR path and a new D: fixture directory. Run scripts/msty/test-router-fixture.cjs with the same ASAR and a separate new D: fixture directory. Run scripts/msty/test-router-catalog.ps1 with a new D: fixture directory, followed by scripts/msty/test-router-native.ps1 with the release server executable and that fixture directory. The native test stops only the process it starts.

The disposable fixtures were moved to D:\RDNA2-Delete-Pending after testing. The source and this report remain in place.
