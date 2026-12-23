# Publication review — 2026-12-23

## Source and package scope

The [published source snapshot](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/tree/8fa5369)
does not contain files matching `argus-workflow`, `argus-inference` or
`uncertainty-checkpoint`. It includes related Argus and uncertainty-retrieval
sources under `tools/server` and the Missions drawer source under `ui/apps/chat`.
The snapshot also lacks a v0.2.4 build-provenance file and final native build
receipt.

The final native build was made from a dirty working tree. Consequently the
published source snapshot alone cannot establish the exact inputs to that
build or demonstrate a reproducible rebuild of the shipped binary. The
absence of these files from the snapshot does not establish whether their
changes were incorporated into the package.

## Verification scope

The December 22 full rebuild and sequential C++ suite recorded 416/416 passed.
The December 23 final native relink was a separate step. The successful
packaged checks remain evidence for the package and scenarios they exercised.
They do not substitute for a full-suite run on the final relink or a clean
source-to-binary provenance record. See the [release notes](releases/v0.2.4-windows-hip.md)
for the recorded release scope.

## Follow-up

Publish the missing source inputs and an accurate final build receipt when
available. Record the source revision and working-tree state, dependency
versions, effective build settings and output hashes. Preserve the distinction
between the December 22 suite and the December 23 packaged checks.
