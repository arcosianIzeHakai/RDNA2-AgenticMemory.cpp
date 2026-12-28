# Audio Runtime Combined-Work Licenses & Corresponding Source Offer

This document covers the audio/speech components shipped in
`RDNA2-16GB-Windows-HIP-gfx1030-v0.2.6` and later releases. The same
`audiocpp.dll` (SHA-256
`19aaffa8b5ae73bf697d9db60fbfaf03613eefed9c7ec6dca2d748d9cd68deaa`) ships in
the v0.2.6, v0.2.6.1 and v0.2.6.2 packages; the per-file inventory, hashes and
build recipe are recorded in
[`docs/rdna2/windows-release/THIRD_PARTY_NOTICES.md`](docs/rdna2/windows-release/THIRD_PARTY_NOTICES.md):

| Component | License | Role |
|---|---|---|
| `tools/audio-worker/worker.cpp`, `tools/audio-worker/CMakeLists.txt` (`rdna2-audio-worker.exe`) | **MIT** | Fork-owned host worker executable communicating with `llama-server` over stdin/stdout JSONL and calling the `audiocpp.dll` C ABI |
| `0xShug0/audio.cpp` (commit `e52def5835aea0937598e3648ba625cfde7a6c89`) | **Apache-2.0** | Upstream audio inference engine compiled into `audiocpp.dll` |
| `cmake/espeak_patch.cmake` in the pinned `audio.cpp` checkout (fork modification; copy at `docs/rdna2/windows-release/licenses/espeak-ng/espeak_patch.cmake`) | **Apache-2.0** (GPL-3.0-or-later compatible combined build input) | Adds Windows Clang `-fPIC`/`-fvisibility=hidden`, `<io.h>`, `-lm`, and `compat/getopt.c` compatibility fixes so eSpeak-ng 1.52.0 builds statically with TheRock ROCm 10.2 Clang. This is the only fork modification to `audio.cpp` at `e52def58` |
| `espeak-ng 1.52.0` + `bin/espeak-ng-data.bin` | **GPL-3.0-or-later** | Statically linked into `audiocpp.dll` (`AUDIOCPP_STATIC_ESPEAK=ON`) for Kokoro TTS phonemization without an external install |

## Combined Work Terms

Because `audiocpp.dll` statically links **eSpeak-ng 1.52.0 (GPL-3.0-or-later)**
with **audio.cpp (Apache-2.0)**, the combined `audiocpp.dll` binary is governed
by the **GNU General Public License version 3 or later (GPL-3.0-or-later)** (the
Apache-2.0 License is compatible with GPLv3+). `rdna2-audio-worker.exe` itself
is MIT-licensed and links dynamically against the `audiocpp.dll` C ABI.

## Written Offer for Corresponding Source

Pursuant to Section 6 of the GNU General Public License version 3, the complete
corresponding source code for the combined `audiocpp.dll` and
`rdna2-audio-worker.exe` distribution — including:

1. the pinned `audio.cpp` source archive at commit
   `e52def5835aea0937598e3648ba625cfde7a6c89`,
2. our exact modified `cmake/espeak_patch.cmake` and `cmake/espeak_static.cmake`
   build/patch scripts from that checkout (also carried in the package at
   `licenses/espeak-ng/`),
3. the complete `tools/audio-worker/` source and CMake build script,
4. the exact build command recipe (`build-audio-worker-hip.cmd`, commands
   reproduced in `THIRD_PARTY_NOTICES.md`) used to compile
   `audiocpp.dll`, `bin/espeak-ng-data.bin`, and `rdna2-audio-worker.exe`,
5. the SHA-256-verified upstream `espeak-ng-1.52.0.tar.gz` source archive and
   full GPL-3.0-or-later license text (`COPYING`),

is provided directly alongside this release in the companion compliance archive
`audio-compliance-source-v0.2.6.zip` on the GitHub release page
(`https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/tag/v0.2.6-RDNA2-Runtime`),
and for at least three years following distribution upon request via an issue at
`https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/issues`.

**No model weights, projectors, or restricted model files are included** in the
runtime package or in the compliance source archive.
