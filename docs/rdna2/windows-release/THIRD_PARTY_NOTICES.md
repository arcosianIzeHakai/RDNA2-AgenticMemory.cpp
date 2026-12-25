# Third-party notices

This archive contains native BeeLlama.cpp/ggml components and a selected Windows
x64 gfx1030 HIP runtime dependency set. Each component retains its own license;
the fork's MIT license does not replace the licenses below. Full notice texts
are supplied in `licenses/` beside this document in both the source repository
and the extracted release package root, so the links below work in either
location. The audio.cpp, eSpeak-ng and heic-to notice copies in this directory
match the published v0.2.6.2 package byte for byte. Their hashes and source
references are recorded in the package's `dependency-license-manifest.json`.
Header-dependency notices are retained conservatively even when a particular
execution path does not use them.

| Component | License | Included notice |
| --- | --- | --- |
| BeeLlama.cpp / ggml / native changes | MIT | [BeeLlama-MIT.txt](licenses/BeeLlama-MIT.txt) |
| rocBLAS | MIT | [rocblas-LICENSE.txt](licenses/rocblas-LICENSE.txt) |
| hipBLAS | MIT | [hipblas-LICENSE.txt](licenses/hipblas-LICENSE.txt) |
| hipBLASLt / TensileLite | MIT | [hipblaslt-LICENSE.txt](licenses/hipblaslt-LICENSE.txt) |
| rocSOLVER | MIT | [rocsolver-LICENSE.txt](licenses/rocsolver-LICENSE.txt) |
| hipBLAS-common | MIT | [hipblas-common-LICENSE.txt](licenses/hipblas-common-LICENSE.txt) |
| half | MIT | [half-LICENSE.txt](licenses/half-LICENSE.txt) |
| Composable Kernel | MIT | [composablekernel-LICENSE.txt](licenses/composablekernel-LICENSE.txt) |
| hipCUB | BSD-3-Clause and included modification notices | [hipcub-LICENSE.txt](licenses/hipcub-LICENSE.txt) |
| rocPRIM | MIT | [rocprim-LICENSE.txt](licenses/rocprim-LICENSE.txt) |
| rocThrust | Apache-2.0 / bundled component notices | [rocthrust-LICENSE.txt](licenses/rocthrust-LICENSE.txt) |
| AMD COMGR / LLVM components | Apache-2.0 WITH LLVM-exception plus included notices | [AMD-COMGR-LICENSE.txt](licenses/AMD-COMGR-LICENSE.txt) |
| LLVM OpenMP runtime | Apache-2.0 WITH LLVM-exception plus included notices | [LLVM-OpenMP-LICENSE.txt](licenses/LLVM-OpenMP-LICENSE.txt) |
| HIP / CLR runtime and HIPRTC | MIT | [HIP-CLR-LICENSE.txt](licenses/HIP-CLR-LICENSE.txt) |
| HIP common interfaces | MIT | [HIP-LICENSE.txt](licenses/HIP-LICENSE.txt) |
| TheRock packaging | MIT | [TheRock-LICENSE.txt](licenses/TheRock-LICENSE.txt) |
| rocm-kpack runtime / architecture packs | MIT | [rocm-kpack-LICENSE.txt](licenses/rocm-kpack-LICENSE.txt) |
| Origami GEMM selection | MIT | [Origami-LICENSE.txt](licenses/Origami-LICENSE.txt) |
| Tensile generated ROCm code objects | MIT | [Tensile-LICENSE.txt](licenses/Tensile-LICENSE.txt) |
| LLVM compiler components | Apache-2.0 WITH LLVM-exception | [LLVM-LICENSE.txt](licenses/LLVM-LICENSE.txt) |
| JSON for Modern C++ | MIT | [nlohmann-json-LICENSE.txt](licenses/nlohmann-json-LICENSE.txt) |
| Zstandard related compiler/runtime notices | BSD-3-Clause | [Zstandard-LICENSE.txt](licenses/Zstandard-LICENSE.txt) |
| Native vendored cpp-httplib/LICENSE | MIT | [vendor-cpp-httplib-LICENSE](licenses/vendor-cpp-httplib-LICENSE) |
| Native vendored hash/rotate-bits/LICENSE.md | MIT | [vendor-hash-rotate-bits-LICENSE.md](licenses/vendor-hash-rotate-bits-LICENSE.md) |
| Native vendored hash/sha256/LICENSE | Public-domain | [vendor-hash-sha256-LICENSE](licenses/vendor-hash-sha256-LICENSE) |
| Native vendored hash/xxhash/LICENSE | BSD-2-Clause | [vendor-hash-xxhash-LICENSE](licenses/vendor-hash-xxhash-LICENSE) |
| Native vendored stb/stb_image.h | MIT OR Public-domain | [stb-image-LICENSE.txt](licenses/stb-image-LICENSE.txt) |
| Native vendored miniaudio/miniaudio.h | MIT-0 OR Unlicense | [miniaudio-LICENSE.txt](licenses/miniaudio-LICENSE.txt) |
| Native vendored sheredom/subprocess.h | Unlicense | [subprocess-LICENSE.txt](licenses/subprocess-LICENSE.txt) |
| audio.cpp (`0xShug0/audio.cpp` @ `e52def58`) | Apache-2.0 | [audio.cpp-Apache-2.0.txt](licenses/audio.cpp-Apache-2.0.txt) |
| eSpeak-ng 1.52.0 (static phonemizer in `audiocpp.dll` + `bin/espeak-ng-data.bin`) | **GPL-3.0-or-later** | [licenses/espeak-ng/COPYING](licenses/espeak-ng/COPYING) (source archive + CMake/patch scripts in `licenses/espeak-ng/`) |
| heic-to 1.5.2 (bundled offline HEIC/HEIF decoder, `webui/vendor/heic-to/heic-to.js`) | LGPL-3.0-or-later | [licenses/heic-to-LGPL-3.0.txt](licenses/heic-to-LGPL-3.0.txt) |

> **GPL-3.0-or-later notice & written source offer (eSpeak-ng 1.52.0 + `audio.cpp`):**
> `audiocpp.dll` statically links eSpeak-ng 1.52.0 (`AUDIOCPP_STATIC_ESPEAK=ON`)
> with Apache-2.0 `0xShug0/audio.cpp` (`e52def5835aea0937598e3648ba625cfde7a6c89`)
> to support Kokoro TTS out of the box without requiring an external `espeak-ng`
> installation. Because the combined `audiocpp.dll` binary includes GPL-3.0-or-later
> code, the combined `audiocpp.dll` work is governed by **GPL-3.0-or-later**.
> `rdna2-audio-worker.exe` (`tools/audio-worker/`) is MIT-licensed and dynamically
> links to the `audiocpp.dll` C ABI. The GPL-3.0-or-later license text (`COPYING`),
> SHA-256-verified upstream `espeak-ng-1.52.0.tar.gz` source archive, and CMake
> build/patch scripts (`espeak_static.cmake`, `espeak_patch.cmake`,
> `espeak_phonemizer.md`) are shipped in `licenses/espeak-ng/`, and the compiled
> phonemizer data package is shipped at `bin/espeak-ng-data.bin`. The complete
> corresponding source bundle for the combined work (including the pinned
> `audio.cpp` source tree, exact `espeak_patch.cmake` diff, `tools/audio-worker/`
> sources, build recipe, and `AUDIO-LICENSES.md`) is published alongside the
> release as `audio-compliance-source-v0.2.6.zip` and offered under GPLv3
> Section 6 for at least three years via repository issues. The
> LGPL-3.0-or-later license text for bundled `heic-to` 1.5.2 is included at
> `licenses/heic-to-LGPL-3.0.txt`.

## Runtime origins

The native runtime is copied from the tested local build. Its artifact hashes,
build identity and source commit are recorded in `build-provenance.json`.
`runtime-dependencies.json` records the dependency origins and hashes.
Packaging does not rebuild these binaries or establish bit-for-bit build
reproducibility. No Msty application executable, ASAR, derived application
JavaScript, private configuration or user data is included.

The AMD components match the recorded TheRock distribution: umbrella package
10.2.0rc2, TheRock commit `9a27442c51d1857d642a0990bdd5de19a55226aa`,
ROCm libraries `8faffed0f978198ccf6fcfbd57e8db6afc83f35f`, ROCm systems
`43fa692e568e65a1fb84f2d1c74415b042839f10`, and LLVM
`bdc35841c97ff51400273b91d7bc05c96e19c2d9`. Its HIP component reports
7.17.26434 / `2a0e6e6771`. These component/umbrella versions are distinct.
The distributed AMD DLL hashes match that source distribution. The gfx1030
BLAS and solver architecture packs come from the same distribution. Kernel
code-object data is covered by the corresponding ROCm component notices.

## External prerequisites, not redistributed here

- AMD's Windows display driver is required and is not bundled.
- Microsoft VC++ v14 **x64** runtime libraries must be installed, at least as
  recent as the MSVC build tools used for these binaries. This archive does not
  copy or redistribute Microsoft/Windows runtime DLLs. Obtain the official
  installer from [Microsoft](https://aka.ms/vc14/vc_redist.x64.exe); consult
  [Microsoft's runtime documentation](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
- Windows system/UCRT components are supplied by Windows.

No GGUF weights, vision projectors, model templates or private model/tool setup
are bundled. Users obtain those files under their respective licenses. The
qualified server has zero embedded Web UI assets; an assembled release may add
separate static frontend assets, whose notices must be retained separately.

AMD documents ROCm's per-component licensing in its
[licensing overview](https://rocmdocs.amd.com/en/latest/about/license.html).
TheRock's [release packaging documentation](https://github.com/ROCm/TheRock/blob/main/RELEASES.md)
describes architecture-separated kernel packs.
