# Third-party notices

This archive contains native BeeLlama.cpp/ggml components and a selected Windows
x64 gfx1030 HIP runtime dependency set. Each component retains its own license;
the fork's MIT license does not replace the licenses below. Full notice texts
are supplied in `licenses/` beside this document in both the source repository
and the extracted release package root, so the `licenses/...` links below work
in either location. The audio.cpp, eSpeak-ng and heic-to copies in this
directory match the published v0.2.6.2 package byte for byte where the package
carries the same file (see the GPL inventory below for the eSpeak-ng source
archive, which ships in the package and the compliance archive but is not
vendored in this git repository). Other components' hashes and source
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
| eSpeak-ng 1.52.0 (static phonemizer in `audiocpp.dll` + `bin/espeak-ng-data.bin`) | **GPL-3.0-or-later** | [licenses/espeak-ng/COPYING](licenses/espeak-ng/COPYING), [espeak_patch.cmake](licenses/espeak-ng/espeak_patch.cmake), [espeak_static.cmake](licenses/espeak-ng/espeak_static.cmake), [espeak_phonemizer.md](licenses/espeak-ng/espeak_phonemizer.md); `espeak-ng-1.52.0.tar.gz` ships in the extracted package's `licenses/espeak-ng/` and in the compliance archive below, not in this git repository |
| heic-to 1.5.2 (bundled offline HEIC/HEIF decoder, `webui/vendor/heic-to/heic-to.js`) | LGPL-3.0-or-later | [licenses/heic-to-LGPL-3.0.txt](licenses/heic-to-LGPL-3.0.txt) |
| Practical-RIFE v4.25 IFNet_HDv3 (`rife_hip` default packed weights) | MIT | [licenses/rife-LICENSE.txt](licenses/rife-LICENSE.txt), [licenses/rife/README.md](licenses/rife/README.md); `licenses/rife/rife-4.25.packed` (22,670,286 B, SHA-256 `7c4a804292e4f9f0b62d518d993abde642ec3b9c7b8b5d8f614476c720f91809`, ships in the extracted package) |
| AMD FidelityFX Optical Flow subset (`fsr3_of` native HIP port) | MIT | [licenses/fidelityfx/LICENSE.fidelityfx-mit.txt](licenses/fidelityfx/LICENSE.fidelityfx-mit.txt), [licenses/fidelityfx/README.md](licenses/fidelityfx/README.md) |

## GPL-3.0-or-later notice and written source offer (eSpeak-ng 1.52.0 + `audio.cpp`)

`audiocpp.dll` statically links eSpeak-ng 1.52.0 (`AUDIOCPP_STATIC_ESPEAK=ON`)
with Apache-2.0 `0xShug0/audio.cpp` (`e52def5835aea0937598e3648ba625cfde7a6c89`)
to support Kokoro TTS out of the box without requiring an external `espeak-ng`
installation. Because the combined `audiocpp.dll` binary includes
GPL-3.0-or-later code, the combined `audiocpp.dll` work is governed by
**GPL-3.0-or-later** (Apache-2.0 is GPLv3-compatible). `rdna2-audio-worker.exe`
is MIT-licensed and dynamically links to the `audiocpp.dll` C ABI; it is not
statically linked with eSpeak-ng. The LGPL-3.0-or-later license text for
bundled `heic-to` 1.5.2 is included at `licenses/heic-to-LGPL-3.0.txt`, and
`bin/espeak-ng-data.bin` is the compiled phonemizer data package built by the
recipe below. In the pinned `audio.cpp` checkout used for the shipped binary,
the only fork modification relative to commit `e52def58` is
`cmake/espeak_patch.cmake` (Windows Clang compatibility for the static
eSpeak-ng build); no other `audio.cpp` source file was modified.

### Written offer for corresponding source

Pursuant to GPLv3 Section 6, we offer the complete corresponding source for
the combined `audiocpp.dll` + `rdna2-audio-worker.exe` distribution, for at
least three years from distribution of the v0.2.6 binaries (published
2026-12-25), as follows:

- Archive: `audio-compliance-source-v0.2.6.zip` (132,921,706 bytes, SHA-256
  `6ae55eb700118fdc95a61622ba12cad625f2402efd3535408e82a0a96b598188`, 16
  entries, no model weights), published as a release asset at
  <https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/tag/v0.2.6-RDNA2-Runtime>
  (direct download:
  <https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/releases/download/v0.2.6-RDNA2-Runtime/audio-compliance-source-v0.2.6.zip>).
  The asset's published digest and size were re-verified against the local
  archive on 2026-12-26.
- On request: open an issue at
  <https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/issues>
  referencing `audiocpp.dll` / `audio-compliance-source-v0.2.6.zip`.
- In the extracted package, `licenses/espeak-ng/` accompanies the binary with
  the GPL text and eSpeak-ng source archive listed below.

The archive corresponds to `bin/audiocpp.dll` SHA-256
`19aaffa8b5ae73bf697d9db60fbfaf03613eefed9c7ec6dca2d748d9cd68deaa`, the same
binary shipped in the v0.2.6, v0.2.6.1 and v0.2.6.2 packages
(`packaging/windows/version.json` identity `v0.2.6.2`).

### Corresponding-source inventory

| Artifact | In this git repository | In extracted package | In compliance archive | SHA-256 / pin |
| --- | --- | --- | --- | --- |
| `audio.cpp` full source (`audio-cpp/audio-cpp-e52def58.tar.gz`, 119,445,494 B) | No — pinned upstream checkout, not vendored | No | Yes | `d53ce875c03141728093bf4c4c7817e965d77f3dc21a344367c6801521983c17`; commit `e52def5835aea0937598e3648ba625cfde7a6c89`, <https://github.com/0xShug0/audio.cpp> |
| `cmake/espeak_patch.cmake` (fork modification) | Yes — [licenses/espeak-ng/espeak_patch.cmake](licenses/espeak-ng/espeak_patch.cmake) (verbatim copy of the pinned checkout's file) | Yes, `licenses/espeak-ng/` | Yes (`audio-cpp/modified-cmake/`, `espeak-ng/`) | `7a233c4362946b465fc2f4e94107f20ed8840acb50937bc68c564579a3c9a7c3` (2,964 B) |
| `cmake/espeak_static.cmake` (static-link build script) | Yes — [licenses/espeak-ng/espeak_static.cmake](licenses/espeak-ng/espeak_static.cmake) | Yes, `licenses/espeak-ng/` | Yes | `32da128c4878d9250a3d2ff4060f47a2d6c20c4d159f73c4bb1c7cbbabc145f2` (5,882 B) |
| `docs/espeak_phonemizer.md` | Yes — [licenses/espeak-ng/espeak_phonemizer.md](licenses/espeak-ng/espeak_phonemizer.md) | Yes, `licenses/espeak-ng/` | Yes | `96f7dd2b6203b230e2013ec20b963166d9edef405c60074fee639f79c5e33af8` (10,393 B) |
| `espeak_patch.diff` (fork diff vs `e52def58`) | No | No | Yes (`audio-cpp/espeak_patch.diff`, 2,359 B) | `0a121b66705ebe734427e0dd3f4ce074df073684bac154fcabf86b6311b85b60` |
| eSpeak-ng 1.52.0 source (`espeak-ng-1.52.0.tar.gz`, 17,739,803 B) | No — not vendored in git | Yes, `licenses/espeak-ng/` | Yes (`espeak-ng/`) | `bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23`; also fetched by `espeak_static.cmake` from the `1.52.0` tag with this `URL_HASH` |
| eSpeak-ng `COPYING` (GPL-3.0-or-later text) | Yes — [licenses/espeak-ng/COPYING](licenses/espeak-ng/COPYING) | Yes, `licenses/espeak-ng/` | Yes | `8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903` (35,147 B) |
| `tools/audio-worker/worker.cpp` + `CMakeLists.txt` (MIT) | Yes — `tools/audio-worker/` in this repository ([worker.cpp](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/blob/506954095775042f2de9c6f6b08409d3e4283818/tools/audio-worker/worker.cpp), [CMakeLists.txt](https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp/blob/506954095775042f2de9c6f6b08409d3e4283818/tools/audio-worker/CMakeLists.txt)) | No (binary only) | Yes (`tools/audio-worker/`) | worker.cpp `3d9c0a03a50b34e642f8a73738f54167fda8ae37d3fe4450290283b7e8fe085c` (32,603 B); CMakeLists.txt `1f866260c46544b2e4d5342b4731e21bdb5705f12f5e143634a1ffb5e4ea7600` (1,325 B) |
| Build recipe (`build-audio-worker-hip.cmd`) | Recipe recorded below; verbatim `.cmd` is not in this git repository | No | Yes (`build-recipe/build-audio-worker-hip.cmd`, 3,030 B) | `10ab5c7c6d74934203a16c3db4a4338405c9a319b9ce168050fede1eb76ee576` |
| `SOURCE-MANIFEST.json` (per-file hashes for the archive) | No | No | Yes | inside the archive |
| `audio.cpp` LICENSE (Apache-2.0) | Yes — [licenses/audio.cpp-Apache-2.0.txt](licenses/audio.cpp-Apache-2.0.txt) | Yes, `licenses/` | Yes (`audio-cpp/LICENSE`) | in-archive copy `3cc2aeaa1aba58eb57d8d539e79a9527dd128f7664ffa1a680be4d63e6813791` |

### Build recipe (commands recorded)

Derived verbatim from `build-recipe/build-audio-worker-hip.cmd` in the
compliance archive, with the original absolute `D:\Codex\...` paths replaced
by variables. Prerequisites: Visual Studio 2022 Build Tools (`vcvars64.bat`),
CMake, Ninja, TheRock ROCm 10.2.0 SDK at `%SDK%` (`ROCM_PATH`/`HIP_PATH` set
to it, `%SDK%\bin` and `%SDK%\lib\llvm\bin` on `PATH`), a pinned `audio.cpp`
checkout at `%AUDIOSRC%` (commit `e52def58...` plus the modified
`cmake/espeak_patch.cmake` above; `espeak_static.cmake` fetches the
`espeak-ng-1.52.0.tar.gz` pinned by hash above and runs
`espeak_patch.cmake` on it), this repository at `%REPO%`, and a
`stable-diffusion.cpp` checkout at `%SDSRC%` solely for its vendored
`thirdparty/json.hpp`. `TEMP`/`TMP` must point at a writable scratch
directory.

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "ROCM_PATH=%SDK%" & set "HIP_PATH=%SDK%"
set "PATH=%SDK%\bin;%SDK%\lib\llvm\bin;%PATH%"

rem [1/3] audio.cpp with static eSpeak-ng -> audiocpp.dll + espeak-ng-data.bin
cmake -S "%AUDIOSRC%" -B "%BUILD%\audio-hip" ^
  -DGGML_HIP_HIPBLASLT=OFF -DAUDIOCPP_BUILD_C_API=ON ^
  -DAUDIOCPP_BUILD_C_API_STATIC=OFF -DAUDIOCPP_STATIC_ESPEAK=ON
cmake --build "%BUILD%\audio-hip" --target audiocpp --parallel 6

rem [2/3] rdna2-audio-worker.exe against the audiocpp import library
cmake -S "%REPO%\tools\audio-worker" -B "%BUILD%\audio-worker-hip" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DAUDIOCPP_SOURCE_DIR="%AUDIOSRC%" ^
  -DAUDIOCPP_LIB="%BUILD%\audio-hip\bin\audiocpp.lib" ^
  -DJSON_INCLUDE_DIR="%SDSRC%\thirdparty" ^
  -DHIP_DIR="%SDK%\lib\cmake\hip"
cmake --build "%BUILD%\audio-worker-hip" --target rdna2-audio-worker --parallel 6

rem [3/3] stage DLL, data package and licenses/espeak-ng/ beside the worker
copy /Y "%BUILD%\audio-hip\bin\audiocpp.dll" "%BUILD%\audio-worker-hip\audiocpp.dll"
copy /Y "%BUILD%\audio-hip\bin\espeak-ng-data.bin" "%BUILD%\audio-worker-hip\espeak-ng-data.bin"
```

`tools/audio-worker/CMakeLists.txt` additionally requires `hip` CMake package
config and fails configure unless `AUDIOCPP_SOURCE_DIR` (containing
`include/audiocpp.h`), `AUDIOCPP_LIB`, and `JSON_INCLUDE_DIR` (containing
`json.hpp`) are set as above. Packaging does not establish bit-for-bit
reproducibility (see "Runtime origins" below); the recipe records the exact
flags and inputs used for the shipped binary.

### Outstanding items (owner action, concrete)

1. **Not vendored in this git repository:** `audio-cpp-e52def58.tar.gz`
   (119 MB) and `espeak-ng-1.52.0.tar.gz` (17.7 MB), the `espeak_patch.diff`,
   `SOURCE-MANIFEST.json` and the verbatim `.cmd` recipe. They are carried by
   the compliance archive (and, for the eSpeak-ng tarball, by the extracted
   package). To vendor them in git instead the owner must add them under
   `docs/rdna2/windows-release/licenses/espeak-ng/` (tarball) and record the
   `audio.cpp` pin in this file; until then the release asset above is the
   corresponding-source location and must be kept available for at least
   three years from 2026-12-25.
2. **Reissue on binary change:** if `audiocpp.dll` is rebuilt for a later
   release, the compliance archive must be rebuilt (same inputs, new
   `SOURCE-MANIFEST.json`) and republished before that binary is distributed;
   the current archive covers only SHA-256 `19aaffa8...` above.
3. The verbatim `.cmd` uses the build host's absolute paths and default
   CMake generator for step [1/3]; a clean-room rebuild must map the
   variables above and supply the pinned `audio.cpp` checkout and TheRock
   10.2.0 SDK itself — neither is redistributed by this repository.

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

The vendored FidelityFX Optical Flow subset (FSR3 `fsr3_of` native HIP port)
is MIT-licensed AMD material from the FidelityFX SDK (FSR SDK 2.4.0, commit
`7539ae8`); its license text and provenance README are packaged under
`licenses/fidelityfx/` (`LICENSE.fidelityfx-mit.txt`, `README.md`) with a
`dependency-license-manifest.json` entry.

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
