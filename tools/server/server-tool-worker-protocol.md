# Native tool worker protocol (version 1)

The trusted server never loads a generated native image. It stages and pins the
worker and DLL privately, then starts this one-shot process suspended with the
isolation launcher, verifies its actual capability-free LPAC token, attaches a
resource-limited, kill-on-close job, and resumes it. Parent receipts come from
the launcher's Windows API observations, never the extension's output.

```
llama-tool-worker.exe --dll <absolute-local-private.dll> --sha256 <64-lowercase-hex> --input-bytes <decimal>
```

Flags and order are exact; no other arguments are accepted. Paths use a local
drive-qualified absolute path (no UNC, devices or alternate data streams).
Input length is 1 through 1,048,576 bytes. The inherited stdin pipe contains
exactly that many bytes of UTF-8 JSON, without embedded NUL, followed by EOF.
The parent closes its writer after sending the bounded input; the worker checks
EOF before loading the DLL. Parent pipe I/O must remain bounded and concurrent
with draining output, under the same process deadline.

The image is limited to 64 MiB. The worker opens it with read-only sharing,
holds that handle until exit, hashes its actual bytes using SHA-256, resolves
its final path and uses `LoadLibraryExW` with `LOAD_LIBRARY_SEARCH_SYSTEM32`.
It checks the loaded image's file identity and rejects forwarded entrypoints.
The parent's private-directory ACL and existing-file pin protect staging;
the worker hash is an additional identity check, not a substitute for them.

ABI is unchanged:

```cpp
extern "C" __declspec(dllexport)
int __cdecl rdna2_ext_entry(const char * input_json, char * output_json, size_t capacity);
```

Capacity is 65,536 bytes including a required NUL. Return zero means success.
The worker requires nonempty, terminated, valid UTF-8 JSON output, with at most
65,535 bytes before the first NUL. Exit zero writes those exact bytes to stdout,
without a wrapper or newline. Error exits are nonzero with a diagnostic on
stderr. Exceptions, crashes and timeout are process failures. The parent checks
the exit status, bounds and parses stdout independently: native code can write
or close any of its inherited handles and can forge any output JSON field.

The worker checks LPAC, no capabilities and job membership before reading or
loading. The launcher must verify the actual token and job resource limits
independently. Each invocation is a fresh process; replay also invokes this
same isolated path. No unsandboxed fallback is allowed.

For `read_only`, the validated output JSON is the computed result. A mediated
capability (`memory_write`, `workspace_write`, `process_exec`, or
`network_local`) must instead return exactly a `tool` string and an
`arguments` object. The parent validates the strict shape, rejects duplicate
keys and binds the plan to its actual worker receipt. A replay must reproduce
the exact archived operation before returning the verified historical result.
The parent checks the reviewed target and current capability, reserves the
invocation durably, and uses the normal runtime tool dispatcher. The native
worker has no means of granting its own execution authorization.

The executable links the static C/C++ runtime and only Windows kernel,
security-token and hashing imports. It has no model or GPU dependencies.
Portable packaging requires `bin/llama-tool-worker.exe` in the native build
receipt with its hash and size, and checks its PE imports without running it.
This dependency claim does not imply that arbitrary native instructions are
safe: their authority is restricted by LPAC and the job, not by the JSON ABI.
