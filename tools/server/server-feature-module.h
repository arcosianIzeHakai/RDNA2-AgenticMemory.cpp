#pragma once
// 1224 - feature modules over the stable C ABI.
//
// A native feature module is a DLL that exports the tool entry point
//   int __cdecl rdna2_ext_entry(const char * in, char * out, size_t cap);
// and, optionally, a versioned descriptor:
//   const rdna2_feature_descriptor_v1 * __cdecl rdna2_feature_descriptor();
//
// The worker resolves the descriptor from the loaded image (never a forwarded
// symbol) and refuses a module whose ABI version it does not implement. A
// module without the symbol remains a v0 legacy module: the entry ABI is
// unchanged, the descriptor only adds identity and capability metadata.
//
// Descriptor strings are untrusted too. They are read one bounded character at
// a time under SEH guards, so a bad pointer is a load failure, not a crash.

#include <cstdint>
#include <string>
#include <vector>

extern "C" {
struct rdna2_feature_descriptor_v1 {
    uint32_t struct_size;      // bytes the module's struct covers
    uint32_t abi_version;      // rdna2_feature_abi_v1
    const char * name;         // module name, nonempty
    const char * version;      // optional module version
    const char * const * capabilities; // null-terminated when count is 0
    uint32_t capability_count;
};
using rdna2_feature_descriptor_fn = const rdna2_feature_descriptor_v1 * (__cdecl *)(void);
constexpr uint32_t rdna2_feature_abi_v1 = 1;
}

namespace server_feature_module {

struct descriptor {
    uint32_t abi_version = 0;
    std::string name;
    std::string version;
    std::vector<std::string> capabilities;
};

enum class status {
    ok,
    missing_symbol,  // legacy module: no descriptor exported
    unsupported_abi, // descriptor present but abi_version is not implemented
    malformed,       // null/oversized/unreadable descriptor
};

const char * status_name(status value);

// Resolves the descriptor from an already loaded module handle. Forwarded
// symbols (a descriptor that lives in another image) are rejected.
status read_descriptor(void * module_handle, descriptor & out, std::string & error);

// Loads `path`, reads the descriptor and unloads. Intended for trusted tooling
// and tests; the worker passes its own pinned module handle to read_descriptor.
status probe_file(const std::wstring & path, descriptor & out, std::string & error);

} // namespace server_feature_module
