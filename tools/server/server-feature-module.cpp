#include "server-feature-module.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstddef>

namespace server_feature_module {

namespace {

constexpr size_t name_cap = 128;
constexpr size_t version_cap = 64;
constexpr size_t capability_cap = 128;
constexpr uint32_t capability_count_cap = 64;

// SEH helpers have POD locals only: a function containing __try may not need
// C++ object unwinding. Untrusted pointers are dereferenced exactly here.

int guarded_char(const char * pointer) {
    __try {
        return static_cast<unsigned char>(*pointer);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return -1;
    }
}

const char * guarded_pointer(const char * const * base, uint32_t index) {
    __try {
        return base[index];
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

bool guarded_descriptor(rdna2_feature_descriptor_fn fn, rdna2_feature_descriptor_v1 & out) {
    __try {
        const rdna2_feature_descriptor_v1 * value = fn();
        if (value == nullptr) return false;
        out = *value;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

// Reads one NUL-terminated string with a hard cap. A null pointer is an empty
// optional string; a missing terminator or unreadable byte is a failure.
bool bounded_string(const char * pointer, size_t cap, std::string & out) {
    out.clear();
    if (pointer == nullptr) return true;
    for (size_t i = 0; i < cap; ++i) {
        const int value = guarded_char(pointer + i);
        if (value < 0) return false;
        if (value == 0) return true;
        out.push_back(static_cast<char>(value));
    }
    return false;
}

} // namespace

const char * status_name(status value) {
    switch (value) {
        case status::ok: return "ok";
        case status::missing_symbol: return "missing_symbol";
        case status::unsupported_abi: return "unsupported_abi";
        case status::malformed: return "malformed";
    }
    return "unknown";
}

status read_descriptor(void * module_handle, descriptor & out, std::string & error) {
    out = {};
    error.clear();
    if (module_handle == nullptr) {
        error = "no module handle";
        return status::malformed;
    }
    HMODULE module = static_cast<HMODULE>(module_handle);
    auto symbol = reinterpret_cast<rdna2_feature_descriptor_fn>(
            GetProcAddress(module, "rdna2_feature_descriptor"));
    if (symbol == nullptr) {
        error = "module exports no rdna2_feature_descriptor";
        return status::missing_symbol;
    }
    // A forwarded descriptor would let the pinned image hand validation to
    // another loaded image. Require the address to belong to this module.
    HMODULE owner = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(symbol), &owner) || owner != module) {
        error = "rdna2_feature_descriptor is forwarded or outside the loaded image";
        return status::malformed;
    }
    rdna2_feature_descriptor_v1 raw{};
    if (!guarded_descriptor(symbol, raw)) {
        error = "feature descriptor is null or unreadable";
        return status::malformed;
    }
    if (raw.abi_version != rdna2_feature_abi_v1) {
        error = "unsupported feature-module ABI version " + std::to_string(raw.abi_version);
        return status::unsupported_abi;
    }
    if (raw.struct_size < sizeof(rdna2_feature_descriptor_v1)) {
        error = "feature descriptor struct_size " + std::to_string(raw.struct_size) +
                " is smaller than ABI v1";
        return status::malformed;
    }
    if (!bounded_string(raw.name, name_cap, out.name) || out.name.empty()) {
        error = "feature descriptor name is missing, empty or unbounded";
        out = {};
        return status::malformed;
    }
    if (!bounded_string(raw.version, version_cap, out.version)) {
        error = "feature descriptor version is unbounded";
        out = {};
        return status::malformed;
    }
    if (raw.capability_count > capability_count_cap) {
        error = "feature descriptor declares too many capabilities";
        out = {};
        return status::malformed;
    }
    if (raw.capability_count > 0 && raw.capabilities == nullptr) {
        error = "feature descriptor capability array is null";
        out = {};
        return status::malformed;
    }
    for (uint32_t i = 0; i < raw.capability_count; ++i) {
        const char * entry = guarded_pointer(raw.capabilities, i);
        std::string text;
        if (entry == nullptr || !bounded_string(entry, capability_cap, text) || text.empty()) {
            error = "feature descriptor capability entry is null or unbounded";
            out = {};
            return status::malformed;
        }
        out.capabilities.push_back(std::move(text));
    }
    out.abi_version = raw.abi_version;
    return status::ok;
}

status probe_file(const std::wstring & path, descriptor & out, std::string & error) {
    out = {};
    error.clear();
    // Loading runs the module's DllMain. This entry point is for trusted
    // tooling and tests; the isolated worker already loaded its pinned image.
    HMODULE module = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (module == nullptr) {
        error = "cannot load feature module";
        return status::malformed;
    }
    const status result = read_descriptor(module, out, error);
    // The descriptor may point at module memory; the copied strings are owned.
    FreeLibrary(module);
    return result;
}

} // namespace server_feature_module
