// Native extension ABI host. This executable must never link model or GPU code.
// Its caller creates and attests the AppContainer and resource-limited job before
// resuming it. The worker's checks are defense in depth, not an isolation receipt.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#include "server-tool-isolation-proof.h"
#include "server-feature-module.h"
#include <nlohmann/json.hpp>
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr size_t input_limit = 1024 * 1024;
constexpr size_t output_capacity = 65536;
constexpr LONGLONG image_limit = 64 * 1024 * 1024;
struct handle {
    HANDLE value = INVALID_HANDLE_VALUE;
    ~handle() { if (value != INVALID_HANDLE_VALUE && value != nullptr) CloseHandle(value); }
};
int fail(const char * message) {
    std::fprintf(stderr, "tool-worker: %s\n", message);
    return 1;
}
bool isolated() {
    handle token;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &token.value)) return false;
    DWORD actual = 0, bytes = 0;
    if (!GetTokenInformation(token.value, TokenIsAppContainer, &actual, sizeof(actual), &bytes) || !actual) return false;
    // LPAC is required as well as no declared capabilities. AppContainer alone
    // would still admit resources granted to ALL APPLICATION PACKAGES.
    if (!server_tool_isolation::verify_lpac(token.value).verified) return false;
    GetTokenInformation(token.value, TokenCapabilities, nullptr, 0, &bytes);
    if (!bytes || bytes > 65536) return false;
    std::vector<unsigned char> info(bytes);
    if (!GetTokenInformation(token.value, TokenCapabilities, info.data(), bytes, &bytes) ||
        reinterpret_cast<const TOKEN_GROUPS *>(info.data())->GroupCount != 0) return false;
    BOOL in_job = FALSE;
    return IsProcessInJob(GetCurrentProcess(), nullptr, &in_job) && in_job;
}
bool digest(HANDLE file, std::wstring & hex) {
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) return false;
    bool ok = BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0) >= 0;
    std::array<unsigned char, 65536> buffer{};
    DWORD count = 0;
    while (ok) {
        if (!ReadFile(file, buffer.data(), static_cast<DWORD>(buffer.size()), &count, nullptr)) { ok = false; break; }
        if (!count) break;
        ok = BCryptHashData(hash, buffer.data(), count, 0) >= 0;
    }
    std::array<unsigned char, 32> result{};
    if (ok) ok = BCryptFinishHash(hash, result.data(), static_cast<ULONG>(result.size()), 0) >= 0;
    if (hash) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    if (ok) {
        for (unsigned char c : result) { hex += L"0123456789abcdef"[c >> 4]; hex += L"0123456789abcdef"[c & 15]; }
    }
    return ok;
}
bool same_file(HANDLE a, HANDLE b) {
    BY_HANDLE_FILE_INFORMATION x{}, y{};
    return GetFileInformationByHandle(a, &x) && GetFileInformationByHandle(b, &y) &&
        x.dwVolumeSerialNumber == y.dwVolumeSerialNumber && x.nFileIndexHigh == y.nFileIndexHigh && x.nFileIndexLow == y.nFileIndexLow;
}
bool read_input(size_t bytes, std::string & input) {
    HANDLE pipe = GetStdHandle(STD_INPUT_HANDLE);
    if (GetFileType(pipe) != FILE_TYPE_PIPE) return false;
    input.resize(bytes);
    size_t offset = 0;
    while (offset < bytes) {
        DWORD count = 0;
        if (!ReadFile(pipe, &input[offset], static_cast<DWORD>(bytes - offset), &count, nullptr) || count == 0) return false;
        offset += count;
    }
    char extra;
    DWORD count = 0;
    BOOL ok = ReadFile(pipe, &extra, 1, &count, nullptr);
    return count == 0 && (ok || GetLastError() == ERROR_BROKEN_PIPE);
}
bool write_output(const char * output, size_t bytes) {
    HANDLE pipe = GetStdHandle(STD_OUTPUT_HANDLE);
    if (GetFileType(pipe) != FILE_TYPE_PIPE) return false;
    while (bytes) {
        DWORD count = 0;
        if (!WriteFile(pipe, output, static_cast<DWORD>(bytes), &count, nullptr) || !count) return false;
        output += count;
        bytes -= count;
    }
    return true;
}
}

int wmain(int argc, wchar_t ** argv) {
    // Exact positional flags keep the host protocol small and unambiguous.
    if (argc != 7 || std::wcscmp(argv[1], L"--dll") || std::wcscmp(argv[3], L"--sha256") ||
        std::wcscmp(argv[5], L"--input-bytes")) return fail("invalid invocation");
    const std::wstring path = argv[2], expected = argv[4], length = argv[6];
    // Permit only drive-qualified local paths, excluding UNC/device paths and ADS.
    if (path.size() < 8 || !((path[0] >= L'A' && path[0] <= L'Z') || (path[0] >= L'a' && path[0] <= L'z')) ||
        path[1] != L':' || (path[2] != L'\\' && path[2] != L'/') || path.find(L':', 2) != std::wstring::npos ||
        path.substr(path.size() - 4) != L".dll") return fail("invalid DLL path");
    if (expected.size() != 64 || expected.find_first_not_of(L"0123456789abcdef") != std::wstring::npos) return fail("invalid SHA-256");
    if (length.empty() || length.size() > 7 || length.find_first_not_of(L"0123456789") != std::wstring::npos) return fail("invalid input length");
    size_t bytes = 0;
    for (wchar_t c : length) bytes = bytes * 10 + static_cast<size_t>(c - L'0');
    if (!bytes || bytes > input_limit) return fail("input length outside limits");
    if (!isolated()) return fail("requires capability-free LPAC and job membership");
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)) return fail("cannot restrict DLL search");
    std::string input;
    if (!read_input(bytes, input)) return fail("input framing mismatch");
    if (input.find('\0') != std::string::npos || !nlohmann::json::accept(input)) return fail("input is not JSON");

    // Deny write/delete sharing throughout loading and execution. Load by the
    // handle's resolved path, so directory junction changes cannot redirect it.
    handle pinned;
    pinned.value = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (pinned.value == INVALID_HANDLE_VALUE) return fail("cannot pin DLL");
    BY_HANDLE_FILE_INFORMATION info{};
    LARGE_INTEGER size{};
    if (!GetFileInformationByHandle(pinned.value, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
        !GetFileSizeEx(pinned.value, &size) || size.QuadPart <= 0 || size.QuadPart > image_limit) return fail("invalid DLL image");
    std::wstring actual;
    if (!digest(pinned.value, actual) || actual != expected) return fail("DLL SHA-256 mismatch");
    std::vector<wchar_t> resolved(32768);
    DWORD n = GetFinalPathNameByHandleW(pinned.value, resolved.data(), static_cast<DWORD>(resolved.size()), FILE_NAME_NORMALIZED);
    if (!n || n >= resolved.size()) return fail("cannot resolve DLL identity");
    HMODULE module = LoadLibraryExW(resolved.data(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!module) return fail("cannot load pinned DLL");
    // Deliberately do not unload: DllMain detach is also untrusted code. Process
    // teardown occurs inside the same container and job after stdout is drained.
    std::vector<wchar_t> loaded(32768);
    n = GetModuleFileNameW(module, loaded.data(), static_cast<DWORD>(loaded.size()));
    handle mapped;
    if (n && n < loaded.size()) mapped.value = CreateFileW(loaded.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (mapped.value == INVALID_HANDLE_VALUE || !same_file(pinned.value, mapped.value)) return fail("loaded image identity mismatch");
    using entry_fn = int (__cdecl *)(const char *, char *, size_t);
    auto entry = reinterpret_cast<entry_fn>(GetProcAddress(module, "rdna2_ext_entry"));
    HMODULE owner = nullptr;
    if (!entry || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(entry), &owner) || owner != module) return fail("missing or forwarded rdna2_ext_entry ABI");
    // 1224 - a module that declares a descriptor is pinned to an ABI this
    // worker implements. Legacy modules without the symbol keep the entry ABI.
    {
        server_feature_module::descriptor feature;
        std::string feature_error;
        const auto feature_status = server_feature_module::read_descriptor(module, feature, feature_error);
        if (feature_status == server_feature_module::status::unsupported_abi ||
                feature_status == server_feature_module::status::malformed) {
            const std::string message = "feature module descriptor rejected: " + feature_error;
            return fail(message.c_str());
        }
    }
    std::vector<char> output(output_capacity, '\xff');
    int result = entry(input.c_str(), output.data(), output.size());
    if (result != 0) return fail("rdna2_ext_entry returned failure");
    auto end = std::find(output.begin(), output.end(), '\0');
    if (end == output.end() || end == output.begin() || !nlohmann::json::accept(output.begin(), end)) return fail("output is not bounded JSON");
    if (!write_output(output.data(), static_cast<size_t>(end - output.begin()))) return fail("output pipe failed");
    return 0;
}
