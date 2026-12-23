#pragma once
#include "server-workspace-index.h"
#include "server-tool-isolation.h"
#include "server-skill-python-runtime.h"
#include <filesystem>
#include <fstream>
#include <atomic>
#include <algorithm>
#include <cctype>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#ifdef _MSC_VER
#pragma comment(lib, "bcrypt.lib")
#endif
#endif

// Trusted host adapter for manifest-denied network access. Only private copies
// receive package ACLs; installations and skill sources are never ACL-modified.
namespace server_skill_script_isolation {
namespace detail {
namespace fs = std::filesystem;
inline void inspect(const fs::path & p) {
#ifdef _WIN32
    for (auto q = p; !q.empty(); q = q.parent_path()) {
        auto a = GetFileAttributesW(q.c_str());
        if (a == INVALID_FILE_ATTRIBUTES || (a & FILE_ATTRIBUTE_REPARSE_POINT))
            throw std::runtime_error("missing or reparse-point staging source");
        if (q == q.root_path()) break;
    }
    if (fs::is_regular_file(p)) {
        HANDLE h = CreateFileW(p.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        BY_HANDLE_FILE_INFORMATION i{};
        bool ok = h != INVALID_HANDLE_VALUE && GetFileInformationByHandle(h, &i);
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        if (!ok) throw std::runtime_error("unavailable staging source");
    }
#else
    (void)p;
    throw std::runtime_error("Windows LPAC skill confinement unavailable");
#endif
}
inline bool inside(const fs::path & p, const fs::path & root) {
    auto rel = p.lexically_relative(root);
    return !rel.empty() && !rel.is_absolute() && *rel.begin() != "..";
}
struct Copier {
    uint64_t bytes = 0;
    size_t files = 0;
    nlohmann::json manifest = nlohmann::json::array();
    static std::string sha256(const fs::path & file) {
#ifdef _WIN32
        BCRYPT_ALG_HANDLE algorithm = nullptr; BCRYPT_HASH_HANDLE hash = nullptr;
        if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0)
            throw std::runtime_error("staging hash provider failed");
        bool ok = BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0) >= 0;
        unsigned char digest[32]; char buffer[65536];
        std::ifstream stream(file, std::ios::binary);
        ok = ok && stream.is_open();
        while (ok && stream) {
            stream.read(buffer, sizeof(buffer));
            if (stream.gcount()) ok = BCryptHashData(hash, reinterpret_cast<PUCHAR>(buffer), (ULONG)stream.gcount(), 0) >= 0;
        }
        ok = ok && stream.eof() && BCryptFinishHash(hash, digest, sizeof(digest), 0) >= 0;
        if (hash) BCryptDestroyHash(hash); BCryptCloseAlgorithmProvider(algorithm, 0);
        if (!ok) throw std::runtime_error("staging byte hash failed");
        static const char hex[] = "0123456789abcdef"; std::string value;
        for (auto b : digest) { value += hex[b >> 4]; value += hex[b & 15]; }
        return value;
#else
        (void)file; throw std::runtime_error("Windows staging hash unavailable");
#endif
    }
    void copy(const fs::path & source, const fs::path & dest, bool runtime = false) {
        inspect(source);
        if (fs::is_directory(source)) {
            fs::create_directories(dest);
            for (const auto & child : fs::directory_iterator(source)) {
                const auto name = child.path().filename().u8string();
                if (runtime && (name == "site-packages" || name == "__pycache__" || name == "test" || name == "tests" || name == "idlelib" || name == "turtledemo")) continue;
                copy(child.path(), dest / child.path().filename(), runtime);
            }
        } else if (fs::is_regular_file(source)) {
            const auto n = fs::file_size(source);
            if (n > 768ULL * 1024 * 1024 || bytes > 768ULL * 1024 * 1024 - n || ++files > 20000)
                throw std::runtime_error("skill private staging limit exceeded");
            bytes += n;
            fs::create_directories(dest.parent_path());
            // Private copy pins the bytes used by the child. Source opens and
            // copying complete before LPAC launch; no installation grants.
            fs::copy_file(source, dest, fs::copy_options::overwrite_existing);
            manifest.push_back({{"source",source.u8string()},{"staged",dest.u8string()},
                {"bytes",n},{"sha256",sha256(dest)}});
        } else throw std::runtime_error("nonregular staging source");
    }
};
}
inline server_workspace_index::SkillScriptResult run(
        const server_workspace_index::SkillScriptRequest & input,
        const std::string & private_base, const std::string & trusted_python = {},
        const std::string & trusted_powershell = {}) {
    using namespace detail;
    server_workspace_index::SkillScriptResult result;
    fs::path owned_root;
    bool entered_launcher = false;
    try {
        if (input.allow_network) throw std::runtime_error("network-enabled scripts require the broker executor");
        const auto source = fs::canonical(fs::u8path(input.working_dir));
        const auto script = fs::canonical(fs::u8path(input.script_path));
        if (!inside(script, source)) throw std::runtime_error("script outside skill root");
        inspect(fs::u8path(input.working_dir)); inspect(fs::u8path(input.script_path));
        auto base = fs::u8path(private_base);
        if (!base.is_absolute() || base == base.root_path()) throw std::runtime_error("dedicated absolute private base required");
#ifdef _WIN32
        if (base.root_name().wstring().size() != 2 || GetDriveTypeW(base.root_path().c_str()) != DRIVE_FIXED)
            throw std::runtime_error("private base must be on a local fixed drive");
#endif
        fs::create_directories(base); inspect(base);
        static std::atomic<uint64_t> sequence{0};
#ifdef _WIN32
        const auto id = std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetTickCount64()) + "-" + std::to_string(++sequence);
#else
        const auto id = std::to_string(++sequence);
#endif
        auto root = base / ("skill-" + id);
        if (!fs::create_directory(root)) throw std::runtime_error("private invocation collision");
        owned_root = root;
        fs::create_directories(root / "skill");
        Copier copy;
        for (const auto & resource : input.resource_paths) {
            auto p = fs::canonical(fs::u8path(resource));
            inspect(fs::u8path(resource));
            if (!inside(p, source)) throw std::runtime_error("resource outside skill root");
            copy.copy(p, root / "skill" / p.lexically_relative(source));
        }
        auto staged_script = root / "skill" / script.lexically_relative(source);
        if (!fs::is_regular_file(staged_script)) throw std::runtime_error("script missing from resource grants");
        server_tool_isolation::Request request;
        request.cwd = (root / "skill").u8string();
        request.private_root = root.u8string();
        request.read_only_paths = {(root / "skill").u8string()};
        request.limits.timeout_ms = input.timeout_ms;
        request.limits.max_memory_bytes = 1024ULL * 1024 * 1024;
        std::string ext = script.extension().u8string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        if (ext == ".py" || ext == ".ps1") {
            auto configured = fs::u8path(ext == ".py" ? trusted_python : trusted_powershell);
            if (configured.empty() || !configured.is_absolute()) throw std::runtime_error("trusted absolute interpreter configuration required");
            inspect(configured);
            auto interpreter = fs::canonical(configured);
            if (inside(interpreter, source) || inside(interpreter, base)) throw std::runtime_error("interpreter must be a trusted installation outside skill and staging roots");
            const auto runtime = root / "runtime";
            fs::create_directory(runtime);
            if (ext == ".py") {
                copy.copy(interpreter, runtime / "python.exe");
                for (const auto & f : fs::directory_iterator(interpreter.parent_path())) {
                    auto name = f.path().filename().u8string();
                    if (f.is_regular_file() && f.path().extension() == ".dll" && (name.rfind("python", 0) == 0 || name.rfind("vcruntime", 0) == 0)) copy.copy(f.path(), runtime / f.path().filename());
                }
#ifdef _WIN32
                wchar_t system[32768];
                if (!GetSystemDirectoryW(system, 32768)) throw std::runtime_error("system dependency location unavailable");
                // VERSION is not a KnownDLL and is not LPAC-readable on all
                // Windows images. Grant its private copy, never the system ACL.
                copy.copy(fs::path(system) / "version.dll", runtime / "version.dll");
#endif
                copy.copy(interpreter.parent_path() / "Lib", runtime / "Lib", true);
                copy.copy(interpreter.parent_path() / "DLLs", runtime / "DLLs", true);
                server_skill_python_runtime::prepare(runtime, copy);
                std::ofstream(runtime / "python._pth", std::ios::binary) << "Lib\nDLLs\n";
                request.exe = (runtime / "python.exe").u8string();
                request.argv = {"-I", "-S", "-B", staged_script.u8string()};
            } else {
                if (interpreter.filename() != L"pwsh.exe") throw std::runtime_error("LPAC PowerShell requires a trusted PowerShell 7 pwsh.exe installation");
                copy.copy(interpreter.parent_path(), runtime, true);
                request.exe = (runtime / "pwsh.exe").u8string();
                request.argv = {"-NoLogo", "-NoProfile", "-NonInteractive", "-File", staged_script.u8string()};
            }
            // The registry prepends interpreter switches; only retain actual
            // script arguments after the validated absolute script path.
            auto it = std::find(input.args.begin(), input.args.end(), input.script_path);
            if (it == input.args.end()) throw std::runtime_error("script argument boundary missing");
            request.argv.insert(request.argv.end(), it + 1, input.args.end());
            request.read_only_paths.push_back(runtime.u8string());
        } else if (ext == ".exe") {
            request.exe = staged_script.u8string(); request.argv = input.args;
        } else throw std::runtime_error("unsupported LPAC interpreter; refusing unconfined execution");
        entered_launcher = true;
        const auto run = server_tool_isolation::run(request);
        result.ok = run.ok; result.exit_code = run.exit_code;
        result.stdout_text = run.stdout_text; result.stderr_text = run.stderr_text;
        result.error = run.error; result.confinement_receipt = run.receipt;
        result.confinement_receipt["staged_files"] = std::move(copy.manifest);
        if (!result.ok && (ext == ".py" || ext == ".ps1"))
            result.error = "LPAC " + ext + " interpreter execution failed; unconfined execution refused: " + run.error;
        if (!result.ok && result.error.empty()) result.error = "LPAC skill interpreter failed (exit " + std::to_string(result.exit_code) + ")";
    } catch (const std::exception & e) { result.error = e.what(); }
    // Never remove a root with uncertain worker termination. Retain the exact
    // path for host recovery if the OS launcher could not attest job drainage.
    if (!owned_root.empty()) {
        const bool drained = result.confinement_receipt.value("job_drained", false) &&
                result.confinement_receipt.value("private_profile_deleted", false);
        result.confinement_receipt["staging_root"] = owned_root.u8string();
        if (!entered_launcher || drained) {
            std::error_code ec;
            fs::remove_all(owned_root, ec);
            result.confinement_receipt["staging_removed"] = !ec;
            if (ec) { result.ok = false; result.error += "; private staging cleanup failed: " + ec.message(); }
        } else result.confinement_receipt["staging_removed"] = false;
    }
    return result;
}
}
