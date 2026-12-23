#pragma once

// Small durable control files only. No model/cache/payload storage.
#include "../../vendor/hash/sha256/sha256.h"
#include <atomic>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#include <linux/fs.h>
#endif
#endif

namespace server_skill_storage {
namespace fs = std::filesystem;
inline void require(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
inline bool is_sha256(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}
inline std::string sha256(const std::string & bytes) {
    unsigned char output[32];
    sha256_hash(output, reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size());
    std::string result; result.reserve(64);
    for (auto byte : output) {
        result.push_back("0123456789abcdef"[byte >> 4]);
        result.push_back("0123456789abcdef"[byte & 15]);
    }
    return result;
}
inline fs::path io_path(const fs::path & path) {
#if defined(_WIN32)
    const auto value = fs::absolute(path).lexically_normal().native();
    if (value.rfind(L"\\\\?\\", 0) == 0) return fs::path(value);
    return fs::path(value.rfind(L"\\\\", 0) == 0 ? L"\\\\?\\UNC\\" + value.substr(2) : L"\\\\?\\" + value);
#else
    return path;
#endif
}
#if defined(_WIN32)
struct handle {
    HANDLE value = INVALID_HANDLE_VALUE;
    ~handle() { if (value != INVALID_HANDLE_VALUE) CloseHandle(value); }
};
#else
struct handle {
    int value = -1;
    ~handle() { if (value >= 0) ::close(value); }
};
#endif
inline void sync_parent(const fs::path & path) {
#if !defined(_WIN32)
    handle directory{::open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY)};
    require(directory.value >= 0 && ::fsync(directory.value) == 0, "cannot flush skill directory metadata");
#else
    (void) path; // Rename uses MOVEFILE_WRITE_THROUGH; data was flushed first.
#endif
}
inline std::string read(const fs::path & path, size_t max_bytes) {
    require(max_bytes <= 4 * 1024 * 1024, "skill control-file read limit exceeded");
#if defined(_WIN32)
    handle file{CreateFileW(io_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr)};
    BY_HANDLE_FILE_INFORMATION info{}; LARGE_INTEGER size{};
    require(file.value != INVALID_HANDLE_VALUE && GetFileInformationByHandle(file.value, &info) &&
            !(info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) &&
            GetFileSizeEx(file.value, &size) && size.QuadPart >= 0 && uint64_t(size.QuadPart) <= max_bytes,
            "skill control file is unreadable, redirected or oversized");
    std::string bytes(size_t(size.QuadPart), '\0'); DWORD got = 0;
    require(bytes.empty() || (ReadFile(file.value, bytes.data(), DWORD(bytes.size()), &got, nullptr) &&
            got == bytes.size()), "cannot read complete skill control file");
#else
    handle file{::open(path.c_str(), O_RDONLY | O_NOFOLLOW)};
    struct stat info{};
    require(file.value >= 0 && ::fstat(file.value, &info) == 0 && S_ISREG(info.st_mode) &&
            info.st_size >= 0 && uint64_t(info.st_size) <= max_bytes,
            "skill control file is unreadable, redirected or oversized");
    std::string bytes(size_t(info.st_size), '\0'); size_t done = 0;
    while (done < bytes.size()) {
        const auto got = ::read(file.value, &bytes[done], bytes.size() - done);
        require(got > 0, "cannot read complete skill control file"); done += size_t(got);
    }
    char extra; require(::read(file.value, &extra, 1) == 0, "skill control file changed size while reading");
#endif
    return bytes;
}
inline void write_new(const fs::path & path, const std::string & bytes) {
    require(bytes.size() <= 4 * 1024 * 1024, "skill control-file write limit exceeded");
    fs::create_directories(path.parent_path());
#if defined(_WIN32)
    handle file{CreateFileW(io_path(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL, nullptr)};
    DWORD wrote = 0;
    require(file.value != INVALID_HANDLE_VALUE, "skill control file already exists or cannot be created");
    require((bytes.empty() || (WriteFile(file.value, bytes.data(), DWORD(bytes.size()), &wrote, nullptr) &&
            wrote == bytes.size())) && FlushFileBuffers(file.value), "cannot durably write skill control file");
#else
    handle file{::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600)};
    require(file.value >= 0, "skill control file already exists or cannot be created");
    size_t done = 0;
    while (done < bytes.size()) {
        const auto wrote = ::write(file.value, bytes.data()+done, bytes.size()-done);
        require(wrote > 0, "cannot write complete skill control file"); done += size_t(wrote);
    }
    require(::fsync(file.value) == 0, "cannot flush skill control file");
#endif
    sync_parent(path);
}
inline void rename_new(const fs::path & source, const fs::path & target) {
#if defined(_WIN32)
    require(MoveFileExW(io_path(source).c_str(), io_path(target).c_str(), MOVEFILE_WRITE_THROUGH) != 0,
            "cannot publish skill without replacing an existing path");
#elif defined(__linux__)
    require(::syscall(SYS_renameat2, AT_FDCWD, source.c_str(), AT_FDCWD, target.c_str(), RENAME_NOREPLACE) == 0,
            "cannot publish skill without replacing an existing path");
#else
    // Fail closed: a check followed by replacing rename is not no-replace.
    (void)source; (void)target;
    require(false, "atomic no-replace skill publication is unsupported on this platform");
#endif
    sync_parent(target); sync_parent(source);
}
inline void write_atomic(const fs::path & path, const std::string & bytes) {
    static std::atomic<uint64_t> sequence{0};
#if defined(_WIN32)
    const auto process = GetCurrentProcessId();
#else
    const auto process = ::getpid();
#endif
    const fs::path temporary = path.parent_path() / (path.filename().u8string() + "." +
            std::to_string(process) + "." + std::to_string(++sequence) + ".tmp");
    write_new(temporary, bytes);
#if defined(_WIN32)
    require(MoveFileExW(io_path(temporary).c_str(), io_path(path).c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0, "cannot replace skill control file");
#else
    require(::rename(temporary.c_str(), path.c_str()) == 0, "cannot replace skill control file");
#endif
    sync_parent(path);
}
class writer_lock {
    handle file_;
public:
    explicit writer_lock(const fs::path & root) {
        fs::create_directories(root);
        const auto path = root / ".skill-writer.lock";
#if defined(_WIN32)
        file_.value = CreateFileW(io_path(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0,
                nullptr, OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        BY_HANDLE_FILE_INFORMATION info{};
        require(file_.value != INVALID_HANDLE_VALUE && GetFileInformationByHandle(file_.value, &info) &&
                !(info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)),
                "skill store is busy or its lock is redirected");
#else
        file_.value = ::open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
        require(file_.value >= 0 && ::flock(file_.value, LOCK_EX | LOCK_NB) == 0, "skill store is busy");
#endif
    }
    writer_lock(const writer_lock &) = delete;
    writer_lock & operator=(const writer_lock &) = delete;
};
} // namespace server_skill_storage
