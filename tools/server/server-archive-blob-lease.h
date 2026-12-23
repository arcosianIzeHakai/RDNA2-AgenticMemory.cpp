#pragma once

#include <filesystem>
#include <cerrno>
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/file.h>
#    include <unistd.h>
#endif

namespace server_memory_archive {

class archive_blob_reader_busy : public std::runtime_error {
public:
    archive_blob_reader_busy()
        : std::runtime_error("memory archive storage temporarily unavailable: archive readers are active") {}
};

// This permanent profile-local coordination file must never be unlinked or
// replaced while the archive can be accessed. All participating connections
// acquire a shared lease BEFORE opening SQLite, retaining it through their
// last blob read. Retirement acquires exclusive BEFORE opening SQLite.
// Shared readers wait for maintenance; exclusive maintenance only tries, so
// nested readers never wait behind an exclusive waiter. A maintenance callback
// attempting a same-thread read fails rather than waiting on its own lease.
// Process termination releases the kernel lease. Exclusive leases are scoped
// to the acquiring thread; callbacks must not join another reader of this profile.
// This protocol does NOT establish that unmodified legacy binaries are absent.
class archive_blob_lease {
public:
    enum class mode { shared, exclusive };

    explicit archive_blob_lease(const std::filesystem::path & profile, mode access = mode::shared)
        : profile_(std::filesystem::canonical(profile)), exclusive_(access == mode::exclusive) {
        if (!exclusive_) {
            for (auto * held = exclusive_head_; held; held = held->previous_exclusive_) {
                if (std::filesystem::equivalent(held->profile_, profile_)) {
                    fail("maintenance callback cannot read through its own exclusive lease");
                }
            }
        }
        const auto path = profile_ / ".archive-blob-readers-v1.lock";
#if defined(_WIN32)
        handle_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) fail("cannot open reader lease");
        BY_HANDLE_FILE_INFORMATION information{};
        if (!GetFileInformationByHandle(handle_, &information) ||
            (information.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))) {
            CloseHandle(handle_); handle_ = INVALID_HANDLE_VALUE;
            fail("reader lease path is unsafe");
        }
        OVERLAPPED position{};
        const DWORD flags = exclusive_ ? LOCKFILE_FAIL_IMMEDIATELY | LOCKFILE_EXCLUSIVE_LOCK : 0;
        if (!LockFileEx(handle_, flags, 0, 1, 0, &position)) {
            const DWORD error = GetLastError();
            CloseHandle(handle_); handle_ = INVALID_HANDLE_VALUE;
            if (exclusive_ && error == ERROR_LOCK_VIOLATION) throw archive_blob_reader_busy();
            fail("reader lease is busy or unavailable");
        }
#else
        handle_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (handle_ < 0) fail("cannot open reader lease");
        if (::flock(handle_, exclusive_ ? LOCK_EX | LOCK_NB : LOCK_SH) != 0) {
            const int error = errno;
            ::close(handle_); handle_ = -1;
            if (exclusive_ && (error == EWOULDBLOCK || error == EAGAIN)) throw archive_blob_reader_busy();
            fail("reader lease is busy or unavailable");
        }
#endif
        if (exclusive_) {
            previous_exclusive_ = exclusive_head_;
            exclusive_head_ = this;
        }
    }

    ~archive_blob_lease() {
        if (exclusive_) {
            auto ** link = &exclusive_head_;
            while (*link && *link != this) link = &(*link)->previous_exclusive_;
            if (*link) *link = previous_exclusive_;
        }
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (handle_ >= 0) ::close(handle_);
#endif
    }
    archive_blob_lease(const archive_blob_lease &) = delete;
    archive_blob_lease & operator=(const archive_blob_lease &) = delete;

    bool owns_exclusive(const std::filesystem::path & profile) const {
        return exclusive_ && std::filesystem::equivalent(profile_, profile);
    }

private:
    [[noreturn]] static void fail(const char * detail) {
        throw std::runtime_error(std::string("memory archive storage temporarily unavailable: ") + detail);
    }
    std::filesystem::path profile_;
    bool exclusive_;
    inline static thread_local archive_blob_lease * exclusive_head_ = nullptr;
    archive_blob_lease * previous_exclusive_ = nullptr;
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int handle_ = -1;
#endif
};

} // namespace server_memory_archive
