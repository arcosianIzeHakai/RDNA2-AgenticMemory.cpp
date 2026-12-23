#include "server-file-clone.h"

#include <algorithm>
#include <filesystem>
#include <vector>

#if defined(_WIN32)
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <winioctl.h>
#endif

namespace server_speculative_ext {

namespace {

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (needed <= 1) {
        return {};
    }
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), needed);
    return out;
}

std::string wide_to_utf8(const wchar_t * wstr) {
    if (!wstr || wstr[0] == L'\0') {
        return {};
    }
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) {
        return {};
    }
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}
#endif

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

} // namespace

// ---------------------------------------------------------------------------
// ReFSBlockCloneHelper
// ---------------------------------------------------------------------------

VolumeCloneCapabilities ReFSBlockCloneHelper::probe_path(const std::string & path) {
    VolumeCloneCapabilities caps;

#if defined(_WIN32)
    std::filesystem::path fs_path(utf8_to_wide(path));
    std::error_code ec;
    if (!std::filesystem::exists(fs_path, ec)) {
        fs_path = fs_path.parent_path();
    }
    if (fs_path.empty()) {
        fs_path = std::filesystem::current_path(ec);
    }

    const std::wstring wpath = fs_path.wstring();
    HANDLE h = CreateFileW(
            wpath.c_str(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        caps.win32_error = static_cast<uint32_t>(GetLastError());
        caps.note        = "CreateFileW probe handle failed";
        return caps;
    }

    DWORD fs_flags = 0;
    wchar_t fs_name[MAX_PATH] = {};
    if (GetVolumeInformationByHandleW(
                h, nullptr, 0, nullptr, nullptr, &fs_flags, fs_name, MAX_PATH)) {
        caps.probed          = true;
        caps.filesystem_name = wide_to_utf8(fs_name);
#    ifdef FILE_SUPPORTS_BLOCK_REF_COUNTING
        caps.supports_block_ref_counting = (fs_flags & FILE_SUPPORTS_BLOCK_REF_COUNTING) != 0;
#    else
        caps.supports_block_ref_counting = (to_lower_ascii(caps.filesystem_name) == "refs");
#    endif
        caps.note = caps.supports_block_ref_counting
                ? "block_ref_counting_supported"
                : "block_ref_counting_not_supported_by_filesystem";
    } else {
        caps.win32_error = static_cast<uint32_t>(GetLastError());
        caps.note        = "GetVolumeInformationByHandleW failed";
    }

    wchar_t vol_path[MAX_PATH] = {};
    if (GetVolumePathNameW(wpath.c_str(), vol_path, MAX_PATH)) {
        DWORD spc = 0, bps = 0, free_cl = 0, tot_cl = 0;
        if (GetDiskFreeSpaceW(vol_path, &spc, &bps, &free_cl, &tot_cl)) {
            caps.cluster_size_bytes = static_cast<uint32_t>(spc * bps);
        }
    }

    CloseHandle(h);
#else
    (void) path;
    caps.note = "non_win32_platform";
#endif

    return caps;
}

BlockCloneResult ReFSBlockCloneHelper::clone_file_extents(
        const std::string & src_path,
        const std::string & dst_path,
        uint64_t src_offset,
        uint64_t dst_offset,
        uint64_t byte_count,
        bool allow_copy_fallback) {
    BlockCloneResult res;

#if defined(_WIN32)
    const std::wstring wsrc = utf8_to_wide(src_path);
    const std::wstring wdst = utf8_to_wide(dst_path);

    HANDLE h_src = CreateFileW(
            wsrc.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
    if (h_src == INVALID_HANDLE_VALUE) {
        res.win32_error = static_cast<uint32_t>(GetLastError());
        res.message     = "failed_to_open_source_file";
        return res;
    }

    HANDLE h_dst = CreateFileW(
            wdst.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ,
            nullptr,
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
    if (h_dst == INVALID_HANDLE_VALUE) {
        res.win32_error = static_cast<uint32_t>(GetLastError());
        res.message     = "failed_to_open_destination_file";
        CloseHandle(h_src);
        return res;
    }

    DWORD fs_flags = 0;
    wchar_t fs_name[MAX_PATH] = {};
    bool ref_counting = false;
    if (GetVolumeInformationByHandleW(h_dst, nullptr, 0, nullptr, nullptr, &fs_flags, fs_name, MAX_PATH)) {
#    ifdef FILE_SUPPORTS_BLOCK_REF_COUNTING
        ref_counting = (fs_flags & FILE_SUPPORTS_BLOCK_REF_COUNTING) != 0;
#    endif
    }
    res.supported = ref_counting;

    if (ref_counting) {
        LARGE_INTEGER required_end{};
        required_end.QuadPart = static_cast<LONGLONG>(dst_offset + byte_count);
        LARGE_INTEGER cur_size{};
        if (GetFileSizeEx(h_dst, &cur_size) && cur_size.QuadPart < required_end.QuadPart) {
            SetFilePointerEx(h_dst, required_end, nullptr, FILE_BEGIN);
            SetEndOfFile(h_dst);
        }

        DUPLICATE_EXTENTS_DATA dup{};
        dup.FileHandle                 = h_src;
        dup.SourceFileOffset.QuadPart  = static_cast<LONGLONG>(src_offset);
        dup.TargetFileOffset.QuadPart  = static_cast<LONGLONG>(dst_offset);
        dup.ByteCount.QuadPart         = static_cast<LONGLONG>(byte_count);

        DWORD bytes_ret = 0;
        if (DeviceIoControl(
                    h_dst,
                    FSCTL_DUPLICATE_EXTENTS_TO_FILE,
                    &dup,
                    sizeof(dup),
                    nullptr,
                    0,
                    &bytes_ret,
                    nullptr)) {
            res.cloned_via_refs = true;
            res.bytes_cloned    = byte_count;
            res.message         = "cloned_via_fsctl_duplicate_extents";
            CloseHandle(h_dst);
            CloseHandle(h_src);
            return res;
        }
        res.win32_error = static_cast<uint32_t>(GetLastError());
    }

    if (allow_copy_fallback) {
        LARGE_INTEGER src_pos{};
        src_pos.QuadPart = static_cast<LONGLONG>(src_offset);
        LARGE_INTEGER dst_pos{};
        dst_pos.QuadPart = static_cast<LONGLONG>(dst_offset);
        SetFilePointerEx(h_src, src_pos, nullptr, FILE_BEGIN);
        SetFilePointerEx(h_dst, dst_pos, nullptr, FILE_BEGIN);

        std::vector<uint8_t> buf(64 * 1024);
        uint64_t remaining = byte_count;
        uint64_t copied    = 0;
        while (remaining > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(remaining, buf.size()));
            DWORD got = 0;
            if (!ReadFile(h_src, buf.data(), chunk, &got, nullptr) || got == 0) {
                break;
            }
            DWORD wrote = 0;
            if (!WriteFile(h_dst, buf.data(), got, &wrote, nullptr) || wrote != got) {
                res.win32_error = static_cast<uint32_t>(GetLastError());
                break;
            }
            copied    += wrote;
            remaining -= wrote;
        }
        res.fallback_used = true;
        res.bytes_cloned  = copied;
        res.message       = (copied == byte_count) ? "fallback_copy_succeeded" : "fallback_copy_incomplete";
    } else {
        res.message = res.supported
                ? "fsctl_duplicate_extents_failed"
                : "block_ref_counting_unsupported_no_fallback";
    }

    CloseHandle(h_dst);
    CloseHandle(h_src);
#else
    (void) src_path;
    (void) dst_path;
    (void) src_offset;
    (void) dst_offset;
    (void) byte_count;
    (void) allow_copy_fallback;
    res.message = "non_win32_platform";
#endif

    return res;
}

} // namespace server_speculative_ext
