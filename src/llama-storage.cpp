#include "llama-storage.h"
#include "llama-storage-calibration-policy.h"
#include "llama-storage-workspace.h"

#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <string>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <bcrypt.h>
#include <psapi.h>
#endif

namespace {
constexpr uint64_t mib = 1024ull * 1024;
constexpr uint64_t workspace_limit = 32 * mib;
constexpr uint64_t sample_bytes = 8 * mib;
constexpr uint64_t write_sample_bytes = 64 * mib;
constexpr uint64_t read_sample_bytes = 32 * mib;
uint64_t read_limit_env(const char * name, uint64_t fallback = 0ull) noexcept {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    uint64_t val = 0;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p; ++p) {
        if (*p < '0' || *p > '9') return fallback;
        const uint64_t digit = uint64_t(*p - '0');
        if (val > (UINT64_MAX - digit) / 10ull) return fallback;
        val = val * 10ull + digit;
    }
    return val;
}
constexpr uint64_t disk_floor = 0ull; // 0 = disabled (opt-in via LLAMA_STORAGE_DISK_FLOOR_BYTES)
constexpr uint64_t ttl_seconds = 7 * 24 * 3600;
constexpr uint64_t cooldown_seconds = 300;
using clock_type = std::chrono::steady_clock;

uint64_t unix_seconds() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

template<size_t N> void copy_text(char (&dest)[N], const std::string & text) {
    std::snprintf(dest, N, "%s", text.c_str());
}

llama_storage_profile conservative(const char * reason) {
    llama_storage_profile p = {};
    p.schema = LLAMA_STORAGE_PROFILE_SCHEMA;
    p.status = LLAMA_STORAGE_FALLBACK;
    p.logical_sector_bytes = p.physical_sector_bytes = p.alignment_bytes = 4096;
    p.read.block_bytes = p.write.block_bytes = (uint32_t) mib;
    p.read.queue_depth = p.write.queue_depth = 1;
    copy_text(p.reason, reason);
    return p;
}

struct entry {
    std::mutex mutex;
    llama_storage_profile profile = {};
    unsigned drift[2] = {};
    bool invalid = false;
    bool calibrating = false;
};
std::mutex profiles_mutex;
std::mutex calibration_mutex; // One <=32 MiB reservation, never held across profile callbacks.
std::map<std::string, std::shared_ptr<entry>> profiles;
std::shared_ptr<entry> volume_entry(const std::string & id) {
    std::lock_guard<std::mutex> lock(profiles_mutex);
    auto & value=profiles[id];if(!value)value=std::make_shared<entry>();return value;
}

// Explicit bytes avoid serializing C++ objects. Schema/size/checksum reject
// truncated, stale or corrupt records; this is not a cryptographic integrity API.
uint64_t checksum(const unsigned char * data, size_t size) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) { h ^= data[i]; h *= 1099511628211ull; }
    return h;
}

bool tuning_valid(const llama_storage_tuning & t, uint32_t alignment) {
    return t.mode <= LLAMA_STORAGE_UNBUFFERED && t.block_bytes >= 65536 &&
        t.block_bytes <= 4 * mib && t.queue_depth >= 1 && t.queue_depth <= 8 &&
        alignment != 0 && t.block_bytes % alignment == 0 &&
        (uint64_t) t.block_bytes * t.queue_depth <= workspace_limit &&
        std::isfinite(t.bytes_per_second) && t.bytes_per_second > 0 &&
        t.bytes_per_second<=1e12 && std::isfinite(t.completed_bytes_per_second) && t.completed_bytes_per_second>0 && t.completed_bytes_per_second<=1e12 &&
        std::isfinite(t.final_flush_ms) && t.final_flush_ms>=0 && std::isfinite(t.mean_io_ms) && t.mean_io_ms >= 0;
}

#ifdef _WIN32
struct handle {
    HANDLE value = INVALID_HANDLE_VALUE;
    explicit handle(HANDLE h = INVALID_HANDLE_VALUE) : value(h) {}
    ~handle() { if (value != INVALID_HANDLE_VALUE && value != nullptr) { CloseHandle(value); } }
    handle(const handle &) = delete;
    handle & operator=(const handle &) = delete;
};

std::wstring widen(const char * s) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, nullptr, 0);
    if (n <= 0) { return {}; }
    std::vector<wchar_t> b((size_t) n);
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, b.data(), n)) { return {}; }
    return b.data();
}

std::string narrow(const wchar_t * s) {
    int n = WideCharToMultiByte(CP_UTF8, 0, s, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 0) { return {}; }
    std::vector<char> b((size_t) n);
    WideCharToMultiByte(CP_UTF8, 0, s, -1, b.data(), n, nullptr, nullptr);
    return b.data();
}

using directory_pins = std::vector<std::unique_ptr<handle>>;

bool final_name(HANDLE file, std::wstring & name) {
    std::vector<wchar_t> buffer(32768);
    const DWORD n = GetFinalPathNameByHandleW(file, buffer.data(), DWORD(buffer.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_GUID);
    if (!n || n >= buffer.size()) { return false; }
    name.assign(buffer.data(), n);
    return true;
}

bool owned_location(HANDLE file, const std::wstring & folder) {
    std::wstring name;
    FILE_ATTRIBUTE_TAG_INFO attributes = {};
    if (!GetFileInformationByHandleEx(file, FileAttributeTagInfo, &attributes, sizeof(attributes)) ||
            (attributes.FileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) || !final_name(file, name)) { return false; }
    return name.size() > folder.size() &&
        CompareStringOrdinal(name.data(), int(folder.size()), folder.data(), int(folder.size()), TRUE) == CSTR_EQUAL &&
        name.find(L'\\', folder.size()) == std::wstring::npos;
}

// facts() re-pins every ancestor and re-queries volume/device identity on
// every call, and llama_storage_profile_get pays it before its in-process
// profile cache check. Measured ~1.0ms per writer creation (storage
// investigation Phase 3), in fresh and long-lived processes alike. Volume
// facts for a folder do not change within a process unless the volume is
// replaced; force/invalidate request fresh facts and writer/reader paths
// still pin ancestors themselves. Cache the derived skeleton keyed by the
// normalized lexical folder; evict on profile_invalidate.
// Second level (storage closeout Phase 3): a fresh folder on an already
// derived volume (e.g. the throughput fixture's per-invocation root) misses
// the folder key and repaid the full ~1.1ms derivation on every save. Key
// a copy by volume_id as well: derive the id cheaply (volume path/name/
// serial only), verify the target directory's canonical GUID path belongs
// to that volume, and reuse the skeleton. Folder hit remains first level;
// full derivation remains the fallback; invalidate re-derives via
// use_cache=false and overwrites both levels.
std::mutex facts_cache_mutex;
std::map<std::string, std::pair<llama_storage_profile, std::wstring>> facts_cache;
std::map<std::string, llama_storage_profile> facts_cache_by_volume;

bool normalize_folder(const char * directory, std::wstring & folder, std::string & error) {
    folder = widen(directory);
    if (folder.empty()) { error = "invalid UTF-8 directory"; return false; }
    DWORD attributes = GetFileAttributesW(folder.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY)) {
        error = "cache directory must already exist"; return false;
    }
    std::vector<wchar_t> full(32768);
    DWORD count = GetFullPathNameW(folder.c_str(), (DWORD) full.size(), full.data(), nullptr);
    if (count == 0 || count >= full.size()) { error = "cannot resolve cache directory"; return false; }
    folder.assign(full.data());
    if(folder.size()>=7 && folder.compare(0,4,L"\\\\?\\")==0 && folder[5]==L':')folder.erase(0,4);
    std::replace(folder.begin(), folder.end(), L'/', L'\\');
    while (folder.size() > 3 && folder.back() == L'\\' && folder[folder.size()-2]!=L'}') { folder.pop_back(); }
    return true;
}

void copy_facts_skeleton(llama_storage_profile & p, const llama_storage_profile & s) {
    std::memcpy(p.volume_id, s.volume_id, sizeof(p.volume_id));
    std::memcpy(p.filesystem, s.filesystem, sizeof(p.filesystem));
    std::memcpy(p.host_id, s.host_id, sizeof(p.host_id));
    p.capacity_bytes = s.capacity_bytes; p.free_bytes = s.free_bytes;
    p.host_memory_bytes = s.host_memory_bytes;
    p.logical_sector_bytes = s.logical_sector_bytes;
    p.physical_sector_bytes = s.physical_sector_bytes;
    p.alignment_bytes = s.alignment_bytes; p.drive_type = s.drive_type;
    p.bus_type = s.bus_type; p.device_number = s.device_number;
    p.device_partition = s.device_partition;
}

// Cheap volume identity only (mount point + GUID name + serial): enough to
// key the second-level cache without ancestor pins or device queries.
bool cheap_volume_identity(const std::wstring & lexical, std::string & volume_id, std::wstring & volume_guid) {
    wchar_t root[32768] = {}, volume[256] = {};
    DWORD serial = 0;
    if (!GetVolumePathNameW(lexical.c_str(), root, 32768)) { return false; }
    if (!GetVolumeNameForVolumeMountPointW(root, volume, 256)) { return false; }
    if (!GetVolumeInformationW(root, nullptr, 0, &serial, nullptr, nullptr, nullptr, 0)) { return false; }
    volume_guid.assign(volume);
    volume_id = narrow(volume) + ":" + std::to_string(serial);
    return true;
}

bool facts(const char * directory, llama_storage_profile & p, std::wstring & folder, std::string & error, directory_pins & pins, bool use_cache = true) {
    std::wstring lexical;
    if (!normalize_folder(directory, lexical, error)) { return false; }
    if (use_cache) {
        std::lock_guard<std::mutex> lock(facts_cache_mutex);
        const auto it = facts_cache.find(narrow(lexical.c_str()));
        if (it != facts_cache.end()) {
            const DWORD attributes = GetFileAttributesW(it->second.second.c_str());
            if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY)) {
                copy_facts_skeleton(p, it->second.first);
                folder = it->second.second; pins.clear(); return true;
            }
            facts_cache.erase(it);
        }
    }
    if (use_cache) {
        // Volume-keyed second level: same volume, new folder. Reuse the
        // skeleton only after pinning THIS directory and verifying its
        // canonical GUID path belongs to the derived volume.
        std::string volume_id; std::wstring volume_guid;
        if (cheap_volume_identity(lexical, volume_id, volume_guid)) {
            llama_storage_profile skeleton; bool have = false;
            {
                std::lock_guard<std::mutex> lock(facts_cache_mutex);
                const auto vit = facts_cache_by_volume.find(volume_id);
                if (vit != facts_cache_by_volume.end()) { skeleton = vit->second; have = true; }
            }
            if (have) {
                auto pin = std::make_unique<handle>(CreateFileW(lexical.c_str(), FILE_READ_ATTRIBUTES,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
                FILE_ATTRIBUTE_TAG_INFO tag = {};
                if (pin->value != INVALID_HANDLE_VALUE &&
                        GetFileInformationByHandleEx(pin->value, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                        (tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !(tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                    std::wstring canonical;
                    if (final_name(pin->value, canonical)) {
                        if (canonical.back() != L'\\') { canonical += L'\\'; }
                        if (CompareStringOrdinal(canonical.data(), int(volume_guid.size()), volume_guid.data(),
                                int(volume_guid.size()), TRUE) == CSTR_EQUAL) {
                            copy_facts_skeleton(p, skeleton);
                            folder = canonical;
                            pins.clear(); pins.push_back(std::move(pin));
                            {
                                std::lock_guard<std::mutex> lock(facts_cache_mutex);
                                facts_cache[narrow(lexical.c_str())] = {skeleton, folder};
                            }
                            return true;
                        }
                    }
                }
            }
        }
    }
    folder = lexical;
    // Pin every ancestor without DELETE sharing. Reject reparse points rather
    // than trusting lexical drive-letter paths; all subsequent file names use
    // the final volume-GUID path while these handles remain alive.
    size_t root_length=folder.size()>=3 && folder[1]==L':' && (folder[2]==L'\\' || folder[2]==L'/')?3:0;
    if(!root_length && folder.size()>12 && CompareStringOrdinal(folder.data(),11,L"\\\\?\\Volume{",11,TRUE)==CSTR_EQUAL){const auto close=folder.find(L"}\\");if(close!=std::wstring::npos)root_length=close+2;}
    if (!root_length || root_length>folder.size()) {
        error = "absolute local cache directory required"; return false;
    }
    for (size_t end = root_length;;) {
        const auto path = folder.substr(0, end);
        auto pin = std::make_unique<handle>(CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
        FILE_ATTRIBUTE_TAG_INFO tag = {};
        if (pin->value == INVALID_HANDLE_VALUE || !GetFileInformationByHandleEx(pin->value, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                !(tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) || (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            error = "cache directory ancestor unavailable or reparse point"; return false;
        }
        pins.push_back(std::move(pin));
        if (end == folder.size()) { break; }
        const auto next = folder.find(L'\\', end + (end == root_length ? 0 : 1));
        end = next == std::wstring::npos ? folder.size() : next;
    }
    if (!final_name(pins.back()->value, folder)) { error = "cannot identify pinned cache directory"; return false; }
    if (folder.back() != L'\\') { folder += L'\\'; }
    wchar_t root[32768] = {}, volume[256] = {}, filesystem[64] = {}, host[256] = {};
    if (!GetVolumePathNameW(folder.c_str(), root, 32768) ||
        !GetVolumeNameForVolumeMountPointW(root, volume, 256)) {
        error = "stable local volume identity unavailable"; return false;
    }
    DWORD serial = 0, sectors_per_cluster = 0, sector = 0, free_clusters = 0, total_clusters = 0;
    ULARGE_INTEGER available = {}, total = {}, free = {};
    if (!GetVolumeInformationW(root, nullptr, 0, &serial, nullptr, nullptr, filesystem, 64) ||
        !GetDiskFreeSpaceW(root, &sectors_per_cluster, &sector, &free_clusters, &total_clusters) ||
        !GetDiskFreeSpaceExW(root, &available, &total, &free)) {
        error = "volume geometry or capacity query failed"; return false;
    }
    copy_text(p.volume_id, narrow(volume) + ":" + std::to_string(serial));
    copy_text(p.filesystem, narrow(filesystem));
    p.capacity_bytes = total.QuadPart;
    p.free_bytes = available.QuadPart;
    p.logical_sector_bytes = p.physical_sector_bytes = sector;
    p.drive_type = GetDriveTypeW(root);
    DWORD host_size = 256;
    GetComputerNameW(host, &host_size);
    SYSTEM_INFO system = {};
    GetNativeSystemInfo(&system);
    MEMORYSTATUSEX memory = {}; memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory)) { p.host_memory_bytes = memory.ullTotalPhys; }
    copy_text(p.host_id, narrow(host) + ":" + std::to_string(system.wProcessorArchitecture) +
            ":" + std::to_string(system.dwNumberOfProcessors));

    std::wstring device = volume;
    if (!device.empty() && device.back() == L'\\') { device.pop_back(); }
    handle h(CreateFileW(device.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, 0, nullptr));
    if (h.value != INVALID_HANDLE_VALUE) {
        STORAGE_PROPERTY_QUERY query = {}; query.PropertyId = StorageAccessAlignmentProperty;
        query.QueryType = PropertyStandardQuery;
        STORAGE_ACCESS_ALIGNMENT_DESCRIPTOR alignment = {};
        DWORD got = 0;
        if (DeviceIoControl(h.value, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query),
                    &alignment, sizeof(alignment), &got, nullptr) && got >= sizeof(alignment)) {
            p.logical_sector_bytes = alignment.BytesPerLogicalSector;
            p.physical_sector_bytes = alignment.BytesPerPhysicalSector;
        }
        STORAGE_DEVICE_NUMBER number = {};
        if (DeviceIoControl(h.value, IOCTL_STORAGE_GET_DEVICE_NUMBER, nullptr, 0,
                    &number, sizeof(number), &got, nullptr)) {
            p.device_number = number.DeviceNumber; p.device_partition = number.PartitionNumber;
        }
        query.PropertyId = StorageDeviceProperty;
        unsigned char description[4096] = {};
        if (DeviceIoControl(h.value, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query),
                    description, sizeof(description), &got, nullptr) && got >= sizeof(STORAGE_DEVICE_DESCRIPTOR)) {
            p.bus_type = ((STORAGE_DEVICE_DESCRIPTOR *) description)->BusType;
        }
    }
    p.alignment_bytes = std::max(p.logical_sector_bytes, p.physical_sector_bytes);
    if (p.alignment_bytes == 0 || p.alignment_bytes > 65536 ||
        (p.alignment_bytes & (p.alignment_bytes - 1)) != 0 ||
        p.logical_sector_bytes == 0 || p.physical_sector_bytes == 0) {
        error = "unsupported or unreported sector alignment"; return false;
    }
    { std::lock_guard<std::mutex> lock(facts_cache_mutex); facts_cache[narrow(lexical.c_str())] = {p, folder}; facts_cache_by_volume[std::string(p.volume_id)] = p; }
    return true;
}

std::wstring profile_path(const std::wstring & folder, const llama_storage_profile & p) {
    char suffix[32];
    std::snprintf(suffix, sizeof(suffix), "%016llx", (unsigned long long)
            checksum((const unsigned char *) p.volume_id, std::strlen(p.volume_id)));
    return folder + L".llama-storage-v2-" + widen(suffix);
}

// Fixed little-endian wire fields, not compiler/ABI padding. SHA protects the
// bounded record against corruption; measured values remain untrusted hints.
struct codec {
    std::vector<unsigned char> & bytes;
    size_t offset = 0;
    bool reading;
    void integer(uint64_t & value, unsigned count) {
        if (reading) {
            if (offset > bytes.size() || count > bytes.size() - offset) { throw std::runtime_error("truncated storage profile"); }
            value = 0; for (unsigned i = 0; i < count; ++i) { value |= uint64_t(bytes[offset++]) << (8*i); }
        } else { for (unsigned i = 0; i < count; ++i) { bytes.push_back((unsigned char) (value >> (8*i))); } }
    }
    void number(uint64_t & value) { integer(value, 8); }
    void number(uint32_t & value) { uint64_t v = value; integer(v, 4); value = uint32_t(v); }
    void real(double & value) { uint64_t v = 0; std::memcpy(&v, &value, 8); integer(v, 8); std::memcpy(&value, &v, 8); }
    template<size_t N> void text(char (&value)[N]) {
        for (size_t i = 0; i < N; ++i) { uint64_t v = (unsigned char)value[i]; integer(v, 1); value[i] = (char)v; }
        if (!std::memchr(value, 0, N)) { throw std::runtime_error("unterminated storage profile field"); }
    }
};

void fields(codec & c, llama_storage_profile & p) {
    c.number(p.schema);c.number(p.status);c.text(p.volume_id);c.text(p.filesystem);c.text(p.host_id);
    c.number(p.capacity_bytes);c.number(p.free_bytes);c.number(p.host_memory_bytes);c.number(p.calibrated_unix_seconds);
    c.number(p.logical_sector_bytes);c.number(p.physical_sector_bytes);c.number(p.alignment_bytes);c.number(p.drive_type);
    c.number(p.bus_type);c.number(p.device_number);c.number(p.device_partition);c.number(p.candidates_completed);
    c.number(p.calibration_bytes);c.number(p.workspace_bytes);c.real(p.calibration_ms);
    for (auto * t : {&p.read,&p.write}) { c.number(t->mode);c.number(t->block_bytes);c.number(t->queue_depth);c.real(t->bytes_per_second);c.real(t->mean_io_ms);c.real(t->completed_bytes_per_second);c.real(t->final_flush_ms); }
    c.number(p.last_transfer_bytes);c.real(p.last_transfer_ms);c.number(p.last_transfer_direction);c.number(p.last_transfer_succeeded);c.number(p.recalibration_pending);c.number(p.profile_revision);c.number(p.cancelled_inflight_requests);c.number(p.drained_inflight_requests);c.real(p.unbuffered_read_reference_bps);c.real(p.buffered_read_observed_bps);c.number(p.buffered_read_cache_sensitive);c.text(p.reason);
}

bool sha256(const std::vector<unsigned char> & bytes, unsigned char (&digest)[32]) {
    BCRYPT_ALG_HANDLE algorithm = nullptr;BCRYPT_HASH_HANDLE hash = nullptr;
    bool ok = BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) >= 0;
    if (ok) { ok = BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0) >= 0; }
    if (ok) { ok = BCryptHashData(hash, const_cast<PUCHAR>(bytes.data()), (ULONG) bytes.size(), 0) >= 0 && BCryptFinishHash(hash, digest, sizeof(digest), 0) >= 0; }
    if (hash) { BCryptDestroyHash(hash); }if (algorithm) { BCryptCloseAlgorithmProvider(algorithm, 0); }
    return ok;
}

std::wstring generation_name(const std::wstring & folder,const llama_storage_profile & p,const unsigned char * hash) {
    std::wstring hex;static const wchar_t alphabet[]=L"0123456789abcdef";for(unsigned i=0;i<32;++i){hex+=alphabet[hash[i]>>4];hex+=alphabet[hash[i]&15];}
    return profile_path(folder,p)+L"-"+std::to_wstring(p.profile_revision)+L"-"+hex+L".profile";
}

bool load_profile(const std::wstring & filename, const std::wstring & folder, llama_storage_profile & out,HANDLE borrowed=INVALID_HANDLE_VALUE) {
    handle own(borrowed==INVALID_HANDLE_VALUE?CreateFileW(filename.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr):INVALID_HANDLE_VALUE);
    const HANDLE file=borrowed==INVALID_HANDLE_VALUE?own.value:borrowed;
    if (file == INVALID_HANDLE_VALUE || !owned_location(file, folder)) { return false; }
    LARGE_INTEGER size = {};
    DWORD got = 0;
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 64 || size.QuadPart > 4096) { return false; }
    std::vector<unsigned char> bytes(size_t(size.QuadPart));
    if (!ReadFile(file, bytes.data(), DWORD(bytes.size()), &got, nullptr) || got != bytes.size()) { return false; }
    unsigned char expected[32],actual[32];std::memcpy(expected, bytes.data()+bytes.size()-32, 32);bytes.resize(bytes.size()-32);
    if (!sha256(bytes,actual) || std::memcmp(expected,actual,32)) { return false; }
    llama_storage_profile p = {};
    try { codec c{bytes,0,true};uint64_t magic=0;c.number(magic);if(magic!=0x32524f5453414d4cull)return false;fields(c,p);if(c.offset!=bytes.size())return false; } catch (...) { return false; }
    if (p.schema != LLAMA_STORAGE_PROFILE_SCHEMA || p.status != LLAMA_STORAGE_READY ||
        p.logical_sector_bytes==0 || p.physical_sector_bytes==0 || p.alignment_bytes>65536 ||
        p.alignment_bytes!=std::max(p.logical_sector_bytes,p.physical_sector_bytes) ||
        (p.alignment_bytes & (p.alignment_bytes-1)) || p.free_bytes>p.capacity_bytes || !p.capacity_bytes ||
        !tuning_valid(p.read, p.alignment_bytes) || !tuning_valid(p.write, p.alignment_bytes) ||
        p.workspace_bytes > workspace_limit || p.workspace_bytes<uint64_t(p.read.block_bytes)*p.read.queue_depth ||
        p.workspace_bytes<uint64_t(p.write.block_bytes)*p.write.queue_depth || p.calibration_bytes>5*1024*mib || !std::isfinite(p.calibration_ms) ||
        p.calibration_ms <= 0 || p.candidates_completed == 0 || p.candidates_completed > 64 ||
        !std::isfinite(p.last_transfer_ms) || p.last_transfer_ms<0 || p.last_transfer_direction>1 ||
        p.last_transfer_succeeded>1 || p.recalibration_pending>2 || !p.profile_revision || p.profile_revision>0x10000000000000ull || !p.calibrated_unix_seconds || p.calibrated_unix_seconds>unix_seconds()+60) { return false; }
    if(!std::isfinite(p.unbuffered_read_reference_bps) || p.unbuffered_read_reference_bps<=0 || p.unbuffered_read_reference_bps>1e12 ||
            !std::isfinite(p.buffered_read_observed_bps) || p.buffered_read_observed_bps<0 || p.buffered_read_observed_bps>1e12 || p.buffered_read_cache_sensitive>1)return false;
    const auto expected_name=generation_name(folder,p,actual);
    if(CompareStringOrdinal(filename.c_str(),-1,expected_name.c_str(),-1,TRUE)!=CSTR_EQUAL)return false;
    out = p;
    return true;
}

std::wstring unique_suffix() {
    static std::atomic<uint64_t> serial{0};
    return std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(GetTickCount64()) +
        L"-" + std::to_wstring(serial.fetch_add(1));
}

bool load_latest(const std::wstring & prefix,const std::wstring & folder,const llama_storage_profile & actual,llama_storage_profile & out) {
    WIN32_FIND_DATAW found={};HANDLE scan=FindFirstFileW((prefix+L"-*.profile").c_str(),&found);if(scan==INVALID_HANDLE_VALUE)return false;
    bool any=false;unsigned count=0;
    do{
        if(++count>256){any=false;break;}
        llama_storage_profile candidate={};
        if(!(found.dwFileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT)) &&
                load_profile(folder+found.cFileName,folder,candidate) && !std::strcmp(candidate.volume_id,actual.volume_id) &&
                (!any || candidate.profile_revision>out.profile_revision)){out=candidate;any=true;}
    }while(FindNextFileW(scan,&found));
    FindClose(scan);return any;
}

void prune_generations(const std::wstring & prefix,const std::wstring & folder,const llama_storage_profile & current) {
    struct generation {std::wstring name;uint64_t revision;};std::vector<generation> valid;
    WIN32_FIND_DATAW found={};HANDLE scan=FindFirstFileW((prefix+L"-*.profile").c_str(),&found);if(scan==INVALID_HANDLE_VALUE)return;
    unsigned examined=0;
    do{
        if(++examined>256)break;
        llama_storage_profile p={};const auto name=folder+found.cFileName;
        if(load_profile(name,folder,p) && !std::strcmp(p.volume_id,current.volume_id))valid.push_back({name,p.profile_revision});
    }while(FindNextFileW(scan,&found));FindClose(scan);
    std::sort(valid.begin(),valid.end(),[](const generation&a,const generation&b){return a.revision>b.revision;});
    for(size_t i=2;i<valid.size();++i){
        // Revalidate the SAME delete-capable handle. No pathname deletion and
        // no cleanup of unrecognized, corrupt or reparse generations.
        handle file(CreateFileW(valid[i].name.c_str(),GENERIC_READ|DELETE,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
        llama_storage_profile p={};
        if(file.value!=INVALID_HANDLE_VALUE && load_profile(valid[i].name,folder,p,file.value) &&
                !std::strcmp(p.volume_id,current.volume_id) && p.profile_revision==valid[i].revision){
            FILE_DISPOSITION_INFO disposition={TRUE};SetFileInformationByHandle(file.value,FileDispositionInfo,&disposition,sizeof(disposition));
        }
    }
}

bool persist(const std::wstring & prefix, const std::wstring & folder, llama_storage_profile & p) {
    handle publication_lock(CreateFileW((prefix+L".lock").c_str(),GENERIC_READ|GENERIC_WRITE|DELETE,0,nullptr,CREATE_NEW,
                FILE_FLAG_DELETE_ON_CLOSE|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
    if(publication_lock.value==INVALID_HANDLE_VALUE || !owned_location(publication_lock.value,folder))return false;
    llama_storage_profile previous={};auto copy=p;
    const bool existing=load_latest(prefix,folder,p,previous);
    copy.profile_revision=existing?previous.profile_revision+1:1;
    if(copy.profile_revision>0x10000000000000ull)return false;
    std::vector<unsigned char> bytes;codec c{bytes,0,false};uint64_t magic=0x32524f5453414d4cull;c.number(magic);fields(c,copy);
    unsigned char hash[32];if(!sha256(bytes,hash))return false;
    bytes.insert(bytes.end(),hash,hash+32);
    const auto destination=generation_name(folder,copy,hash);
    const auto temporary=prefix+L".tmp-"+unique_suffix();
    handle file(CreateFileW(temporary.c_str(),GENERIC_WRITE|DELETE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
    if(file.value==INVALID_HANDLE_VALUE)return false;
    DWORD written=0;
    bool ok=owned_location(file.value,folder) && WriteFile(file.value,bytes.data(),DWORD(bytes.size()),&written,nullptr) && written==bytes.size() && FlushFileBuffers(file.value);
    if(ok){
        auto rename_name=destination;
        // SetFileInformationByHandle passes the absolute name to the native
        // rename operation: retain the pinned volume GUID, using NT syntax.
        if(rename_name.compare(0,4,L"\\\\?\\")==0)rename_name[1]=L'?';
        const size_t name_bytes=rename_name.size()*sizeof(wchar_t);
        std::vector<unsigned char> storage(sizeof(FILE_RENAME_INFO)+name_bytes+sizeof(wchar_t));
        auto * rename=reinterpret_cast<FILE_RENAME_INFO*>(storage.data());rename->ReplaceIfExists=FALSE;rename->RootDirectory=nullptr;rename->FileNameLength=DWORD(name_bytes);
        std::memcpy(rename->FileName,rename_name.data(),name_bytes);
        ok=SetFileInformationByHandle(file.value,FileRenameInfo,rename,DWORD(storage.size()))!=FALSE;
    }
    if(!ok){const DWORD error=GetLastError();std::fprintf(stderr,"llama_storage_profile_publish: error=%lu\n",(unsigned long)error);FILE_DISPOSITION_INFO disposition={TRUE};SetFileInformationByHandle(file.value,FileDispositionInfo,&disposition,sizeof(disposition));}
    else {p.profile_revision=copy.profile_revision;CloseHandle(file.value);file.value=INVALID_HANDLE_VALUE;prune_generations(prefix,folder,p);}
    return ok;
}

bool matches(const llama_storage_profile & old, const llama_storage_profile & now) {
    if (std::strcmp(old.volume_id, now.volume_id) || std::strcmp(old.host_id, now.host_id) ||
        std::strcmp(old.filesystem, now.filesystem) || old.capacity_bytes != now.capacity_bytes ||
        old.logical_sector_bytes != now.logical_sector_bytes || old.physical_sector_bytes != now.physical_sector_bytes || old.alignment_bytes != now.alignment_bytes ||
        old.device_number != now.device_number || old.device_partition != now.device_partition ||
        old.bus_type != now.bus_type || old.host_memory_bytes != now.host_memory_bytes) { return false; }
    uint64_t age = unix_seconds() >= old.calibrated_unix_seconds ? unix_seconds() - old.calibrated_unix_seconds : ttl_seconds;
    if (age >= ttl_seconds || old.recalibration_pending==2 || (old.recalibration_pending && age>=cooldown_seconds)) { return false; }
    const uint64_t delta = old.free_bytes > now.free_bytes ? old.free_bytes - now.free_bytes : now.free_bytes - old.free_bytes;
    // Ignore ordinary cache churn; five minute cooldown, then >=5% of the
    // calibration's available capacity (at least128MiB) is material.
    return age < cooldown_seconds || delta < std::max<uint64_t>(128 * mib, old.free_bytes / 20);
}

struct aligned_memory {
    void * value = nullptr;
    ~aligned_memory() { if (value) { VirtualFree(value, 0, MEM_RELEASE); } }
};

struct request {
    OVERLAPPED ov = {};
    bool active = false;
    clock_type::time_point started;
};

bool interrupted(llama_storage_abort_callback cb, void * data, clock_type::time_point deadline) {
    try { return (cb && cb(data)) || clock_type::now() >= deadline; }
    catch (...) { return true; } // Never unwind through outstanding OVERLAPPED objects.
}

// All pending requests are drained before handle/event/buffer destruction, even
// on cancellation. Windows storage-driver cancellation latency is not bounded.
bool transfer(HANDLE file, HANDLE port, unsigned char * memory, uint32_t block, uint32_t depth, bool write,uint64_t sample_size,
        llama_storage_abort_callback cb, void * data, clock_type::time_point deadline,
        double & rate, double & latency, uint64_t & transferred, uint32_t & cancelled_pending, uint32_t & drained_pending) {
    if (!block || !depth || uint64_t(block)*depth>workspace_limit || !sample_size || sample_size>write_sample_bytes || sample_size%block) { return false; }
    // Each file owns its completion port. Immediate successful submissions
    // still queue exactly one completion (no SKIP_COMPLETION_PORT_ON_SUCCESS).
    if (!port || port==INVALID_HANDLE_VALUE) { return false; }
    std::vector<request> requests(depth);
    auto start = clock_type::now();
    uint64_t next = 0, complete = 0, count = 0;
    double sum_latency = 0;
    bool ok = true;size_t pending=0;
    while (complete < sample_size && ok) {
        if (interrupted(cb, data, deadline)) { ok = false; break; }
        for (size_t i = 0; i < requests.size() && next < sample_size; ++i) {
            auto & r = requests[i];
            if (r.active) { continue; }
            r.ov = {};
            r.ov.Offset = (DWORD) next; r.ov.OffsetHigh = (DWORD) (next >> 32);
            r.started = clock_type::now(); r.active = true;
            DWORD bytes = 0;
            BOOL submitted = write ? WriteFile(file, memory + i * block, block, &bytes, &r.ov) :
                ReadFile(file, memory + i * block, block, &bytes, &r.ov);
            if (!submitted && GetLastError() != ERROR_IO_PENDING) { r.active = false; ok = false; break; }
            ++pending;next += block;
        }
        if (!ok || interrupted(cb,data,deadline)) { ok=false;break; }
        DWORD bytes=0;ULONG_PTR key=0;OVERLAPPED * completed=nullptr;
        const BOOL success=GetQueuedCompletionStatus(port,&bytes,&key,&completed,20);
        if (!completed) {
            if (!success && GetLastError()!=WAIT_TIMEOUT) { ok=false; }
            continue;
        }
        auto found=std::find_if(requests.begin(),requests.end(),[&](const request&r){return &r.ov==completed;});
        if(found==requests.end() || !found->active || key!=1){ok=false;break;}
        found->active=false;--pending;
        if(!success || bytes!=block){ok=false;break;}
        complete+=bytes;++count;
        sum_latency+=std::chrono::duration<double,std::milli>(clock_type::now()-found->started).count();
    }
    if (pending) { cancelled_pending+=uint32_t(pending);CancelIoEx(file, nullptr); }
    // Cancellation is a request, not completion. Drain every submitted packet
    // before releasing OVERLAPPED objects, the port, the file or aligned memory.
    while(pending){
        DWORD bytes=0;ULONG_PTR key=0;OVERLAPPED * completed=nullptr;
        GetQueuedCompletionStatus(port,&bytes,&key,&completed,INFINITE);
        if(!completed)continue;
        for(auto&r:requests)if(&r.ov==completed && r.active){r.active=false;--pending;++drained_pending;break;}
    }
    transferred += complete;
    const double seconds = std::chrono::duration<double>(clock_type::now() - start).count();
    if (!ok || complete != sample_size || seconds <= 0 || count == 0) { return false; }
    rate = complete / seconds; latency = sum_latency / count;
    return std::isfinite(rate) && rate > 0;
}

struct sample_file {
    handle file;
    handle port;
    sample_file(const std::wstring & folder, uint32_t mode) :
        file(CreateFileW((folder+L".llama-storage-calibration-"+unique_suffix()+L".tmp").c_str(),
                    GENERIC_READ|GENERIC_WRITE|DELETE,FILE_SHARE_READ,nullptr,CREATE_NEW,
                    FILE_ATTRIBUTE_NORMAL|FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN|FILE_FLAG_DELETE_ON_CLOSE|
                    (mode==LLAMA_STORAGE_UNBUFFERED?FILE_FLAG_NO_BUFFERING:0),nullptr)),
        port(file.value!=INVALID_HANDLE_VALUE && owned_location(file.value,folder)?CreateIoCompletionPort(file.value,nullptr,1,1):nullptr) {
        if(file.value!=INVALID_HANDLE_VALUE){
            alignas(8) FILE_IO_PRIORITY_HINT_INFO hint={};hint.PriorityHint=IoPriorityHintNormal;
            if(!SetFileInformationByHandle(file.value,FileIoPriorityHintInfo,&hint,sizeof(hint)))
                std::fprintf(stderr,"llama_storage: normal calibration I/O hint unavailable (Win32 %lu); retaining current scheduling\n",(unsigned long)GetLastError());
        }
    }
    bool valid() const { return file.value!=INVALID_HANDLE_VALUE && port.value && port.value!=INVALID_HANDLE_VALUE; }
};

bool memory_admit() {
    MEMORYSTATUSEX memory={};memory.dwLength=sizeof(memory);
    PROCESS_MEMORY_COUNTERS counters={};counters.cb=sizeof(counters);
    PERFORMANCE_INFORMATION commit={};commit.cb=sizeof(commit);
    return GlobalMemoryStatusEx(&memory) && GetProcessMemoryInfo(GetCurrentProcess(),&counters,sizeof(counters)) &&
        GetPerformanceInfo(&commit,sizeof(commit)) &&
        (read_limit_env("LLAMA_RAM_FLOOR_BYTES")==0 || (read_limit_env("LLAMA_RAM_FLOOR_BYTES")<=UINT64_MAX-workspace_limit && memory.ullAvailPhys>=read_limit_env("LLAMA_RAM_FLOOR_BYTES")+workspace_limit)) &&
        (read_limit_env("LLAMA_RAM_CEILING_BYTES")==0 || (read_limit_env("LLAMA_RAM_CEILING_BYTES")>=workspace_limit && counters.WorkingSetSize<=read_limit_env("LLAMA_RAM_CEILING_BYTES")-workspace_limit)) &&
        commit.CommitLimit>=commit.CommitTotal && (commit.CommitLimit-commit.CommitTotal)<=UINT64_MAX/(commit.PageSize?uint64_t(commit.PageSize):1ull) &&
        (commit.CommitLimit-commit.CommitTotal)*uint64_t(commit.PageSize)>=workspace_limit &&
        ((commit.CommitLimit-commit.CommitTotal)*uint64_t(commit.PageSize))-workspace_limit>=read_limit_env("LLAMA_COMMIT_FLOOR_BYTES");
}

llama_storage_status calibrate(const std::wstring & folder, llama_storage_profile & p,
        llama_storage_abort_callback cb, void * data) {
    const auto start=clock_type::now(),deadline=start+std::chrono::seconds(8);
    if(cb && cb(data)){copy_text(p.reason,"calibration cancelled before allocation");return LLAMA_STORAGE_CANCELLED;}
    if(!memory_admit()){copy_text(p.reason,"calibration admission refused: configured RAM limit or 32MiB commit reservation");return LLAMA_STORAGE_FALLBACK;}
    const uint64_t eff_disk_floor = read_limit_env("LLAMA_STORAGE_DISK_FLOOR_BYTES", disk_floor);
    const uint64_t sample_need = 2*write_sample_bytes+2*read_sample_bytes;
    if(eff_disk_floor>UINT64_MAX-sample_need || p.free_bytes<eff_disk_floor+sample_need){copy_text(p.reason,"calibration admission refused: disk reserve");return LLAMA_STORAGE_FALLBACK;}
    handle owned_lock(CreateFileW((folder+L".llama-storage-calibration.lock").c_str(),GENERIC_READ|GENERIC_WRITE|DELETE,
                0,nullptr,CREATE_NEW,FILE_FLAG_DELETE_ON_CLOSE|FILE_FLAG_OPEN_REPARSE_POINT,nullptr));
    if(owned_lock.value==INVALID_HANDLE_VALUE || !owned_location(owned_lock.value,folder)){
        copy_text(p.reason,"calibration namespace busy or unowned; safe fallback");return LLAMA_STORAGE_FALLBACK;
    }
    //16MiB backing plus bounded descriptors/pins fits the shared32MiB ticket.
    //4MiB/QD8 would consume all32MiB before overhead, so it is not admitted.
    aligned_memory buffer;constexpr size_t buffer_bytes=16*mib;
    buffer.value=VirtualAlloc(nullptr,buffer_bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
    if(!buffer.value){copy_text(p.reason,"calibration allocation failed");return LLAMA_STORAGE_FALLBACK;}
    p.workspace_bytes=workspace_limit;
    auto * bytes=static_cast<unsigned char*>(buffer.value);
    if(BCryptGenRandom(nullptr,bytes,ULONG(buffer_bytes),BCRYPT_USE_SYSTEM_PREFERRED_RNG)<0){copy_text(p.reason,"incompressible calibration initialization unavailable");return LLAMA_STORAGE_FALLBACK;}
    bool cancelled=false,deadline_hit=false;
    std::vector<llama_storage_tuning> write_candidates,read_candidates;write_candidates.reserve(30);read_candidates.reserve(18);
    for(uint32_t block:{1048576u,2097152u,4194304u,262144u,65536u}){
        for(uint32_t depth:{1u,4u,8u}){
            double direct_reference=0;
            for(uint32_t mode:{1u,0u}){
                cancelled=cb&&cb(data);deadline_hit=clock_type::now()>=deadline;
                if(cancelled || deadline_hit)break;
                if(block%p.alignment_bytes || uint64_t(block)*depth>buffer_bytes || !memory_admit())continue;
                const auto write_start=clock_type::now();sample_file write_file(folder,mode);if(!write_file.valid())continue;
                double wr=0,wl=0,rr=0,rl=0;
                if(!transfer(write_file.file.value,write_file.port.value,bytes,block,depth,true,write_sample_bytes,cb,data,deadline,wr,wl,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests))continue;
                const auto flush_start=clock_type::now();
                if(!FlushFileBuffers(write_file.file.value))continue;
                const double flush_ms=std::chrono::duration<double,std::milli>(clock_type::now()-flush_start).count();
                const double durable=double(write_sample_bytes)/std::chrono::duration<double>(clock_type::now()-write_start).count();
                write_candidates.push_back({mode,block,depth,0,durable,wl,wr,flush_ms});
                if(durable>p.write.bytes_per_second)p.write={mode,block,depth,0,durable,wl,wr,flush_ms};
                if(block>mib){++p.candidates_completed;
                    std::fprintf(stderr,"llama_storage_candidate: write_only=1 mode=%u block=%u qd=%u sample_bytes=%llu completed_write=%.0f durable_write=%.0f B/s flush_ms=%.3f\n",mode,block,depth,(unsigned long long)write_sample_bytes,wr,durable,flush_ms);continue;}
                // Seed a distinct never-buffered file, avoiding an immediate
                // buffered write/read hit. This alone does not prove a raw
                // media read; compare against the matching direct reference.
                sample_file read_file(folder,LLAMA_STORAGE_UNBUFFERED);if(!read_file.valid())continue;
                double ignored_rate=0,ignored_latency=0;
                if(!transfer(read_file.file.value,read_file.port.value,bytes,block,depth,true,read_sample_bytes,cb,data,deadline,ignored_rate,ignored_latency,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests) || !FlushFileBuffers(read_file.file.value))continue;
                if(mode==LLAMA_STORAGE_UNBUFFERED){
                    if(!transfer(read_file.file.value,read_file.port.value,bytes,block,depth,false,read_sample_bytes,cb,data,deadline,rr,rl,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests))continue;
                }else{
                    // Reopen the same owned, exclusively pinned file for a
                    // buffered first read. DuplicateHandle cannot change flags;
                    // use ReOpenFile and do not follow a pathname.
                    handle buffered(ReOpenFile(read_file.file.value,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                                FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN));
                    if(buffered.value==INVALID_HANDLE_VALUE)continue;
                    handle port(CreateIoCompletionPort(buffered.value,nullptr,1,1));
                    if(!transfer(buffered.value,port.value,bytes,block,depth,false,read_sample_bytes,cb,data,deadline,rr,rl,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests))continue;
                }
                ++p.candidates_completed;
                std::fprintf(stderr,"llama_storage_candidate: mode=%u block=%u qd=%u read=%.0f completed_write=%.0f durable_write=%.0f B/s sample_bytes=%llu flush_ms=%.3f\n",mode,block,depth,rr,wr,durable,(unsigned long long)write_sample_bytes,flush_ms);
                if(mode==LLAMA_STORAGE_UNBUFFERED){direct_reference=rr;p.unbuffered_read_reference_bps=std::max(p.unbuffered_read_reference_bps,rr);}
                else p.buffered_read_observed_bps=std::max(p.buffered_read_observed_bps,rr);
                const bool cache_sensitive=mode==LLAMA_STORAGE_BUFFERED && (direct_reference<=0 || rr>direct_reference*1.20);
                if(cache_sensitive)p.buffered_read_cache_sensitive=1;
                if(!cache_sensitive)read_candidates.push_back({mode,block,depth,0,rr,rl,rr,0});
                if(!cache_sensitive && rr>p.read.bytes_per_second)p.read={mode,block,depth,0,rr,rl,rr,0};
            }
            if(cancelled || deadline_hit)break;
        }
        if(cancelled || deadline_hit)break;
    }
    // Independent finalist lanes are bounded by the SAME deadline, memory
    // ticket, file pins and disk reserve. Read finalists preserve the top three
    // sweep candidates plus the best and largest block/depth endpoint per mode.
    // Median rates reject a single lucky race.
    auto refine=[&](const std::vector<llama_storage_tuning>& candidates,bool writing,llama_storage_tuning& selected){
        auto finalists=candidates;
        if (writing) {
            std::sort(finalists.begin(),finalists.end(),[](const llama_storage_tuning&a,const llama_storage_tuning&b){return a.bytes_per_second>b.bytes_per_second;});
            if(finalists.size()>3)finalists.resize(3);
        } else {
            finalists=llama_storage_calibration_policy::read_finalists(candidates);
        }
        std::vector<llama_storage_tuning> medians;medians.reserve(finalists.size());
        for(const auto&candidate:finalists){std::vector<llama_storage_tuning>trials;trials.reserve(3);
            for(unsigned repeat=0;repeat<3;++repeat){if(interrupted(cb,data,deadline) || !memory_admit())break;
                const auto trial_start=clock_type::now();sample_file file(folder,writing?candidate.mode:uint32_t(LLAMA_STORAGE_UNBUFFERED));if(!file.valid())break;
                double rate=0,latency=0,flush_ms=0,completed_rate=0;
                if(writing){
                    if(!transfer(file.file.value,file.port.value,bytes,candidate.block_bytes,candidate.queue_depth,true,write_sample_bytes,cb,data,deadline,rate,latency,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests))break;
                    completed_rate=rate;const auto flush=clock_type::now();if(!FlushFileBuffers(file.file.value))break;flush_ms=std::chrono::duration<double,std::milli>(clock_type::now()-flush).count();
                    rate=double(write_sample_bytes)/std::chrono::duration<double>(clock_type::now()-trial_start).count();
                }else{
                    double ignored=0,ignored_latency=0;
                    if(!transfer(file.file.value,file.port.value,bytes,candidate.block_bytes,candidate.queue_depth,true,read_sample_bytes,cb,data,deadline,ignored,ignored_latency,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests) || !FlushFileBuffers(file.file.value))break;
                    if(candidate.mode==LLAMA_STORAGE_UNBUFFERED){
                        if(!transfer(file.file.value,file.port.value,bytes,candidate.block_bytes,candidate.queue_depth,false,read_sample_bytes,cb,data,deadline,rate,latency,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests))break;
                    }else{
                        handle buffered(ReOpenFile(file.file.value,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,FILE_FLAG_OVERLAPPED|FILE_FLAG_SEQUENTIAL_SCAN));
                        if(buffered.value==INVALID_HANDLE_VALUE)break;handle port(CreateIoCompletionPort(buffered.value,nullptr,1,1));
                        if(!transfer(buffered.value,port.value,bytes,candidate.block_bytes,candidate.queue_depth,false,read_sample_bytes,cb,data,deadline,rate,latency,p.calibration_bytes,p.cancelled_inflight_requests,p.drained_inflight_requests))break;
                        double direct=0;for(const auto&reference:candidates)if(reference.mode==LLAMA_STORAGE_UNBUFFERED && reference.block_bytes==candidate.block_bytes && reference.queue_depth==candidate.queue_depth)direct=std::max(direct,reference.bytes_per_second);
                        p.buffered_read_observed_bps=std::max(p.buffered_read_observed_bps,rate);if(direct<=0 || rate>direct*1.20){p.buffered_read_cache_sensitive=1;break;}
                    }completed_rate=rate;
                }
                ++p.candidates_completed;trials.push_back({candidate.mode,candidate.block_bytes,candidate.queue_depth,0,rate,latency,completed_rate,flush_ms});
            }
            if(trials.size()==3){std::sort(trials.begin(),trials.end(),[](const llama_storage_tuning&a,const llama_storage_tuning&b){return a.bytes_per_second<b.bytes_per_second;});medians.push_back(trials[1]);
                std::fprintf(stderr,"llama_storage_finalist: direction=%s mode=%u block=%u qd=%u trials=3 median_Bps=%.0f\n",writing?"write":"read",candidate.mode,candidate.block_bytes,candidate.queue_depth,trials[1].bytes_per_second);}
        }
        if(medians.empty())return false;
        if (!writing) {
            const auto * read = llama_storage_calibration_policy::choose_read_median(medians);
            if (!read) return false;
            selected = *read;
            return true;
        }
        double best=0;for(const auto&t:medians)best=std::max(best,t.bytes_per_second);
        bool chosen=false;for(const auto&t:medians)if(t.bytes_per_second>=best*.97 && (!chosen || t.queue_depth>selected.queue_depth || (t.queue_depth==selected.queue_depth && t.block_bytes>selected.block_bytes))){selected=t;chosen=true;}
        return true;
    };
    const bool write_median=refine(write_candidates,true,p.write),read_median=refine(read_candidates,false,p.read);
    deadline_hit=clock_type::now()>=deadline;
    p.calibration_ms=std::chrono::duration<double,std::milli>(clock_type::now()-start).count();
    cancelled=cancelled||(cb&&cb(data));
    if(cancelled || !p.candidates_completed || !tuning_valid(p.read,p.alignment_bytes) ||
            !tuning_valid(p.write,p.alignment_bytes) || p.unbuffered_read_reference_bps<=0){
        p.read={};p.write={};p.read.block_bytes=p.write.block_bytes=uint32_t(mib);p.read.queue_depth=p.write.queue_depth=1;
        copy_text(p.reason,cancelled?"calibration cancelled; safe buffered fallback":"no usable direct-referenced read/write IOCP tuning; safe buffered fallback");
        return cancelled?LLAMA_STORAGE_CANCELLED:LLAMA_STORAGE_FALLBACK;
    }
    p.calibrated_unix_seconds=unix_seconds();
    copy_text(p.reason,deadline_hit || !write_median || !read_median?"partial8s sweep: fresh64MiB writes/32MiB reads; incomplete median finalists; cache-sensitive outliers excluded":"64MiB fresh writes/32MiB reads;3-trial median finalists;read 3% ties prefer unbuffered; buffered cache outliers excluded");
    return LLAMA_STORAGE_READY;
}
#endif
} // namespace

enum llama_storage_status llama_storage_profile_get(const char * directory, bool force,
        llama_storage_abort_callback cb, void * data, llama_storage_profile * out) try {
    if (!out) { return LLAMA_STORAGE_INVALID_ARGUMENT; }
    *out = conservative("storage calibration unavailable");
    if (!directory || !*directory) {
        out->status = LLAMA_STORAGE_INVALID_ARGUMENT;
        copy_text(out->reason, "cache directory is required"); return LLAMA_STORAGE_INVALID_ARGUMENT;
    }
#ifndef _WIN32
    (void) force; (void) cb; (void) data;
    copy_text(out->reason, "native calibration unsupported on this platform; buffered fallback");
    return LLAMA_STORAGE_FALLBACK;
#else
    std::wstring folder;std::string error;directory_pins pins;
    if(!facts(directory,*out,folder,error,pins,!force)){copy_text(out->reason,error);return LLAMA_STORAGE_FALLBACK;}
    const auto state=volume_entry(out->volume_id);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        auto & saved=*state;
        if(saved.profile.schema==0)load_latest(profile_path(folder,*out),folder,*out,saved.profile);
        if(!force && !saved.invalid && matches(saved.profile,*out) &&
                tuning_valid(saved.profile.read,out->alignment_bytes) && tuning_valid(saved.profile.write,out->alignment_bytes)){
            *out=saved.profile;out->status=LLAMA_STORAGE_CACHED;return LLAMA_STORAGE_CACHED;
        }
        if(saved.calibrating){copy_text(out->reason,"volume calibration already in progress; safe buffered fallback");return LLAMA_STORAGE_FALLBACK;}
        saved.calibrating=true;
    }
    // A single process-wide32MiB calibration ticket. Other cached volumes can
    // still be queried; no state mutex is held during callbacks or OS I/O.
    std::unique_lock<std::mutex> ticket(calibration_mutex,std::try_to_lock);
    auto memory_ticket=ticket.owns_lock()?llama_storage::shared_workspace().try_acquire(workspace_limit):llama_storage::workspace_ticket{};
    llama_storage_status status=LLAMA_STORAGE_FALLBACK;
    if(!ticket.owns_lock())copy_text(out->reason,"calibration workspace ticket busy; safe buffered fallback");
    else if(!memory_ticket)copy_text(out->reason,"shared192MiB storage workspace admission refused; safe buffered fallback");
    else{
        try{status=calibrate(folder,*out,cb,data);}catch(const std::exception&e){copy_text(out->reason,std::string("calibration failed: ")+e.what());}
        catch(...){copy_text(out->reason,"calibration callback or allocation failed");}
    }
    out->status=status;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        auto & saved=*state;saved.calibrating=false;
        if(status==LLAMA_STORAGE_READY){
            saved.profile=*out;saved.invalid=false;saved.drift[0]=saved.drift[1]=0;
            if(!persist(profile_path(folder,*out),folder,*out)){
                copy_text(out->reason,"measured profile usable in memory; atomic persistence refused or failed");
            }
            saved.profile=*out;
        }
    }
    std::fprintf(stderr,"llama_storage: status=%u volume=%s candidates=%u read=%.0f write=%.0f B/s: %s\n",
            out->status,out->volume_id,out->candidates_completed,out->read.bytes_per_second,out->write.bytes_per_second,out->reason);
    return status;
#endif
} catch (...) {
    if(out){*out={};out->schema=LLAMA_STORAGE_PROFILE_SCHEMA;out->status=LLAMA_STORAGE_FALLBACK;
        out->logical_sector_bytes=out->physical_sector_bytes=out->alignment_bytes=4096;
        out->read.block_bytes=out->write.block_bytes=uint32_t(mib);out->read.queue_depth=out->write.queue_depth=1;
        std::snprintf(out->reason,sizeof(out->reason),"storage profile lookup failed; safe fallback");}
    return LLAMA_STORAGE_FALLBACK;
}

enum llama_storage_status llama_storage_profile_invalidate(const char * directory) try {
    if (!directory || !*directory) { return LLAMA_STORAGE_INVALID_ARGUMENT; }
#ifdef _WIN32
    auto p = conservative(""); std::wstring folder; std::string error; directory_pins pins;
    { std::wstring lexical; std::string nerror; if (normalize_folder(directory, lexical, nerror)) { std::lock_guard<std::mutex> lock(facts_cache_mutex); facts_cache.erase(narrow(lexical.c_str())); } }
    if (!facts(directory, p, folder, error, pins, false)) { return LLAMA_STORAGE_FALLBACK; }
    const auto state=volume_entry(p.volume_id);std::lock_guard<std::mutex> lock(state->mutex);auto & saved=*state;
    if (saved.profile.schema == 0) { load_latest(profile_path(folder, p), folder, p, saved.profile); }
    saved.invalid = true; saved.profile.recalibration_pending = 2;
    if (saved.profile.schema != 0) { persist(profile_path(folder, p), folder, saved.profile); }
    return LLAMA_STORAGE_READY;
#else
    return LLAMA_STORAGE_FALLBACK;
#endif
} catch (...) { return LLAMA_STORAGE_FALLBACK; }

enum llama_storage_status llama_storage_report_transfer(const char * directory,
        llama_storage_direction direction, uint64_t bytes, double elapsed_ms, bool succeeded) try {
    if (!directory || !*directory || (direction != LLAMA_STORAGE_READ && direction != LLAMA_STORAGE_WRITE) ||
        !std::isfinite(elapsed_ms) || elapsed_ms <= 0) { return LLAMA_STORAGE_INVALID_ARGUMENT; }
#ifdef _WIN32
    auto p = conservative(""); std::wstring folder; std::string error; directory_pins pins;
    if (!facts(directory, p, folder, error, pins)) { return LLAMA_STORAGE_FALLBACK; }
    const auto state=volume_entry(p.volume_id);std::lock_guard<std::mutex> lock(state->mutex);auto & saved=*state;
    if (saved.profile.schema == 0 && !load_latest(profile_path(folder, p), folder, p, saved.profile)) { return LLAMA_STORAGE_FALLBACK; }
    auto & current = saved.profile;
    current.last_transfer_bytes = bytes; current.last_transfer_ms = elapsed_ms;
    current.last_transfer_direction = direction; current.last_transfer_succeeded = succeeded;
    const auto & tuning = direction == LLAMA_STORAGE_READ ? current.read : current.write;
    if (succeeded && bytes >= sample_bytes && tuning.bytes_per_second > 0) {
        const double rate = (double) bytes * 1000.0 / elapsed_ms;
        saved.drift[direction] = rate < tuning.bytes_per_second * 0.5 ? saved.drift[direction] + 1 : 0;
        if (saved.drift[direction] >= 3 && current.recalibration_pending==0) {
            if(current.recalibration_pending!=2)current.recalibration_pending = 1;
            copy_text(current.reason, "three observed transfers below half calibration rate; recalibration pending");
            persist(profile_path(folder, current), folder, current);
        }
    }
    return (llama_storage_status) current.status;
#else
    (void) bytes; (void) succeeded;
    return LLAMA_STORAGE_FALLBACK;
#endif
} catch (...) { return LLAMA_STORAGE_FALLBACK; }
