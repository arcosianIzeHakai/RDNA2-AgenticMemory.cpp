#include "server-archive-index-store.h"

#include "hash/hash.h"
#include "llama-storage-stream.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace server_archive_index_store {
namespace {

namespace fs = std::filesystem;
using json = server_memory_archive::json;

using query_clock = std::chrono::steady_clock;

uint64_t elapsed_microseconds(query_clock::time_point start) noexcept {
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(query_clock::now() - start).count();
    return elapsed > 0 ? static_cast<uint64_t>(elapsed) : 0;
}

uint64_t milliseconds_to_microseconds(double value) noexcept {
    if (!std::isfinite(value) || value <= 0.0) return 0;
    const double us = value * 1000.0;
    if (us >= static_cast<double>(std::numeric_limits<uint64_t>::max()))
        return std::numeric_limits<uint64_t>::max();
    return static_cast<uint64_t>(us + 0.5);
}

struct store_call_timer {
    query_telemetry & telemetry;
    query_clock::time_point started = query_clock::now();
    ~store_call_timer() { telemetry.store_call_us = elapsed_microseconds(started); }
};

struct stage_timer {
    uint64_t & result;
    query_clock::time_point started = query_clock::now();
    ~stage_timer() { result = elapsed_microseconds(started); }
};

constexpr size_t MAX_MANIFEST_BYTES = 32 * 1024;
constexpr const char * MANIFEST_SCHEMA = "archive-corpus-suffix-manifest-v2";
constexpr const char * POLICY_VERSION = "original-source-policy-v1";

bool hex(const std::string & value, size_t expected = 64) {
    return value.size() == expected && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

void append_u64(std::string & output, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) output.push_back(static_cast<char>(value >> (i * 8)));
}

void append_field(std::string & output, std::string_view value) {
    append_u64(output, static_cast<uint64_t>(value.size()));
    output.append(value.data(), value.size());
}

uint64_t unsigned_field(const json & object, const char * field) {
    if (!object.contains(field))
        throw std::runtime_error(std::string("archive index manifest field is missing: ") + field);
    const auto & value = object.at(field);
    if (!value.is_number_integer())
        throw std::runtime_error(std::string("archive index manifest field is not an integer: ") + field);
    // common_json intentionally has no unsigned-type predicate. Inspect the
    // canonical integer spelling before get<uint64_t>(), which would wrap a
    // negative signed value. Unsigned values above INT64_MAX remain exact.
    const std::string spelling = value.dump();
    if (spelling.empty() || spelling.front() == '-')
        throw std::runtime_error(std::string("archive index manifest field is negative: ") + field);
    return value.get<uint64_t>();
}

uint32_t uint32_field(const json & object, const char * field) {
    const uint64_t value = unsigned_field(object, field);
    if (value > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error(std::string("archive index manifest field exceeds uint32: ") + field);
    return static_cast<uint32_t>(value);
}

std::string string_field(const json & object, const char * field, size_t maximum = 256) {
    if (!object.contains(field))
        throw std::runtime_error(std::string("archive index manifest field is missing: ") + field);
    const auto & item = object.at(field);
    if (!item.is_string())
        throw std::runtime_error(std::string("archive index manifest field is not text: ") + field);
    const std::string value = item.get<std::string>();
    if (value.empty() || value.size() > maximum || value.find('\0') != std::string::npos)
        throw std::runtime_error(std::string("archive index manifest field exceeds its bound: ") + field);
    return value;
}

std::string root_hex(const llama_storage::digest32 & root) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string result(64, '0');
    for (size_t i = 0; i < root.size(); ++i) {
        result[i * 2] = digits[root[i] >> 4];
        result[i * 2 + 1] = digits[root[i] & 0xf];
    }
    return result;
}

void parse_hex_root(const std::string & value, llama_storage::digest32 & output) {
    if (!hex(value)) throw std::runtime_error("archive index manifest Merkle root is invalid");
    auto nibble = [](char c) -> unsigned char { return static_cast<unsigned char>(c <= '9' ? c - '0' : c - 'a' + 10); };
    for (size_t i = 0; i < output.size(); ++i)
        output[i] = static_cast<unsigned char>((nibble(value[2 * i]) << 4) | nibble(value[2 * i + 1]));
}

std::string new_file_id() {
    std::random_device random;
    std::array<unsigned char, 16> bytes{};
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<unsigned char>(random());
    static constexpr char digits[] = "0123456789abcdef";
    std::string id(32, '0');
    for (size_t i = 0; i < bytes.size(); ++i) {
        id[2 * i] = digits[bytes[i] >> 4];
        id[2 * i + 1] = digits[bytes[i] & 0xf];
    }
    return id;
}

fs::path owner_directory(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const std::string & owner_key) {
    if (!hex(owner_key)) throw std::invalid_argument("archive index owner key is invalid");
    const auto root = fs::absolute(archive.root()).lexically_normal();
    const std::string profile_hash = hash_sha256_hex(id.profile_id.data(), id.profile_id.size());
    return root / profile_hash / "corpus-index" / owner_key;
}


class pinned_directory_chain {
#if defined(_WIN32)
    struct handle { HANDLE value=INVALID_HANDLE_VALUE; ~handle(){if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);} };
    std::vector<std::unique_ptr<handle>> pins;
    static std::wstring final_name(HANDLE value){
        std::vector<wchar_t> b(32768);const DWORD n=GetFinalPathNameByHandleW(value,b.data(),DWORD(b.size()),FILE_NAME_NORMALIZED|VOLUME_NAME_GUID);
        if(!n||n>=b.size())throw std::runtime_error("archive index cannot resolve pinned directory identity");return std::wstring(b.data(),n);
    }
    static std::unique_ptr<handle> pin_one(const fs::path&p){
        auto h=std::make_unique<handle>();h->value=CreateFileW(p.c_str(),FILE_LIST_DIRECTORY|FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE,nullptr,
            OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        FILE_ATTRIBUTE_TAG_INFO tag={};
        if(h->value==INVALID_HANDLE_VALUE||!GetFileInformationByHandleEx(h->value,FileAttributeTagInfo,&tag,sizeof(tag))||
            !(tag.FileAttributes&FILE_ATTRIBUTE_DIRECTORY)||(tag.FileAttributes&FILE_ATTRIBUTE_REPARSE_POINT))
            throw std::runtime_error("archive index directory component is missing, non-directory, or a reparse point");
        return h;
    }
    void pin_path(const fs::path&input,bool create){
        const fs::path absolute=fs::absolute(input).lexically_normal();fs::path current=absolute.root_path();
        if(current.empty())throw std::runtime_error("archive index directory must be absolute");
        pins.clear();pins.push_back(pin_one(current));std::wstring parent_final=final_name(pins.back()->value);
        for(const auto&component:absolute.relative_path()){
            current/=component;
            if(create){std::error_code ec;const bool exists=fs::exists(current,ec);if(ec)throw std::runtime_error("archive index directory inspection failed");
                if(!exists&&!CreateDirectoryW(current.c_str(),nullptr)&&GetLastError()!=ERROR_ALREADY_EXISTS)
                    throw std::runtime_error("archive index directory component could not be created");}
            auto child=pin_one(current);std::wstring expected=parent_final;
            if(!expected.empty()&&expected.back()!=L'\\')expected.push_back(L'\\');expected+=component.native();
            const auto actual=final_name(child->value);
            if(CompareStringOrdinal(expected.c_str(),-1,actual.c_str(),-1,TRUE)!=CSTR_EQUAL)
                throw std::runtime_error("archive index directory escaped or changed identity");
            parent_final=actual;pins.push_back(std::move(child));
        }
    }
#endif
public:
    void create_and_pin(const fs::path&input){
#if defined(_WIN32)
        pin_path(input,true);
#else
        const fs::path absolute=fs::absolute(input).lexically_normal();fs::path current=absolute.root_path();
        for(const auto&component:absolute.relative_path()){current/=component;std::error_code ec;auto st=fs::symlink_status(current,ec);
            if(ec==std::errc::no_such_file_or_directory||st.type()==fs::file_type::not_found){ec.clear();if(!fs::create_directory(current,ec)&&ec)throw std::runtime_error("archive index directory create failed");}
            else if(ec||fs::is_symlink(st)||!fs::is_directory(st))throw std::runtime_error("archive index directory is unsafe");}
#endif
    }
    void open_and_pin_existing(const fs::path&input){
#if defined(_WIN32)
        pin_path(input,false);
#else
        const fs::path absolute=fs::absolute(input).lexically_normal();fs::path current=absolute.root_path();
        for(const auto&component:absolute.relative_path()){current/=component;std::error_code ec;auto st=fs::symlink_status(current,ec);
            if(ec||fs::is_symlink(st)||!fs::is_directory(st))throw std::runtime_error("archive index directory is missing or unsafe");}
#endif
    }
#if defined(_WIN32)
    std::wstring final_path()const{
        if(pins.empty())throw std::runtime_error("archive index directory chain is not pinned");
        auto value=final_name(pins.back()->value);if(value.empty()||value.back()!=L'\\')value.push_back(L'\\');return value;
    }
#endif
};

class immutable_file_pin {
    fs::path path_;
#if defined(_WIN32)
    HANDLE value=INVALID_HANDLE_VALUE;
#else
    int value_ = -1;
#endif
public:
    immutable_file_pin(const fs::path&path,const pinned_directory_chain&parent) : path_(path) {
#if defined(_WIN32)
        struct pending_file_handle {
            HANDLE value=INVALID_HANDLE_VALUE;
            ~pending_file_handle(){if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);}
        } opened{CreateFileW(path.c_str(),GENERIC_READ|FILE_READ_ATTRIBUTES,FILE_SHARE_READ,nullptr,
                OPEN_EXISTING,FILE_FLAG_OPEN_REPARSE_POINT,nullptr)};
        FILE_ATTRIBUTE_TAG_INFO tag={};std::vector<wchar_t>b(32768);
        const DWORD n=opened.value==INVALID_HANDLE_VALUE?0:GetFinalPathNameByHandleW(opened.value,b.data(),DWORD(b.size()),FILE_NAME_NORMALIZED|VOLUME_NAME_GUID);
        if(opened.value==INVALID_HANDLE_VALUE||!GetFileInformationByHandleEx(opened.value,FileAttributeTagInfo,&tag,sizeof(tag))||
            (tag.FileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT))||!n||n>=b.size())
            throw std::runtime_error("archive index immutable generation is missing, nonregular, or a reparse point");
        const std::wstring actual(b.data(),n),prefix=parent.final_path();
        if(actual.size()<=prefix.size()||CompareStringOrdinal(actual.data(),int(prefix.size()),prefix.data(),int(prefix.size()),TRUE)!=CSTR_EQUAL||
            actual.find(L'\\',prefix.size())!=std::wstring::npos)
            throw std::runtime_error("archive index immutable generation escaped its pinned owner directory");
        value=opened.value;opened.value=INVALID_HANDLE_VALUE;
#else
        value_ = ::open(path.c_str(), O_RDONLY
#ifdef O_NOFOLLOW
            | O_NOFOLLOW
#endif
        );
        struct stat st{};
        if (value_ < 0 || ::fstat(value_, &st) != 0 || !S_ISREG(st.st_mode)) {
            if (value_ >= 0) { ::close(value_); value_ = -1; }
            throw std::runtime_error("archive index immutable generation is missing or unsafe");
        }
        (void)parent;
#endif
    }
    ~immutable_file_pin(){
#if defined(_WIN32)
        if(value!=INVALID_HANDLE_VALUE)CloseHandle(value);
#else
        if (value_ >= 0) ::close(value_);
#endif
    }
    server_memory_archive::source_index_file_identity identity() const {
        server_memory_archive::source_index_file_identity result;
#if defined(_WIN32)
        BY_HANDLE_FILE_INFORMATION info{};
        if (value == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(value, &info))
            throw std::runtime_error("archive index cannot query immutable file identity");
        auto hex64 = [](uint64_t v) { static constexpr char digits[] = "0123456789abcdef"; std::string s(16,'0');
            for (int i=15;i>=0;--i) { s[size_t(i)]=digits[v&15]; v>>=4; } return s; };
        const uint64_t file = (uint64_t(info.nFileIndexHigh) << 32) | info.nFileIndexLow;
        result.volume_id = hex64(info.dwVolumeSerialNumber);
        result.file_id = hex64(file);
#else
        struct stat st{};
        if (value_ < 0 || ::fstat(value_, &st) != 0) throw std::runtime_error("archive index cannot query immutable file identity");
        result.volume_id = std::to_string(static_cast<uint64_t>(st.st_dev));
        result.file_id = std::to_string(static_cast<uint64_t>(st.st_ino));
#endif
        return result;
    }
};

enum class exact_remove_result { removed, missing, mismatch, unavailable };

exact_remove_result remove_exact_file(const fs::path & path, const pinned_directory_chain & parent,
                                      const server_memory_archive::source_index_file_identity & expected) {
#if defined(_WIN32)
    HANDLE file = CreateFileW(path.c_str(), DELETE | FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        const DWORD error = GetLastError();
        return (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND)
            ? exact_remove_result::missing : exact_remove_result::unavailable;
    }
    struct close_file { HANDLE h; ~close_file(){ if(h != INVALID_HANDLE_VALUE) CloseHandle(h); } } close{file};
    FILE_ATTRIBUTE_TAG_INFO tag{};
    std::vector<wchar_t> buffer(32768);
    const DWORD length = GetFinalPathNameByHandleW(file, buffer.data(), DWORD(buffer.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_GUID);
    if (!GetFileInformationByHandleEx(file, FileAttributeTagInfo, &tag, sizeof(tag)) ||
        (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) || !length || length >= buffer.size())
        return exact_remove_result::mismatch;
    const std::wstring actual(buffer.data(), length), prefix = parent.final_path();
    if (actual.size() <= prefix.size() || CompareStringOrdinal(actual.data(), int(prefix.size()), prefix.data(), int(prefix.size()), TRUE) != CSTR_EQUAL ||
        actual.find(L'\\', prefix.size()) != std::wstring::npos) return exact_remove_result::mismatch;
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(file, &info)) return exact_remove_result::unavailable;
    auto hex64 = [](uint64_t v) { static constexpr char digits[] = "0123456789abcdef"; std::string s(16,'0');
        for (int i=15;i>=0;--i) { s[size_t(i)]=digits[v&15]; v>>=4; } return s; };
    const uint64_t file_index = (uint64_t(info.nFileIndexHigh) << 32) | info.nFileIndexLow;
    if (hex64(info.dwVolumeSerialNumber) != expected.volume_id || hex64(file_index) != expected.file_id)
        return exact_remove_result::mismatch;
    FILE_DISPOSITION_INFO disposition{ TRUE };
    if (!SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition)))
        return exact_remove_result::unavailable;
    return exact_remove_result::removed;
#else
    (void) path; (void) parent; (void) expected;
    return exact_remove_result::unavailable;
#endif
}

// Keeps the authenticated descriptor and filesystem pins resident, while
// opening the stream reader only for a query that misses the disk index's
// decoded-page cache. The query boundary releases the shared-workspace ring.
class lazy_verified_reader final : public llama_storage::verified_reader {
    fs::path path_;
    llama_storage::stream_result expected_;
    llama_storage::stream_options options_;
    mutable std::mutex mutex_;
    mutable std::unique_ptr<llama_storage::stream_reader> active_;
    mutable bool query_session_ = false;
    std::unique_ptr<llama_storage::stream_reader> open_reader() const {
        return llama_storage::stream_reader::open(path_.u8string(), expected_, options_);
    }
    template<class F> auto with_reader(F && f) const -> decltype(f(std::declval<llama_storage::stream_reader &>())) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (query_session_) { if (!active_) active_ = open_reader(); return f(*active_); }
        auto reader = open_reader(); return f(*reader);
    }
public:
    lazy_verified_reader(fs::path path, llama_storage::stream_result expected, llama_storage::stream_options options)
        : path_(std::move(path)), expected_(std::move(expected)), options_(std::move(options)) {
        options_.reuse_ring_buffers = false; options_.abort = nullptr; options_.abort_data = nullptr;
    }
    void begin_query() { std::lock_guard<std::mutex> lock(mutex_); if (query_session_) throw std::logic_error("archive index query session already active"); query_session_ = true; }
    void end_query() noexcept { std::lock_guard<std::mutex> lock(mutex_); active_.reset(); query_session_ = false; }
    uint64_t logical_size() const noexcept override { return expected_.logical_bytes; }
    llama_storage::stream_result descriptor() const override { return expected_; }
    llama_storage::stream_provenance provenance() const noexcept override { return llama_storage::stream_provenance::expected_root; }
    void read_at(uint64_t o, void * d, size_t n) override { with_reader([&](auto & r) { r.read_at(o,d,n); }); }
    void visit_verified(uint64_t o,uint64_t n,const verified_consumer & c) override { with_reader([&](auto & r) { r.visit_verified(o,n,c); }); }
    void visit_verified_sequential(uint64_t o,uint64_t n,uint64_t b,uint64_t e,const verified_consumer & c) override { with_reader([&](auto & r) { r.visit_verified_sequential(o,n,b,e,c); }); }
    void prefetch_view_begin(uint64_t b,uint64_t e) override { with_reader([&](auto & r) { r.prefetch_view_begin(b,e); }); }
    llama_storage::stream_metrics verify_all() override { return with_reader([](auto & r) { return r.verify_all(); }); }
    llama_storage::stream_metrics diagnostic_raw_read() override { return with_reader([](auto & r) { return r.diagnostic_raw_read(); }); }
    llama_storage::stream_metrics metrics() const override { std::lock_guard<std::mutex> lock(mutex_); return active_ ? active_->metrics() : expected_.metrics; }
    bool pin_staging(llama_storage::staging_register_callback a,llama_storage::staging_unregister_callback b) override { return with_reader([&](auto & r) { return r.pin_staging(a,b); }); }
    void cancel_and_drain() noexcept override { std::lock_guard<std::mutex> lock(mutex_); if(active_) active_->cancel_and_drain(); active_.reset(); query_session_=false; }
};

class reader_query_scope {
    std::shared_ptr<lazy_verified_reader> reader_;
public:
    explicit reader_query_scope(std::shared_ptr<lazy_verified_reader> reader) : reader_(std::move(reader)) {
        reader_->begin_query();
    }
    ~reader_query_scope() { if (reader_) reader_->end_query(); }
    reader_query_scope(const reader_query_scope &) = delete;
    reader_query_scope & operator=(const reader_query_scope &) = delete;
};

uint64_t maximum_logical_for_physical_budget(uint64_t physical_budget,const llama_storage::stream_options & options){
    uint64_t low=0,high=std::min(physical_budget,llama_storage::maximum_file_offset);
    while(low<high){const uint64_t mid=low+(high-low+1)/2;
        bool fits=false;
        try { fits=llama_storage::stream_physical_size_bound(mid,options)<=physical_budget; }
        catch (...) { fits=false; }
        if(fits)low=mid;else high=mid-1;}
    return low;
}
fs::path index_path(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const std::string & owner_key, const std::string & file_id) {
    if (!hex(file_id, 32)) throw std::runtime_error("archive index manifest file ID is invalid");
    return owner_directory(archive, id, owner_key) / (file_id + ".sdeflate");
}

json descriptor_json(const server_disk_suffix_index::descriptor & descriptor) {
    return json{{"scope_sha256", descriptor.scope_sha256}, {"n_vocab", descriptor.n_vocab},
        {"source_count", descriptor.source_count}, {"token_count", descriptor.token_count},
        {"state_count", descriptor.state_count}, {"transition_slots", descriptor.transition_slots},
        {"logical_bytes", descriptor.logical_bytes}};
}

json stream_json(const llama_storage::stream_result & descriptor) {
    return json{{"format_version", descriptor.format_version}, {"integrity_algorithm", descriptor.integrity_algorithm},
        {"alignment_bytes", descriptor.alignment_bytes}, {"logical_bytes", descriptor.logical_bytes},
        {"physical_bytes", descriptor.physical_bytes}, {"chunk_bytes", descriptor.chunk_bytes},
        {"leaf_count", descriptor.leaf_count}, {"root_sha256", root_hex(descriptor.root)}};
}

json counts_json(const server_archive_corpus_index::policy_counts & counts) {
    return json{{"scanned_sources", counts.scanned_sources}, {"indexed_sources", counts.indexed_sources},
        {"excluded_derived_sources", counts.excluded_derived_sources}, {"indexed_tokens", counts.indexed_tokens},
        {"indexed_partial_or_failed_sources", counts.indexed_partial_or_failed_sources},
        {"indexed_successful_tool_sources", counts.indexed_successful_tool_sources}};
}

json make_manifest(const std::string & owner_key, const std::string & file_id,
        const server_archive_corpus_index::draft_scope & scope, uint32_t n_vocab,
        const server_archive_corpus_index::result & build,
        const llama_storage::stream_result & stream) {
    json manifest = json::object();
    manifest["schema"] = MANIFEST_SCHEMA;
    manifest["owner_key_sha256"] = owner_key;
    manifest["file_id"] = file_id;
    manifest["catalog_sha256"] = build.catalog_sha256;
    manifest["content_ledger_sha256"] = build.content_ledger_sha256;
    manifest["snapshot_identity"] = build.snapshot_identity;
    manifest["model_fingerprint"] = scope.model_fingerprint;
    manifest["tokenizer_fingerprint"] = scope.tokenizer_fingerprint;
    manifest["prefix_fingerprint"] = scope.prefix_fingerprint;
    manifest["n_vocab"] = n_vocab;
    manifest["policy_version"] = POLICY_VERSION;
    manifest["tokenization_version"] = std::string(server_archive_corpus_index::tokenization_version());
    manifest["max_text_chunk_bytes"] = 4096;
    manifest["scope_sha256"] = build.scope_sha256;
    manifest["counts"] = counts_json(build.counts);
    manifest["index_descriptor"] = descriptor_json(build.descriptor);
    manifest["stream_descriptor"] = stream_json(stream);
    return manifest;
}

server_disk_suffix_index::descriptor parse_index_descriptor(const json & value) {
    if (!value.is_object() || value.size() != 7) throw std::runtime_error("archive index descriptor shape is invalid");
    server_disk_suffix_index::descriptor out;
    out.scope_sha256 = string_field(value, "scope_sha256", 64);
    out.n_vocab = uint32_field(value, "n_vocab");
    out.source_count = unsigned_field(value, "source_count");
    out.token_count = unsigned_field(value, "token_count");
    out.state_count = unsigned_field(value, "state_count");
    out.transition_slots = unsigned_field(value, "transition_slots");
    out.logical_bytes = unsigned_field(value, "logical_bytes");
    if (!hex(out.scope_sha256) || !out.n_vocab || out.n_vocab > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
            !out.state_count || out.logical_bytes < 256)
        throw std::runtime_error("archive suffix-index descriptor values are invalid");
    return out;
}

llama_storage::stream_result parse_stream_descriptor(const json & value) {
    if (!value.is_object() || value.size() != 8) throw std::runtime_error("archive stream descriptor shape is invalid");
    llama_storage::stream_result out;
    out.format_version = uint32_field(value, "format_version");
    out.integrity_algorithm = uint32_field(value, "integrity_algorithm");
    out.alignment_bytes = uint32_field(value, "alignment_bytes");
    out.logical_bytes = unsigned_field(value, "logical_bytes");
    out.physical_bytes = unsigned_field(value, "physical_bytes");
    out.chunk_bytes = unsigned_field(value, "chunk_bytes");
    out.leaf_count = unsigned_field(value, "leaf_count");
    parse_hex_root(string_field(value, "root_sha256", 64), out.root);
    if (out.format_version != 1 || out.integrity_algorithm != 1 || !out.logical_bytes || !out.physical_bytes ||
            !out.chunk_bytes || !out.leaf_count || out.physical_bytes < out.logical_bytes)
        throw std::runtime_error("archive Merkle stream descriptor values are invalid");
    return out;
}

server_archive_corpus_index::policy_counts parse_counts(const json & value) {
    if (!value.is_object() || value.size() != 6) throw std::runtime_error("archive corpus counts shape is invalid");
    server_archive_corpus_index::policy_counts out;
    out.scanned_sources = unsigned_field(value, "scanned_sources");
    out.indexed_sources = unsigned_field(value, "indexed_sources");
    out.excluded_derived_sources = unsigned_field(value, "excluded_derived_sources");
    out.indexed_tokens = unsigned_field(value, "indexed_tokens");
    out.indexed_partial_or_failed_sources = unsigned_field(value, "indexed_partial_or_failed_sources");
    out.indexed_successful_tool_sources = unsigned_field(value, "indexed_successful_tool_sources");
    if (out.indexed_sources > out.scanned_sources ||
            out.excluded_derived_sources != out.scanned_sources - out.indexed_sources ||
            out.indexed_partial_or_failed_sources > out.indexed_sources ||
            out.indexed_successful_tool_sources > out.indexed_sources)
        throw std::runtime_error("archive corpus policy counts are inconsistent");
    return out;
}

published_generation parse_manifest(const std::string & payload,
        const server_memory_archive::identity & id, const std::string & branch_id,
        const std::string & owner_key, const server_archive_corpus_index::draft_scope & scope,
        uint32_t n_vocab) {
    if (id.profile_id.empty() || id.conversation_id.empty() || branch_id.empty())
        throw std::invalid_argument("archive index manifest profile, chat and branch are required");
    if (payload.empty() || payload.size() > MAX_MANIFEST_BYTES)
        throw std::runtime_error("archive index manifest exceeds its raw metadata bound");
    const json manifest = json::parse(payload);
    if (!manifest.is_object() || manifest.size() != 17 ||
            string_field(manifest, "schema", 64) != MANIFEST_SCHEMA ||
            string_field(manifest, "owner_key_sha256", 64) != owner_key ||
            string_field(manifest, "model_fingerprint", 64) != scope.model_fingerprint ||
            string_field(manifest, "tokenizer_fingerprint", 64) != scope.tokenizer_fingerprint ||
            string_field(manifest, "prefix_fingerprint", 64) != scope.prefix_fingerprint ||
            string_field(manifest, "policy_version", 64) != POLICY_VERSION ||
            string_field(manifest, "tokenization_version", 128) != server_archive_corpus_index::tokenization_version() ||
            unsigned_field(manifest, "n_vocab") != n_vocab ||
            unsigned_field(manifest, "max_text_chunk_bytes") != 4096)
        throw std::runtime_error("archive index manifest owner or format fields do not match the requested configuration");

    published_generation out;
    out.file_id = string_field(manifest, "file_id", 32);
    if (!hex(out.file_id, 32)) throw std::runtime_error("archive index manifest file ID is malformed");
    out.owner_key_sha256 = owner_key;
    out.catalog_sha256 = string_field(manifest, "catalog_sha256", 64);
    out.content_ledger_sha256 = string_field(manifest, "content_ledger_sha256", 64);
    out.snapshot_identity = string_field(manifest, "snapshot_identity", 64);
    if (!hex(out.catalog_sha256) || !hex(out.content_ledger_sha256) || !hex(out.snapshot_identity))
        throw std::runtime_error("archive index manifest catalog or snapshot digest is malformed");
    out.scope = scope;
    out.n_vocab = n_vocab;
    out.index_descriptor = parse_index_descriptor(manifest.at("index_descriptor"));
    out.file_descriptor = parse_stream_descriptor(manifest.at("stream_descriptor"));
    out.counts = parse_counts(manifest.at("counts"));
    const std::string expected_scope = server_archive_corpus_index::make_scope_sha256(
            scope, out.snapshot_identity, n_vocab, 4096);
    if (string_field(manifest, "scope_sha256", 64) != expected_scope ||
            out.index_descriptor.scope_sha256 != expected_scope || out.index_descriptor.n_vocab != n_vocab ||
            out.index_descriptor.source_count != out.counts.indexed_sources ||
            out.index_descriptor.token_count != out.counts.indexed_tokens ||
            out.index_descriptor.logical_bytes != out.file_descriptor.logical_bytes)
        throw std::runtime_error("archive index manifest scope, descriptor and counts disagree");
    return out;
}

bool cancelled_now(const server_memory_archive::archive_cancel_fn & cancelled) {
    return cancelled && cancelled();
}

bool eligible_current_source(const server_memory_archive::source_metadata & row) {
    if (row.role == "runtime" || row.role == "memory" || row.kind == "compaction_summary") return false;
    if (row.kind == "source_document" || row.kind == "document_source" || row.kind == "code_file") return true;
    const bool known_role = row.role == "system" || row.role == "developer" || row.role == "dev" ||
            row.role == "user" || row.role == "assistant" || row.role == "tool" || row.role == "function";
    if (!known_role) return false;
    if (row.kind == "message") return true;
    return row.role == "assistant" &&
            (row.kind == "assistant_output" || row.kind == "runtime_model_output_v1");
}

bool draft_transient(const published_generation & meta, uint64_t resident_budget,
        const std::string & cache_root, const llama_tokens & prompt, size_t max_tokens,
        server_disk_suffix_index::match & candidate, std::string & error,
        query_telemetry & telemetry) {
    llama_storage::stream_options options;
    options.cache_root = cache_root;
    options.logical_bytes = meta.file_descriptor.logical_bytes;
    options.maximum_logical_bytes = meta.file_descriptor.logical_bytes;
    options.reuse_ring_buffers = false;
    auto reader = std::make_shared<lazy_verified_reader>(meta.immutable_file,
            meta.file_descriptor, options);
    reader_query_scope release(reader);
    std::unique_ptr<server_disk_suffix_index::index> index;
    const auto open_started = query_clock::now();
    try {
        index = server_disk_suffix_index::index::open(reader,
                meta.index_descriptor.scope_sha256, meta.n_vocab, resident_budget, error);
    } catch (...) {
        telemetry.index_open_us = elapsed_microseconds(open_started);
        const auto stream = reader->metrics();
        telemetry.stream_read_at_calls = stream.read_at_calls;
        telemetry.stream_read_bytes = stream.read_bytes;
        telemetry.stream_io_requests = stream.io_requests;
        telemetry.stream_read_io_us = milliseconds_to_microseconds(stream.read_io_ms);
        telemetry.stream_verify_us = milliseconds_to_microseconds(stream.verify_ms);
        throw;
    }
    telemetry.index_open_us = elapsed_microseconds(open_started);
    if (!index) {
        if (error.empty()) error = "verified archive suffix index could not be opened";
        const auto stream = reader->metrics();
        telemetry.stream_read_at_calls = stream.read_at_calls;
        telemetry.stream_read_bytes = stream.read_bytes;
        telemetry.stream_io_requests = stream.io_requests;
        telemetry.stream_read_io_us = milliseconds_to_microseconds(stream.read_io_ms);
        telemetry.stream_verify_us = milliseconds_to_microseconds(stream.verify_ms);
        return false;
    }
    const auto capture = [&] {
        telemetry.dsi_reader_read_calls = index->reader_read_calls();
        telemetry.dsi_cache_hits = index->cache_hits();
        telemetry.dsi_cache_misses = index->cache_misses();
        telemetry.dsi_page_cache_bytes = index->reader_cache_bytes();
        telemetry.dsi_resident_budget_bytes = index->resident_budget_bytes();
        const auto stream = reader->metrics();
        telemetry.stream_read_at_calls = stream.read_at_calls;
        telemetry.stream_read_bytes = stream.read_bytes;
        telemetry.stream_io_requests = stream.io_requests;
        telemetry.stream_read_io_us = milliseconds_to_microseconds(stream.read_io_ms);
        telemetry.stream_verify_us = milliseconds_to_microseconds(stream.verify_ms);
    };
    if (index->source_count() != meta.index_descriptor.source_count ||
            index->token_count() != meta.index_descriptor.token_count ||
            index->state_count() != meta.index_descriptor.state_count ||
            index->transition_slots() != meta.index_descriptor.transition_slots) {
        capture();
        throw std::runtime_error("verified archive suffix index header disagrees with its manifest");
    }
    const auto draft_started = query_clock::now();
    try {
        const bool found = index->draft(prompt, max_tokens, candidate, error);
        telemetry.dsi_draft_us = elapsed_microseconds(draft_started);
        capture();
        return found;
    } catch (...) {
        telemetry.dsi_draft_us = elapsed_microseconds(draft_started);
        capture();
        throw;
    }
}

} // namespace

struct opened_generation::impl {
    published_generation metadata;
    uint64_t resident_budget_bytes = 0;
    std::unique_ptr<pinned_directory_chain> directory_pin;
    server_memory_archive::source_index_lease lease;
    std::unique_ptr<immutable_file_pin> file_pin;
    std::mutex query_mutex;
};

opened_generation::opened_generation() = default;
opened_generation::opened_generation(std::unique_ptr<impl> state) : pimpl(std::move(state)) {}
opened_generation::~opened_generation() = default;
opened_generation::opened_generation(opened_generation &&) noexcept = default;
opened_generation & opened_generation::operator=(opened_generation &&) noexcept = default;

const published_generation & opened_generation::metadata() const noexcept {
    static const published_generation empty;
    return pimpl ? pimpl->metadata : empty;
}

opened_generation::operator bool() const noexcept {
    return pimpl && pimpl->directory_pin && pimpl->file_pin && pimpl->lease && pimpl->resident_budget_bytes != 0;
}

std::string owner_key_sha256(const server_memory_archive::identity & id,
        const std::string & branch_id, const server_archive_corpus_index::draft_scope & scope,
        uint32_t n_vocab) {
    if (id.profile_id.empty() || id.conversation_id.empty() || branch_id.empty() ||
            !hex(scope.model_fingerprint) || !hex(scope.tokenizer_fingerprint) || !hex(scope.prefix_fingerprint) ||
            !n_vocab || n_vocab > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("archive index owner identity is invalid");
    std::string canonical;
    append_field(canonical, "archive-index-owner-v1");
    append_field(canonical, id.profile_id);
    append_field(canonical, id.conversation_id);
    append_field(canonical, branch_id);
    append_field(canonical, scope.model_fingerprint);
    append_field(canonical, scope.tokenizer_fingerprint);
    append_field(canonical, scope.prefix_fingerprint);
    append_field(canonical, POLICY_VERSION);
    append_field(canonical, server_archive_corpus_index::tokenization_version());
    append_u64(canonical, n_vocab);
    return hash_sha256_hex(canonical.data(), canonical.size());
}

publish_result build_and_publish(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const std::string & branch_id,
        const server_archive_corpus_index::draft_scope & scope, uint32_t n_vocab,
        const server_archive_corpus_index::bounded_tokenizer & tokenize,
        const server_memory_archive::archive_cancel_fn & cancelled,
        const server_archive_corpus_index::limits & bounds) {
    publish_result out;
    std::unique_ptr<llama_storage::stream_writer> writer;
    try {
        const std::string owner_key = owner_key_sha256(id, branch_id, scope, n_vocab);
        uint64_t admission_bytes = 0;
        std::string admission_error;
        if (!archive.source_index_admission_remaining(id, admission_bytes, admission_error))
            throw std::runtime_error("archive index quota/free-space admission failed: " + admission_error);
        constexpr uint64_t publication_reserve = MAX_MANIFEST_BYTES + 64 * 1024; // bounded manifest plus SQLite page/WAL headroom
        if (admission_bytes <= publication_reserve) throw std::runtime_error("archive index quota/free-space admission leaves no room for the manifest transaction");
        const uint64_t artifact_budget = admission_bytes - publication_reserve;
        const uint64_t scratch_budget = artifact_budget / 2;
        const uint64_t stream_budget = artifact_budget - scratch_budget;
        if (scratch_budget < 4096 || stream_budget < 4096)
            throw std::runtime_error("archive index has insufficient admitted quota/free space for scratch and immutable stream");
        server_archive_corpus_index::limits admitted_bounds = bounds;
        admitted_bounds.disk_budget_bytes = std::min(bounds.disk_budget_bytes, scratch_budget);
        admitted_bounds.discard_scratch_after_build = true;

        const fs::path root = fs::absolute(archive.root()).lexically_normal();
        llama_storage::stream_options options;
        options.cache_root = root.u8string();
        options.reserve_disk_bytes = archive.reserve_bytes();
        options.maximum_logical_bytes = maximum_logical_for_physical_budget(stream_budget, options);
        if (options.maximum_logical_bytes < 4096)
            throw std::runtime_error("archive index has no admitted room for an immutable stream");

        const fs::path owner_dir = owner_directory(archive, id, owner_key);
        pinned_directory_chain directory_pins;
        directory_pins.create_and_pin(owner_dir);
        const auto random_file = [&]() {
            for (unsigned attempt = 0; attempt < 16; ++attempt) {
                const std::string file_id = new_file_id();
                const fs::path staging = owner_dir / (file_id + ".tmp");
                const fs::path final = owner_dir / (file_id + ".sdeflate");
                const fs::path scratch = owner_dir / (file_id + ".scratch");
                if (fs::exists(staging) || fs::exists(final) || fs::exists(scratch)) continue;
                return std::array<std::string, 3>{file_id, staging.u8string(), scratch.u8string()};
            }
            throw std::runtime_error("could not reserve a fresh archive index generation name");
        };
        const auto paths = random_file();
        const std::string file_id = paths[0];
        const fs::path staging = fs::u8path(paths[1]);
        const fs::path scratch = fs::u8path(paths[2]);
        const fs::path final = owner_dir / (file_id + ".sdeflate");
        out.generation.file_id = file_id;
        out.generation.owner_key_sha256 = owner_key;
        out.generation.immutable_file = final;
        if (!archive.begin_source_index_build(id, branch_id, owner_key, file_id, admission_error))
            throw std::runtime_error("archive index build intent could not be recorded: " + admission_error);
        writer = llama_storage::stream_writer::create(staging.u8string(), options);

        auto built = server_archive_corpus_index::build(archive, id, branch_id, scope, n_vocab,
                scratch, *writer, tokenize, cancelled, admitted_bounds);
        out.scratch_path = built.scratch_discarded ? fs::path{} : built.scratch_path;
        if (!built.ok) throw std::runtime_error("archive corpus build failed: " + built.error);
        const uint64_t scratch_bytes = built.scratch_discarded ? 0 : built.scratch_file_bytes;
        if (scratch_bytes > scratch_budget)
            throw std::runtime_error("archive index scratch exceeded its admitted profile-tree quota");
        if (!built.publication_scan || built.publication_scan->snapshot_identity() != built.snapshot_identity)
            throw std::runtime_error("archive corpus build returned no valid publication scan capability");
        if (cancelled_now(cancelled)) throw std::runtime_error("archive index publication was cancelled");

        const llama_storage::stream_result file_descriptor = writer->finish();
        if (file_descriptor.physical_bytes > stream_budget ||
                scratch_bytes > admission_bytes - file_descriptor.physical_bytes)
            throw std::runtime_error("archive index scratch plus immutable stream exceeded its admitted profile-tree quota");
        writer->publish_as(final.u8string());
        writer.reset();
        out.unreferenced_file = final;
        immutable_file_pin registered_pin(final, directory_pins);
        if (!archive.record_source_index_file_ready(id, branch_id, owner_key, file_id, {},
                                                     registered_pin.identity(), file_descriptor.physical_bytes,
                                                     admission_error))
            throw std::runtime_error("archive immutable file identity could not be recorded: " + admission_error);

        json manifest = make_manifest(owner_key, file_id, scope, n_vocab, built, file_descriptor);
        const std::string payload = manifest.dump();
        if (payload.size() > MAX_MANIFEST_BYTES)
            throw std::runtime_error("archive index manifest exceeds its raw metadata bound");
        uint64_t final_admission_bytes = 0;
        if (!archive.source_index_admission_remaining(id, final_admission_bytes, admission_error) || final_admission_bytes < publication_reserve)
            throw std::runtime_error("archive index quota/free-space recheck failed before manifest publication: " + admission_error);
        std::string generation_id, error;
        if (!archive.publish_source_index_manifest(*built.publication_scan, owner_key,
                built.catalog_sha256, payload, generation_id, error))
            throw std::runtime_error("archive source-index manifest publication failed: " + error);

        out.published = true;
        out.error.clear();
        out.unreferenced_file.clear();
        out.generation.generation_id = std::move(generation_id);
        out.generation.catalog_sha256 = built.catalog_sha256;
        out.generation.content_ledger_sha256 = built.content_ledger_sha256;
        out.generation.snapshot_identity = built.snapshot_identity;
        out.generation.scope = scope;
        out.generation.n_vocab = n_vocab;
        out.generation.index_descriptor = built.descriptor;
        out.generation.file_descriptor = file_descriptor;
        out.generation.counts = built.counts;
        uint64_t reaped_leases = 0;
        if (!archive.reap_stale_source_index_leases(id, reaped_leases, admission_error, cancelled)) {
            out.retirement_warning = "stale generation leases were retained: " + admission_error;
        } else if (!cancelled_now(cancelled)) {
            const auto retired = retire_unreferenced_generations(archive, id, cancelled);
            out.retired_generations = retired.removed;
            if (!retired.error.empty()) out.retirement_warning = retired.error;
        }
        return out;
    } catch (const std::exception & e) {
        if (writer) writer->cancel_and_drain();
        out.error = e.what();
        return out;
    } catch (...) {
        if (writer) writer->cancel_and_drain();
        out.error = "archive index publication failed with an unknown error";
        return out;
    }
}

retirement_result retire_unreferenced_generations(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id,
        const server_memory_archive::archive_cancel_fn & cancelled) {
    retirement_result result;
    std::string cursor;
    bool done = false;
    while (!done) {
      if (cancelled_now(cancelled)) { result.error = "source-index retirement was cancelled"; break; }
      std::vector<server_memory_archive::source_index_retirement_candidate> candidates;
      std::string next, error;
      if (!archive.page_source_index_retirement_candidates(id, cursor, 64, candidates, next, done, error)) {
          result.error = std::move(error); break;
      }
      for (const auto & candidate : candidates) {
        if (cancelled_now(cancelled)) { result.error = "source-index retirement was cancelled"; done = true; break; }
        std::string claim, error;
        if (!archive.claim_source_index_retirement(id, candidate, claim, error)) {
            ++result.skipped;
            if (result.error.empty()) result.error = std::move(error);
            continue;
        }
        bool removed = false;
        try {
            const fs::path path = index_path(archive, id, candidate.owner_key_sha256, candidate.file_id);
            pinned_directory_chain directory;
            directory.open_and_pin_existing(path.parent_path());
            const auto removal = remove_exact_file(path, directory, candidate.filesystem_id);
            if (removal == exact_remove_result::removed || removal == exact_remove_result::missing) removed = true;
            else if (result.error.empty()) result.error = removal == exact_remove_result::mismatch
                ? "source-index retirement refused a changed or foreign file" : "source-index file is busy or cannot be safely removed";
        } catch (const std::exception & e) {
            if (result.error.empty()) result.error = e.what();
        }
        if (!archive.finish_source_index_retirement(id, candidate, claim, removed, error)) {
            ++result.skipped;
            if (result.error.empty()) result.error = "source-index file retirement completed but database finalization failed: " + error;
        } else if (removed) ++result.removed;
        else ++result.skipped;
      }
      if (!next.empty()) cursor = std::move(next);
      else if (!done) { result.error = "source-index retirement cursor did not advance"; break; }
    }
    return result;
}

std::unique_ptr<opened_generation> open_active(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const std::string & branch_id,
        const server_archive_corpus_index::draft_scope & scope, uint32_t n_vocab,
        uint64_t resident_budget_bytes, std::string & error) {
    error.clear();
    try {
        const std::string owner_key = owner_key_sha256(id, branch_id, scope, n_vocab);
        std::string payload, generation_id, registered_file_id;
        server_memory_archive::source_index_file_identity registered_identity;
        server_memory_archive::source_index_lease lease;
        if (!archive.acquire_source_index_manifest(id, branch_id, owner_key, payload, generation_id,
                registered_file_id, registered_identity, lease, error))
            return {};
        auto metadata = parse_manifest(payload, id, branch_id, owner_key, scope, n_vocab);
        metadata.generation_id = std::move(generation_id);
        metadata.immutable_file = index_path(archive, id, owner_key, metadata.file_id);

        auto directory_pin = std::make_unique<pinned_directory_chain>();
        directory_pin->open_and_pin_existing(metadata.immutable_file.parent_path());
        auto file_pin = std::make_unique<immutable_file_pin>(metadata.immutable_file, *directory_pin);
        if (registered_file_id != metadata.file_id)
            throw std::runtime_error("archive index immutable filename differs from its leased manifest");
        if (!registered_identity.file_id.empty()) {
            const auto actual = file_pin->identity();
            if (actual.file_id != registered_identity.file_id || actual.volume_id != registered_identity.volume_id)
                throw std::runtime_error("archive index immutable file identity differs from its leased manifest");
        }
        llama_storage::stream_options options;
        options.cache_root = fs::absolute(archive.root()).lexically_normal().u8string();
        options.logical_bytes = metadata.file_descriptor.logical_bytes;
        options.maximum_logical_bytes = metadata.file_descriptor.logical_bytes;
        options.reuse_ring_buffers = false;
        auto verified = std::make_shared<lazy_verified_reader>(metadata.immutable_file,
                metadata.file_descriptor, options);
        reader_query_scope release(verified);
        std::string index_error;
        auto index = server_disk_suffix_index::index::open(verified,
                metadata.index_descriptor.scope_sha256, n_vocab, resident_budget_bytes, index_error);
        if (!index) throw std::runtime_error("verified archive suffix index could not be opened: " + index_error);
        if (index->source_count() != metadata.index_descriptor.source_count ||
                index->token_count() != metadata.index_descriptor.token_count ||
                index->state_count() != metadata.index_descriptor.state_count ||
                index->transition_slots() != metadata.index_descriptor.transition_slots)
            throw std::runtime_error("verified archive suffix index header disagrees with its manifest");
        auto state = std::make_unique<opened_generation::impl>();
        state->metadata = std::move(metadata);
        state->resident_budget_bytes = resident_budget_bytes;
        state->directory_pin = std::move(directory_pin);
        state->file_pin = std::move(file_pin);
        state->lease = std::move(lease);
        return std::unique_ptr<opened_generation>(new opened_generation(std::move(state)));
    } catch (const std::exception & e) {
        error = e.what();
        return {};
    } catch (...) {
        error = "archive suffix generation open failed with an unknown error";
        return {};
    }
}

bool draft_from_verified_archive(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const std::string & branch_id,
        const opened_generation & generation, const llama_tokens & prompt, size_t max_tokens,
        const server_memory_archive::archive_cancel_fn & cancelled,
        verified_proposal & out, std::string & error, size_t minimum_match) {
    out = {};
    store_call_timer total_timer{out.telemetry};
    error.clear();
    try {
        if (!minimum_match) throw std::invalid_argument("archive suffix minimum match must be positive");
        if (!generation.pimpl || !generation.pimpl->file_pin || !generation.pimpl->directory_pin)
            throw std::invalid_argument("archive suffix generation is not open");
        const auto & meta = generation.pimpl->metadata;
        if (meta.owner_key_sha256 != owner_key_sha256(id, branch_id, meta.scope, meta.n_vocab))
            throw std::runtime_error("archive suffix generation belongs to a different profile/chat/branch/config");
        if (cancelled_now(cancelled)) throw std::runtime_error("archive suffix source lookup was cancelled");

        server_disk_suffix_index::match candidate;
        std::string draft_error;
        bool has_candidate = false;
        {
            std::lock_guard<std::mutex> query_lock(generation.pimpl->query_mutex);
            const std::string cache_root = fs::absolute(archive.root()).lexically_normal().u8string();
            has_candidate = draft_transient(meta, generation.pimpl->resident_budget_bytes,
                    cache_root, prompt, max_tokens, candidate, draft_error, out.telemetry);
        }
        if (!has_candidate) { if (!draft_error.empty()) throw std::runtime_error("archive suffix query failed: " + draft_error); return true; }
        if (candidate.matched_tokens < minimum_match) return true;
        if (!hex(candidate.payload_sha256) || candidate.source_key.empty())
            throw std::runtime_error("archive suffix query returned malformed source identity");

        server_memory_archive::identity scan_id = id;
        scan_id.branch_id = branch_id;
        std::string scan_error;
        server_memory_archive::source_metadata expected;
        bool found = false;
        std::unique_ptr<server_memory_archive::source_scan> scan;
        {
            stage_timer lookup_timer{out.telemetry.source_lookup_us};
            scan = archive.open_source_scan(scan_id, branch_id, scan_error);
            if (!scan) throw std::runtime_error("could not open current branch source scan: " + scan_error);
            if (!scan->find(candidate.source_key, expected, found, scan_error))
                throw std::runtime_error("current branch source lookup failed: " + scan_error);
        }
        if (!found) throw std::runtime_error("archive suffix source is no longer visible in the current branch");
        if (!eligible_current_source(expected))
            throw std::runtime_error("archive suffix source is no longer an eligible original source");
        if (expected.payload_sha256 != candidate.payload_sha256)
            throw std::runtime_error("archive suffix source payload hash changed since index construction");

        bool committed = false, aborted = false;
        server_memory_archive::source_text_sink sink;
        sink.stage = [](std::string_view, bool) { return true; };
        sink.commit = [&](const server_memory_archive::source_metadata & metadata, bool) {
            if (metadata.source_id != expected.source_id || metadata.payload_sha256 != expected.payload_sha256 ||
                    metadata.role != expected.role || metadata.kind != expected.kind ||
                    metadata.status != expected.status || metadata.raw_bytes != expected.raw_bytes)
                return false;
            committed = true;
            out.current_source = metadata;
            return true;
        };
        sink.abort = [&] { aborted = true; };
        {
            stage_timer verify_timer{out.telemetry.source_verify_us};
            if (!archive.visit_source_text_staged(*scan, expected, sink, cancelled, scan_error) || !committed || aborted)
                throw std::runtime_error("archive suffix source failed current integrity verification: " + scan_error);
        }
        out.draft = std::move(candidate);
        out.untrusted_source_status = expected.role == "tool" || expected.role == "function" ||
                (expected.status != "success" && expected.status != "completed");
        out.found = true;
        out.telemetry.outcome = query_outcome::match;
        return true;
    } catch (const llama_storage::workspace_busy_error &) {
        out.found = false;
        out.untrusted_source_status = true;
        out.draft = {};
        out.current_source = {};
        out.temporarily_unavailable = true;
        out.telemetry.outcome = query_outcome::temporarily_unavailable;
        error.clear();
        return true;
    } catch (const std::exception & e) {
        out.found = false;
        out.untrusted_source_status = true;
        out.draft = {};
        out.current_source = {};
        out.telemetry.outcome = query_outcome::error;
        error = e.what();
        return false;
    } catch (...) {
        out.found = false;
        out.untrusted_source_status = true;
        out.draft = {};
        out.current_source = {};
        out.telemetry.outcome = query_outcome::error;
        error = "archive suffix source verification failed with an unknown error";
        return false;
    }
}

} // namespace server_archive_index_store
