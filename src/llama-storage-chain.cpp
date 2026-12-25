#include "llama-storage-chain.h"
#include "llama-storage-integrity.h"

#include "nlohmann/json.hpp"
#include "miniz.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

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
#endif

namespace llama_storage_chain {
namespace fs = std::filesystem;
using json = nlohmann::json;
using llama_storage::digest32;
using llama_storage::stream_result;
using llama_storage::stream_metrics;
using llama_storage::stream_reader;
using llama_storage::stream_writer;

namespace {
constexpr uint64_t max_manifest_bytes = 16ull * 1024 * 1024;
constexpr uint64_t max_chain_metadata_bytes = 32ull * 1024 * 1024;
constexpr uint64_t max_blocks = 32768;
// Account for extra metadata before a producer may seal a partial block.
// If the allotment is used, the rest of the stream uses ordinary full blocks.
constexpr uint64_t reserved_segment_blocks = 512;
constexpr uint64_t max_chain_nodes = 256;
constexpr uint64_t max_identity_bytes = 4096;
// Node header schemas. Version 1 is the original fixed-block format, 2 adds
// structural segment boundaries, 3 adds versioned block compression. Readers
// accept every version; writers emit the newest format they need.
constexpr uint64_t node_schema_classic = 1;
constexpr uint64_t node_schema_segments = 2;
constexpr uint64_t node_schema_compression = 3;
constexpr uint64_t compression_format_version = 1;
// Content-block codecs. 0 stores the block verbatim; 1 is raw deflate (miniz).
constexpr uint32_t block_codec_none = 0;
constexpr uint32_t block_codec_deflate = 1;

void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

bool safe_component(const std::string & value) {
    return !value.empty() && value.size() <= max_identity_bytes && value.find('\0') == std::string::npos;
}

std::string sha256(const void * data, size_t size) {
    sha256_t state;
    sha256_init(&state);
    sha256_update(&state, static_cast<const unsigned char *>(data), size);
    std::array<unsigned char, SHA256_DIGEST_SIZE> digest{};
    sha256_final(&state, digest.data());
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.resize(digest.size() * 2);
    for (size_t i = 0; i < digest.size(); ++i) {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 15];
    }
    return out;
}

void require(bool value, const char * message);
std::string hex_root(const digest32 & bytes);

std::string block_sha256(const void * data, size_t size,
        llama_storage_abort_callback abort = nullptr, void * abort_data = nullptr) {
#if defined(_WIN32)
    if (size >= 64 * 1024) {
        digest32 digest{};
        const auto status = llama_storage_integrity::hash_raw(data, size,
                llama_storage::shared_workspace(), digest, abort, abort_data);
        require(status == llama_storage_integrity::status::ok,
                status == llama_storage_integrity::status::cancelled ?
                "chain content hash cancelled" : "chain content hash backend/admission failed");
        return hex_root(digest);
    }
#endif
    return sha256(data, size);
}

std::string sha256(const std::string & value) { return sha256(value.data(), value.size()); }

bool is_hex64(const std::string & value) {
    return value.size() == 64 && value.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::string nonce() {
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    return sha256(&tick, sizeof(tick)).substr(0, 24);
}

std::string identity_key(const identity & id) {
    return id.profile_id + "\n" + id.model_id + "\n" + id.config_id;
}

std::string head_key(const identity & id, const std::string & branch) {
    return sha256(identity_key(id) + "\n" + id.conversation_id + "\n" + branch);
}

fs::path object_directory(const fs::path & base, const identity & owner,
        bool shareable, const std::string & shareable_prefix_hash) {
    if (shareable) {
        require(owner.conversation_id.empty() && is_hex64(shareable_prefix_hash), "shared pack scope is invalid");
        return base / "objects" / ("shared-" + shareable_prefix_hash);
    }
    require(!owner.conversation_id.empty(), "private pack scope has no conversation");
    return base / "objects" / ("private-" + sha256(owner.conversation_id));
}

fs::path scope_path(const fs::path & root, const identity & id) {
    return root / "scopes" / sha256(identity_key(id));
}

fs::path chain_store_path(const std::string & root) {
    auto path = fs::absolute(fs::u8path(root));
#if defined(_WIN32)
    path.make_preferred();
    const auto & native = path.native();
    if (native.size() >= 3 && native[1] == L':' && native[2] == L'\\') {
        // Scope and content hashes can put descendants beyond MAX_PATH.
        // Keep the same path namespace for enumeration, lookup and publication.
        return fs::path(L"\\\\?\\" + path.lexically_normal().native());
    }
#endif
    return path;
}

fs::path pack_path(const fs::path & base, const std::string & relative) {
    auto path = base / fs::u8path(relative);
    return path.make_preferred();
}

std::string hex_root(const digest32 & bytes) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.resize(bytes.size() * 2);
    for (size_t i = 0; i < bytes.size(); ++i) {
        result[i * 2] = hex[bytes[i] >> 4];
        result[i * 2 + 1] = hex[bytes[i] & 15];
    }
    return result;
}

digest32 parse_root(const std::string & value) {
    require(is_hex64(value), "invalid Merkle root encoding");
    digest32 result{};
    auto nibble = [](char c) -> unsigned char { return static_cast<unsigned char>(c <= '9' ? c - '0' : c - 'a' + 10); };
    for (size_t i = 0; i < result.size(); ++i) result[i] = static_cast<unsigned char>((nibble(value[i * 2]) << 4) | nibble(value[i * 2 + 1]));
    return result;
}

json descriptor_json(const stream_result & value) {
    return {{"format_version", value.format_version}, {"integrity_algorithm", value.integrity_algorithm},
        {"alignment_bytes", value.alignment_bytes}, {"logical_bytes", value.logical_bytes},
        {"physical_bytes", value.physical_bytes}, {"chunk_bytes", value.chunk_bytes},
        {"leaf_count", value.leaf_count}, {"root", hex_root(value.root)}};
}

uint64_t integer(const json & value, const char * key) {
    const auto & field = value.at(key);
    if (field.is_number_unsigned()) return field.get<uint64_t>();
    if (field.is_number_integer()) {
        const auto n = field.get<int64_t>();
        if (n >= 0) return static_cast<uint64_t>(n);
    }
    throw std::runtime_error(std::string("invalid chain descriptor integer: ") + key);
}

stream_result parse_descriptor(const json & value) {
    require(value.is_object() && value.size() == 8, "invalid chain pack descriptor");
    stream_result out;
    out.format_version = static_cast<uint32_t>(integer(value, "format_version"));
    out.integrity_algorithm = static_cast<uint32_t>(integer(value, "integrity_algorithm"));
    const auto alignment = integer(value, "alignment_bytes");
    out.logical_bytes = integer(value, "logical_bytes");
    out.physical_bytes = integer(value, "physical_bytes");
    out.chunk_bytes = integer(value, "chunk_bytes");
    out.leaf_count = integer(value, "leaf_count");
    out.root = parse_root(value.at("root").get<std::string>());
    require(out.format_version == 1 && out.integrity_algorithm == 1 && alignment && alignment <= 65536 &&
            !(alignment & (alignment - 1)) && out.logical_bytes && out.physical_bytes >= out.logical_bytes &&
            out.chunk_bytes >= 65536 && out.chunk_bytes <= 64ull * 1024 * 1024 &&
            !(out.chunk_bytes & (out.chunk_bytes - 1)) &&
            out.leaf_count == out.logical_bytes / out.chunk_bytes + (out.logical_bytes % out.chunk_bytes != 0),
            "chain pack descriptor is outside bounds");
    out.alignment_bytes = static_cast<uint32_t>(alignment);
    return out;
}

struct pack_info {
    std::string id;
    std::string relative_path;
    stream_result descriptor;
    std::string owner_conversation;
    bool shareable = false;
    std::string shareable_prefix_hash;
};

struct block_ref {
    std::string pack_id;
    uint64_t pack_offset = 0;
    uint64_t bytes = 0;        // Logical (uncompressed) content length.
    uint64_t stored_bytes = 0; // Physical bytes in the pack; == bytes when codec == 0.
    uint32_t codec = 0;        // block_codec_none or block_codec_deflate.
    std::string sha;          // SHA-256 of the logical content.
};

struct node {
    identity owner;
    std::string branch;
    bool shareable = false;
    std::string parent;
    std::string parent_prefix_hash;
    std::string prefix_hash;
    uint64_t logical_bytes = 0;
    uint64_t block_bytes = 0;
    uint64_t block_count = 0;
    bool segment_boundaries = false;
    bool compression_format = false; // Schema 3 header.
    uint32_t chain_depth = 0; // Zero denotes a pre-depth-field node.
    std::string user_metadata;
    std::map<std::string, pack_info> packs;
    std::map<uint64_t, block_ref> overrides;
    std::vector<block_ref> blocks;
    std::set<std::string> shareable_ancestors;
};

uint64_t chain_metadata_ticket_bytes(uint64_t serialized_bytes, uint64_t block_count) {
    // The serialized size comes from a bounded open file handle (or a
    // conservative writer-side estimate). JSON's DOM can amplify the bytes;
    // the additional sizeof-based map/vector allowance covers simultaneous
    // parsed and materialized block refs plus the maximum bounded pack table.
    constexpr uint64_t fixed = 256ull * 1024;
    constexpr uint64_t json_multiplier = 8;
    const uint64_t per_block = uint64_t(sizeof(block_ref)) * 3 + 1024;
    const uint64_t pack_overhead = uint64_t(sizeof(pack_info)) * (max_chain_nodes + 1) * 2 +
            uint64_t(max_chain_nodes + 1) * 2048;
    require(serialized_bytes <= (UINT64_MAX - fixed - pack_overhead) / json_multiplier &&
            block_count <= (UINT64_MAX - fixed - pack_overhead - serialized_bytes * json_multiplier) / per_block,
            "chain metadata reservation overflow");
    return fixed + pack_overhead + serialized_bytes * json_multiplier + block_count * per_block;
}

json identity_json(const identity & id) {
    return {{"profile_id", id.profile_id}, {"model_id", id.model_id},
        {"config_id", id.config_id}, {"conversation_id", id.conversation_id}};
}

identity parse_identity(const json & value) {
    require(value.is_object(), "chain node identity is invalid");
    identity id{value.at("profile_id").get<std::string>(), value.at("model_id").get<std::string>(),
        value.at("config_id").get<std::string>(), value.at("conversation_id").get<std::string>()};
    require(safe_component(id.profile_id) && safe_component(id.model_id) && safe_component(id.config_id) &&
            id.conversation_id.size() <= max_identity_bytes && id.conversation_id.find('\0') == std::string::npos,
            "chain node identity exceeds bounds");
    return id;
}

json block_ref_json(const block_ref & ref) {
    json out = {{"pack_id", ref.pack_id}, {"pack_offset", ref.pack_offset},
        {"bytes", ref.bytes}, {"sha256", ref.sha}};
    // The compression fields are written only for compressed blocks, so a
    // legacy node stays byte-identical to the original format.
    if (ref.codec != block_codec_none) {
        out["stored_bytes"] = ref.stored_bytes;
        out["codec"] = ref.codec;
    }
    return out;
}

json node_json(const node & value) {
    json packs = json::array();
    for (const auto & kv : value.packs) {
        const auto & pack = kv.second;
        packs.push_back({{"id", pack.id}, {"relative_path", pack.relative_path},
            {"descriptor", descriptor_json(pack.descriptor)}, {"owner_conversation", pack.owner_conversation},
            {"shareable", pack.shareable}, {"shareable_prefix_hash", pack.shareable_prefix_hash}});
    }
    json overrides = json::array();
    for (const auto & kv : value.overrides) {
        auto row = block_ref_json(kv.second);
        row["index"] = kv.first;
        overrides.push_back(std::move(row));
    }
    json blocks = json::array();
    for (const auto & ref : value.blocks) blocks.push_back(block_ref_json(ref));
    json shared = json::array();
    for (const auto & prefix : value.shareable_ancestors) shared.push_back(prefix);
    const uint64_t schema = value.compression_format ? node_schema_compression :
            (value.segment_boundaries ? node_schema_segments : node_schema_classic);
    json out = {{"schema", schema}, {"owner", identity_json(value.owner)}, {"branch_id", value.branch},
        {"shareable_prefix", value.shareable}, {"parent_node_id", value.parent},
        {"parent_prefix_hash", value.parent_prefix_hash}, {"prefix_hash", value.prefix_hash},
        {"logical_bytes", value.logical_bytes}, {"block_bytes", value.block_bytes},
        {"block_count", value.block_count}, {"chain_depth", value.chain_depth},
        {"user_metadata", value.user_metadata},
        {"packs", std::move(packs)}, {"overrides", std::move(overrides)},
        {"blocks", std::move(blocks)}, {"shareable_ancestors", std::move(shared)}};
    if (value.compression_format) out["compression_version"] = compression_format_version;
    return out;
}

block_ref parse_block_ref(const json & row, uint64_t block_bytes, bool compression_format) {
    block_ref ref;
    ref.pack_id = row.at("pack_id").get<std::string>();
    ref.pack_offset = integer(row, "pack_offset");
    ref.bytes = integer(row, "bytes");
    ref.sha = row.at("sha256").get<std::string>();
    ref.stored_bytes = ref.bytes;
    ref.codec = block_codec_none;
    if (row.contains("stored_bytes") || row.contains("codec")) {
        require(compression_format, "compressed chain block outside a compression-format node");
        ref.stored_bytes = integer(row, "stored_bytes");
        ref.codec = static_cast<uint32_t>(integer(row, "codec"));
        require(ref.codec == block_codec_deflate && ref.stored_bytes >= 1 && ref.stored_bytes <= ref.bytes,
                "chain block compression metadata is invalid");
    }
    require(!ref.pack_id.empty() && ref.pack_id.size() <= 128 && ref.bytes && ref.bytes <= block_bytes &&
            is_hex64(ref.sha), "chain block reference is invalid");
    return ref;
}

node parse_node(const json & value) {
    require(value.is_object(), "invalid chain node");
    const uint64_t schema = integer(value, "schema");
    require(schema >= node_schema_classic && schema <= node_schema_compression, "unsupported chain node schema");
    node out;
    out.segment_boundaries = schema >= node_schema_segments;
    out.compression_format = schema >= node_schema_compression;
    if (out.compression_format)
        require(integer(value, "compression_version") == compression_format_version,
                "unsupported chain compression format version");
    out.owner = parse_identity(value.at("owner"));
    out.branch = value.at("branch_id").get<std::string>();
    out.shareable = value.at("shareable_prefix").get<bool>();
    out.parent = value.at("parent_node_id").get<std::string>();
    out.parent_prefix_hash = value.at("parent_prefix_hash").get<std::string>();
    out.prefix_hash = value.at("prefix_hash").get<std::string>();
    out.logical_bytes = integer(value, "logical_bytes");
    out.block_bytes = integer(value, "block_bytes");
    out.block_count = integer(value, "block_count");
    if (value.contains("chain_depth")) {
        const uint64_t depth = integer(value, "chain_depth");
        require(depth >= 1 && depth <= max_chain_nodes &&
                (out.parent.empty() ? depth == 1 : depth >= 2),
                "chain depth field exceeds hard bound or conflicts with its parent metadata");
        out.chain_depth = static_cast<uint32_t>(depth);
    }
    out.user_metadata = value.at("user_metadata").get<std::string>();
    require(safe_component(out.branch) && is_hex64(out.prefix_hash) && out.logical_bytes &&
            out.block_bytes >= 65536 && out.block_bytes <= 64ull * 1024 * 1024 &&
            !(out.block_bytes & (out.block_bytes - 1)) &&
            (out.segment_boundaries ?
                out.block_count >= out.logical_bytes / out.block_bytes + (out.logical_bytes % out.block_bytes != 0) :
                out.block_count == out.logical_bytes / out.block_bytes + (out.logical_bytes % out.block_bytes != 0)) &&
            out.block_count <= max_blocks && (out.parent.empty() ? out.parent_prefix_hash.empty() : is_hex64(out.parent_prefix_hash)),
            "chain node values are outside bounds");
    require(out.logical_bytes <= llama_storage::maximum_file_offset, "chain node logical length is not representable");
    require(out.user_metadata.size() <= 64 * 1024, "chain user metadata exceeds 64 KiB");
    if (out.shareable) require(out.owner.conversation_id.empty() && out.branch == "shared" && out.parent.empty(),
            "shareable prefix node must be a conversation-free root");
    else require(!out.owner.conversation_id.empty(), "private chain node has no conversation scope");
    require(value.at("packs").is_array() && value.at("packs").size() <= out.block_count &&
            value.at("packs").size() <= max_chain_nodes + 1 &&
            value.at("overrides").is_array() && value.at("overrides").size() <= out.block_count &&
            value.at("blocks").is_array() && value.at("blocks").size() == out.block_count &&
            value.at("shareable_ancestors").is_array() && value.at("shareable_ancestors").size() <= max_chain_nodes,
            "chain node tables exceed bounds");
    for (const auto & row : value.at("packs")) {
        pack_info info;
        info.id = row.at("id").get<std::string>();
        info.relative_path = row.at("relative_path").get<std::string>();
        info.descriptor = parse_descriptor(row.at("descriptor"));
        info.owner_conversation = row.at("owner_conversation").get<std::string>();
        info.shareable = row.at("shareable").get<bool>();
        info.shareable_prefix_hash = row.at("shareable_prefix_hash").get<std::string>();
        const std::string scope = info.shareable ? ("shared-" + info.shareable_prefix_hash) :
                ("private-" + sha256(info.owner_conversation));
        const std::string expected = "objects/" + scope + "/" + hex_root(info.descriptor.root) + "-" +
                std::to_string(info.descriptor.logical_bytes) + ".bin";
        require(info.id == hex_root(info.descriptor.root) + "-" + std::to_string(info.descriptor.logical_bytes) &&
                info.relative_path == expected && info.descriptor.logical_bytes <= llama_storage::maximum_file_offset,
                "chain pack identity/path mismatch");
        require(info.owner_conversation.size() <= max_identity_bytes &&
                (info.shareable ? (info.owner_conversation.empty() && is_hex64(info.shareable_prefix_hash)) :
                                  (!info.owner_conversation.empty() && info.shareable_prefix_hash.empty())),
                "chain pack privacy scope is invalid");
        if (!out.packs.emplace(info.id, std::move(info)).second) throw std::runtime_error("duplicate chain pack id");
    }
    uint64_t prior_index = 0;
    bool first = true;
    for (const auto & row : value.at("overrides")) {
        const auto index = integer(row, "index");
        auto ref = parse_block_ref(row, out.block_bytes, out.compression_format);
        require(index < out.block_count && (first || index > prior_index),
                "chain block override is invalid or unordered");
        first = false;
        prior_index = index;
        out.overrides.emplace(index, std::move(ref));
    }
    for (const auto & row : value.at("blocks")) {
        out.blocks.push_back(parse_block_ref(row, out.block_bytes, out.compression_format));
    }
    for (const auto & row : value.at("shareable_ancestors")) {
        const auto prefix = row.get<std::string>();
        require(is_hex64(prefix) && out.shareable_ancestors.insert(prefix).second, "invalid/duplicate shared prefix authorization");
    }
    if (out.shareable) require(out.shareable_ancestors.count(out.prefix_hash), "shareable node does not authorize its own prefix");
    // Every reference must lie inside the exact stored pack generation.
    const auto within_pack = [&](const block_ref & ref) {
        const auto pack = out.packs.find(ref.pack_id);
        return pack != out.packs.end() && ref.pack_offset <= pack->second.descriptor.logical_bytes &&
                ref.stored_bytes <= pack->second.descriptor.logical_bytes - ref.pack_offset;
    };
    for (const auto & entry : out.overrides)
        require(within_pack(entry.second), "chain block override exceeds its pack generation");
    for (const auto & ref : out.blocks) {
        require(out.packs.count(ref.pack_id), "chain block ref has no pack descriptor");
        require(within_pack(ref), "chain block ref exceeds its pack generation");
        const auto & pack = out.packs.at(ref.pack_id);
        if (pack.shareable) require(out.shareable_ancestors.count(pack.shareable_prefix_hash),
                "chain node references a shared pack without exact prefix authorization");
        else require(pack.owner_conversation == out.owner.conversation_id,
                "chain node references another conversation's private pack");
    }
    return out;
}

std::string node_path_id(const std::string & id) {
    require(is_hex64(id), "invalid chain node id");
    return id;
}

#if defined(_WIN32)
struct chain_handle {
    HANDLE value = INVALID_HANDLE_VALUE;
    explicit chain_handle(HANDLE h) : value(h) {}
    ~chain_handle() { if (value != INVALID_HANDLE_VALUE) CloseHandle(value); }
    chain_handle(const chain_handle &) = delete;
    chain_handle & operator=(const chain_handle &) = delete;
};
class directory_pin {
    std::vector<std::unique_ptr<chain_handle>> handles;
public:
    HANDLE leaf = INVALID_HANDLE_VALUE;
    std::wstring name;
    explicit directory_pin(const fs::path & input) {
        std::vector<wchar_t> full(32768);
        fs::path native_input = input; native_input.make_preferred();
        const DWORD n = GetFullPathNameW(native_input.c_str(), DWORD(full.size()), full.data(), nullptr);
        require(n && n < full.size(), "chain directory path cannot be resolved");
        std::wstring path(full.data(), n);
        if (path.size() >= 7 && path.compare(0, 4, L"\\\\?\\") == 0 && path[5] == L':') path.erase(0, 4);
        std::replace(path.begin(), path.end(), L'/', L'\\');
        while (path.size() > 3 && path.back() == L'\\') path.pop_back();
        size_t root_length = path.size() >= 3 && path[1] == L':' && path[2] == L'\\' ? 3 : 0;
        if (!root_length && path.size() > 12 && CompareStringOrdinal(path.data(), 11, L"\\\\?\\Volume{", 11, TRUE) == CSTR_EQUAL) {
            const auto close = path.find(L"}\\");
            if (close != std::wstring::npos) root_length = close + 2;
        }
        require(root_length && root_length <= path.size(), "chain requires an absolute local path");
        auto pin_one = [&](const std::wstring & component) {
            const auto native_component = root_length == 3 ? L"\\\\?\\" + component : component;
            HANDLE h = CreateFileW(native_component.c_str(), FILE_READ_ATTRIBUTES,
                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            require(h != INVALID_HANDLE_VALUE, "chain directory ancestor cannot be pinned");
            FILE_ATTRIBUTE_TAG_INFO tag{};
            if (!GetFileInformationByHandleEx(h, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                    !(tag.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
                    (tag.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                CloseHandle(h);
                throw std::runtime_error("chain directory ancestor is a reparse point or non-directory");
            }
            handles.emplace_back(std::make_unique<chain_handle>(h));
        };
        pin_one(path.substr(0, root_length));
        size_t end = root_length;
        for (;;) {
            const auto slash = path.find(L'\\', end);
            const size_t stop = slash == std::wstring::npos ? path.size() : slash;
            const std::wstring component = path.substr(0, stop);
            pin_one(component);
            if (slash == std::wstring::npos) break;
            end = slash + 1;
        }
        leaf = handles.back()->value;
        const DWORD final_n = GetFinalPathNameByHandleW(leaf, full.data(), DWORD(full.size()),
                FILE_NAME_NORMALIZED | VOLUME_NAME_GUID);
        require(final_n && final_n < full.size(), "chain pinned directory identity unavailable");
        name.assign(full.data(), final_n);
        if (name.back() != L'\\') name.push_back(L'\\');
    }
    ~directory_pin() = default;
    directory_pin(const directory_pin &) = delete;
    directory_pin & operator=(const directory_pin &) = delete;
};
#endif

bool read_file_bounded(const fs::path & path, std::string & bytes, uint64_t cap) {
    if (cap > static_cast<uint64_t>(SIZE_MAX)) return false;
#if defined(_WIN32)
    // Keep the file handle open for the entire bounded read.  FILE_SHARE_READ
    // deliberately excludes delete/write sharing, so a pathname replacement
    // cannot change which object is being consumed after validation.
    std::unique_ptr<directory_pin> parent;
    try { parent = std::make_unique<directory_pin>(path.parent_path()); } catch (...) { return false; }
    fs::path native_path = path; native_path.make_preferred();
    HANDLE file = CreateFileW(native_path.c_str(), GENERIC_READ | FILE_READ_ATTRIBUTES, FILE_SHARE_READ,
            nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    bool ok = false;
    try {
        FILE_ATTRIBUTE_TAG_INFO tag{};
        LARGE_INTEGER size{};
        if (!GetFileInformationByHandleEx(file, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
                !GetFileSizeEx(file, &size) || size.QuadPart < 0 || uint64_t(size.QuadPart) > cap) {
            CloseHandle(file); return false;
        }
        bytes.resize(static_cast<size_t>(size.QuadPart));
        size_t offset = 0;
        while (offset < bytes.size()) {
            DWORD got = 0;
            const DWORD ask = static_cast<DWORD>(std::min<size_t>(bytes.size() - offset, 1u << 20));
            if (!ReadFile(file, bytes.data() + offset, ask, &got, nullptr) || !got) {
                bytes.clear(); CloseHandle(file); return false;
            }
            offset += got;
        }
        ok = true;
    } catch (...) { CloseHandle(file); throw; }
    CloseHandle(file);
    return ok;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) > cap) {
        ::close(fd); return false;
    }
    bytes.resize(static_cast<size_t>(st.st_size));
    size_t offset = 0;
    while (offset < bytes.size()) {
        const auto got = ::read(fd, bytes.data() + offset, bytes.size() - offset);
        if (got <= 0) { bytes.clear(); ::close(fd); return false; }
        offset += static_cast<size_t>(got);
    }
    ::close(fd);
    return true;
#endif
}

uint64_t bounded_file_size(const fs::path & path, uint64_t cap) {
#if defined(_WIN32)
    directory_pin parent(path.parent_path());
    fs::path native_path = path; native_path.make_preferred();
    HANDLE file = CreateFileW(native_path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    require(file != INVALID_HANDLE_VALUE, "chain metadata file cannot be opened for preflight");
    FILE_ATTRIBUTE_TAG_INFO tag{};
    LARGE_INTEGER size{};
    const bool valid = GetFileInformationByHandleEx(file, FileAttributeTagInfo, &tag, sizeof(tag)) &&
            !(tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) &&
            GetFileSizeEx(file, &size) && size.QuadPart >= 0 && uint64_t(size.QuadPart) <= cap;
    CloseHandle(file);
    require(valid, "chain metadata file size exceeds its preflight limit");
    return uint64_t(size.QuadPart);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    require(fd >= 0, "chain metadata file cannot be opened for preflight");
    struct stat st{};
    const bool valid = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 && uint64_t(st.st_size) <= cap;
    ::close(fd);
    require(valid, "chain metadata file size exceeds its preflight limit");
    return uint64_t(st.st_size);
#endif
}

class scope_lock {
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
public:
    explicit scope_lock(const fs::path & path, bool exclusive) {
#if defined(_WIN32)
        fs::path native_path = path; native_path.make_preferred();
        handle_ = CreateFileW(native_path.c_str(), exclusive ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ,
                exclusive ? 0 : FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        require(handle_ != INVALID_HANDLE_VALUE, "chain scope is busy or lock is foreign");
        FILE_ATTRIBUTE_TAG_INFO tag{};
        if (!GetFileInformationByHandleEx(handle_, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            CloseHandle(handle_); handle_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("chain scope lock is not a regular file");
        }
#else
        fd_ = ::open(path.c_str(), O_CREAT | O_RDWR, 0600);
        require(fd_ >= 0 && ::flock(fd_, exclusive ? LOCK_EX : LOCK_SH) == 0, "chain scope is busy or lock is foreign");
#endif
    }
    ~scope_lock() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (fd_ >= 0) (void)::flock(fd_, LOCK_UN);
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    scope_lock(const scope_lock &) = delete;
    scope_lock & operator=(const scope_lock &) = delete;
};

class file_pin {
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
public:
    explicit file_pin(const fs::path & path) {
#if defined(_WIN32)
        fs::path native_path = path; native_path.make_preferred();
        // A data-read access pin participates in Windows share checks even
        // before lazy pack readers are opened; attributes-only handles may be
        // ignored by DELETE sharing and allow a pending-delete race.
        handle_ = CreateFileW(native_path.c_str(), GENERIC_READ | FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            const DWORD error = GetLastError();
            throw std::runtime_error("chain pack cannot be pinned against replacement/deletion (Win32 " +
                    std::to_string(error) + ")");
        }
        FILE_ATTRIBUTE_TAG_INFO tag{};
        if (!GetFileInformationByHandleEx(handle_, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
            CloseHandle(handle_); handle_ = INVALID_HANDLE_VALUE;
            throw std::runtime_error("chain pack is not a regular file");
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        require(fd_ >= 0, "chain pack cannot be pinned");
#endif
    }
    ~file_pin() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    file_pin(const file_pin &) = delete;
    file_pin & operator=(const file_pin &) = delete;
};

void write_file_atomic(const fs::path & path, const std::string & bytes, bool replace) {
    fs::create_directories(path.parent_path());
    const fs::path temporary = path.parent_path() / (path.filename().u8string() + ".pending-" + nonce());
#if defined(_WIN32)
    directory_pin parent(path.parent_path());
    fs::path native_temporary = temporary; native_temporary.make_preferred();
    HANDLE file = CreateFileW(native_temporary.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    require(file != INVALID_HANDLE_VALUE, "chain manifest temporary create failed");
    try {
        FILE_ATTRIBUTE_TAG_INFO tag{};
        require(GetFileInformationByHandleEx(file, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                !(tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)),
                "chain manifest temporary is not a regular file");
        size_t offset = 0;
        while (offset < bytes.size()) {
            const DWORD count = static_cast<DWORD>(std::min<size_t>(bytes.size() - offset, 1u << 20));
            DWORD wrote = 0;
            require(WriteFile(file, bytes.data() + offset, count, &wrote, nullptr) && wrote == count,
                    "chain manifest write failed");
            offset += wrote;
        }
        require(FlushFileBuffers(file) != FALSE, "chain manifest flush failed");
        auto target = parent.name + path.filename().wstring();
        if (target.compare(0, 4, L"\\\\?\\") == 0) target[1] = L'?';
        const auto leaf = target;
        std::vector<unsigned char> storage(sizeof(FILE_RENAME_INFO) + (leaf.size() + 1) * sizeof(wchar_t));
        auto * info = reinterpret_cast<FILE_RENAME_INFO *>(storage.data());
        info->ReplaceIfExists = replace ? TRUE : FALSE;
        info->RootDirectory = nullptr;
        info->FileNameLength = DWORD(leaf.size() * sizeof(wchar_t));
        std::memcpy(info->FileName, leaf.data(), leaf.size() * sizeof(wchar_t));
        if (!SetFileInformationByHandle(file, FileRenameInfo, info, DWORD(storage.size()))) {
            const DWORD error = GetLastError();
            throw std::runtime_error("chain manifest atomic publication failed (Win32 " + std::to_string(error) + ")");
        }
        CloseHandle(file);
    } catch (...) {
        FILE_DISPOSITION_INFO disposition{TRUE};
        (void)SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition));
        CloseHandle(file);
        throw;
    }
#else
    const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    require(fd >= 0, "chain manifest temporary create failed");
    bool closed = false;
    try {
        size_t offset = 0;
        while (offset < bytes.size()) {
            const auto wrote = ::write(fd, bytes.data() + offset, bytes.size() - offset);
            require(wrote > 0, "chain manifest write failed");
            offset += static_cast<size_t>(wrote);
        }
        require(::fsync(fd) == 0, "chain manifest flush failed");
        ::close(fd); closed = true;
        if (replace) {
            require(::rename(temporary.c_str(), path.c_str()) == 0, "chain manifest atomic publication failed");
        } else {
            require(::link(temporary.c_str(), path.c_str()) == 0, "chain manifest no-replace publication failed");
            ::unlink(temporary.c_str());
        }
        const int dfd = ::open(path.parent_path().c_str(), O_RDONLY);
        if (dfd >= 0) { (void)::fsync(dfd); ::close(dfd); }
    } catch (...) {
        if (!closed) ::close(fd);
        ::unlink(temporary.c_str());
        throw;
    }
#endif
}

json load_head(const fs::path & base, const identity & id, const std::string & branch) {
    const auto path = base / "heads" / (head_key(id, branch) + ".json");
    std::string bytes;
    std::error_code ec;
    const auto status = fs::symlink_status(path, ec);
    if (ec == std::errc::no_such_file_or_directory || status.type() == fs::file_type::not_found) {
        return json::object();
    }
    require(!ec && fs::is_regular_file(status), "chain head is not an owned regular file");
    require(read_file_bounded(path, bytes, 8192), "chain head is unreadable or exceeds metadata limit");
    const auto value = json::parse(bytes);
    require(value.is_object() && value.value("schema", 0) == 1 && value.at("identity") == identity_json(id) &&
            value.at("branch_id") == branch && value.contains("node_id") &&
            value.at("node_id").is_string() && is_hex64(value.at("node_id").get<std::string>()),
            "chain head identity or schema mismatch");
    const json payload = {{"schema", 1}, {"identity", identity_json(id)}, {"branch_id", branch},
        {"node_id", value.at("node_id")}, {"previous_node_id", value.value("previous_node_id", std::string())}};
    require(value.value("sha256", std::string()) == sha256(payload.dump()), "chain head checksum mismatch");
    return value;
}

std::string head_node(const fs::path & base, const identity & id, const std::string & branch) {
    const auto value = load_head(base, id, branch);
    return value.is_object() && value.contains("node_id") ? value.at("node_id").get<std::string>() : std::string();
}

struct resolved_chain {
    node_info info;
    identity owner;
    std::string branch;
    bool shareable = false;
    bool compression_format = false;
    std::vector<block_ref> blocks;
    std::vector<uint64_t> logical_offsets;
    std::map<std::string, pack_info> packs;
    std::set<std::string> shareable_ancestors;

    uint64_t block_begin(size_t index) const {
        return logical_offsets.empty() ? std::min(info.logical_bytes, uint64_t(index) * info.block_bytes)
                                       : logical_offsets.at(index);
    }

    size_t block_at(uint64_t offset) const {
        if (logical_offsets.empty()) return static_cast<size_t>(offset / info.block_bytes);
        return static_cast<size_t>(std::upper_bound(logical_offsets.begin(), logical_offsets.end(), offset)
                - logical_offsets.begin() - 1);
    }
};

node read_node(const fs::path & base, const std::string & id, uint64_t & metadata_bytes) {
    std::string bytes;
    const auto path = base / "nodes" / (node_path_id(id) + ".json");
    require(read_file_bounded(path, bytes, max_manifest_bytes), "chain node is missing or exceeds metadata limit");
    require(bytes.size() <= max_chain_metadata_bytes - metadata_bytes, "chain ancestry exceeds metadata workspace limit");
    metadata_bytes += bytes.size();
    require(sha256(bytes) == id, "chain node content hash mismatch");
    return parse_node(json::parse(bytes));
}

uint32_t chain_depth_for_writer(const fs::path & base, const std::string & head,
        uint32_t configured_limit) {
    if (head.empty()) return 0;
    require(configured_limit > 0 && configured_limit <= max_chain_nodes,
            "chain depth limit is outside the hard bound");
    uint64_t metadata_bytes = 0;
    uint32_t unannotated_nodes = 0;
    std::string current_id = head;
    std::set<std::string> visited;
    while (!current_id.empty()) {
        require(visited.insert(current_id).second, "chain parent metadata contains a cycle");
        const node current = read_node(base, current_id, metadata_bytes);
        if (current.chain_depth) {
            const uint64_t combined = uint64_t(unannotated_nodes) + current.chain_depth;
            return static_cast<uint32_t>(std::min<uint64_t>(configured_limit + uint64_t(1), combined));
        }
        ++unannotated_nodes;
        if (current.parent.empty()) return unannotated_nodes;
        if (unannotated_nodes > configured_limit) return configured_limit + 1;
        current_id = current.parent;
    }
    return unannotated_nodes;
}

void collect_unreferenced(const fs::path & base) noexcept {
#if defined(_WIN32)
    try {
        // Caller owns writer.lock exclusively. Pin every directory consulted
        // during collection; active readers' file handles deny DELETE access.
        directory_pin base_pin(base);
        directory_pin heads_pin(base / "heads");
        directory_pin nodes_pin(base / "nodes");
        directory_pin objects_pin(base / "objects");
        auto set_ticket = llama_storage::shared_workspace().try_acquire(24ull * 1024 * 1024);
        if (!set_ticket) return;
        std::set<std::string> keep_nodes, keep_pack_paths;
        std::map<std::string, pack_info> known_packs; // Relative path carries the privacy namespace.
        std::vector<std::string> head_nodes;
        std::vector<llama_storage::workspace_ticket> node_tickets;
        auto admit_node = [&](const std::string & id) {
            const uint64_t bytes = bounded_file_size(base / "nodes" / (id + ".json"), max_manifest_bytes);
            const uint64_t blocks = std::min<uint64_t>(max_blocks, bytes / 64);
            auto ticket = llama_storage::shared_workspace().try_acquire(chain_metadata_ticket_bytes(bytes, blocks));
            if (!ticket) throw std::runtime_error("chain collector metadata workspace exhausted");
            return std::move(ticket);
        };
        size_t head_count = 0;
        std::error_code ec;
        for (fs::directory_iterator it(base / "heads", ec), end; it != end; it.increment(ec)) {
            if (ec) return;
            if (++head_count > 256) return; // Bounded live-head/path catalog.
            const auto path = it->path();
            const auto leaf = path.filename().u8string();
            if (leaf.size() != 69 || leaf.substr(64) != ".json" || !is_hex64(leaf.substr(0, 64))) return;
            std::string bytes;
            if (!read_file_bounded(path, bytes, 8192)) return;
            const auto value = json::parse(bytes);
            if (!value.is_object() || value.value("schema", 0) != 1) return;
            const identity owner = parse_identity(value.at("identity"));
            const std::string branch = value.at("branch_id").get<std::string>();
            const auto checked = load_head(base, owner, branch);
            if (checked != value) return;
            const std::string current = value.at("node_id").get<std::string>();
            const std::string previous = value.value("previous_node_id", std::string());
            if (!is_hex64(current) || (!previous.empty() && !is_hex64(previous))) return;
            head_nodes.push_back(current);
            if (!previous.empty()) head_nodes.push_back(previous);
        }
        if (ec) return;

        // Validate all head targets first. A corrupt current/fallback node
        // aborts collection, so this routine never destroys the only recoverable
        // state after metadata damage.
        for (const auto & id : head_nodes) {
            auto ticket = admit_node(id);
            uint64_t metadata_bytes = 0;
            const node value = read_node(base, id, metadata_bytes);
            keep_nodes.insert(id);
            for (const auto & pack : value.packs) {
                if (keep_pack_paths.size() >= 65536) return;
                keep_pack_paths.insert(pack.second.relative_path);
            }
        }

        // Build a deletion catalog only from nodes whose filename hash and
        // embedded schema both authenticate. Unknown/foreign nodes remain.
        std::map<std::string, node> valid_nodes;
        for (fs::directory_iterator it(base / "nodes", ec), end; it != end; it.increment(ec)) {
            if (ec) return;
            const auto leaf = it->path().filename().u8string();
            if (leaf.size() != 69 || leaf.substr(64) != ".json" || !is_hex64(leaf.substr(0, 64))) continue;
            const std::string id = leaf.substr(0, 64);
            try {
                node_tickets.emplace_back(admit_node(id));
                uint64_t metadata_bytes = 0;
                node value = read_node(base, id, metadata_bytes);
                for (const auto & pack : value.packs) {
                    const auto inserted = known_packs.emplace(pack.second.relative_path, pack.second);
                    if (!inserted.second && (
                            descriptor_json(inserted.first->second.descriptor) != descriptor_json(pack.second.descriptor) ||
                            inserted.first->second.owner_conversation != pack.second.owner_conversation ||
                            inserted.first->second.shareable != pack.second.shareable ||
                            inserted.first->second.shareable_prefix_hash != pack.second.shareable_prefix_hash)) return;
                }
                valid_nodes.emplace(id, std::move(value));
            } catch (...) {
                // An unparseable hash-named node could refer to unknown packs;
                // retain everything rather than guessing its reachability.
                return;
            }
        }
        if (ec) return;

        std::set<std::string> reclaimed_packs;
        llama_storage::stream_options stream_options;
        stream_options.cache_root = base.u8string();
        for (const auto & item : known_packs) {
            if (keep_pack_paths.count(item.first)) continue;
            const auto & pack = item.second;
            const auto path = pack_path(base, pack.relative_path);
            try {
                directory_pin pack_dir(path.parent_path());
                fs::path native_path = path; native_path.make_preferred();
                // Keep an immutable read pin while the ordinary verified
                // reader validates the framed stream. DELETE is acquired only
                // after verification so the stream reader can open its handle.
                HANDLE verified_file = CreateFileW(native_path.c_str(), GENERIC_READ | FILE_READ_ATTRIBUTES,
                        FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
                if (verified_file == INVALID_HANDLE_VALUE) continue;
                FILE_ATTRIBUTE_TAG_INFO tag{};
                if (!GetFileInformationByHandleEx(verified_file, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                        (tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
                    CloseHandle(verified_file); continue;
                }
                bool verified = false;
                try {
                    auto reader = stream_reader::open(native_path.u8string(), pack.descriptor, stream_options);
                    reader->verify_all();
                    reader->cancel_and_drain();
                    verified = true;
                } catch (...) {}
                if (verified) {
                    HANDLE file = CreateFileW(native_path.c_str(), GENERIC_READ | DELETE | FILE_READ_ATTRIBUTES,
                            FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
                    if (file != INVALID_HANDLE_VALUE) {
                        BY_HANDLE_FILE_INFORMATION original_info{}, delete_info{};
                        const bool same_object = GetFileInformationByHandle(verified_file, &original_info) &&
                                GetFileInformationByHandle(file, &delete_info) &&
                                original_info.dwVolumeSerialNumber == delete_info.dwVolumeSerialNumber &&
                                original_info.nFileIndexHigh == delete_info.nFileIndexHigh &&
                                original_info.nFileIndexLow == delete_info.nFileIndexLow;
                        if (same_object) {
                            FILE_DISPOSITION_INFO disposition{TRUE};
                            if (SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition)))
                                reclaimed_packs.insert(item.first);
                        }
                        CloseHandle(file);
                    }
                }
                CloseHandle(verified_file);
            } catch (...) {
                // Keep unreadable, foreign, reparse, or pinned objects.
            }
        }

        for (const auto & item : valid_nodes) {
            if (keep_nodes.count(item.first)) continue;
            bool packs_reclaimed_or_live = true;
            for (const auto & pack : item.second.packs) {
                if (!keep_pack_paths.count(pack.second.relative_path) &&
                        !reclaimed_packs.count(pack.second.relative_path)) {
                    packs_reclaimed_or_live = false;
                    break;
                }
            }
            if (!packs_reclaimed_or_live) continue;
            const fs::path path = base / "nodes" / (item.first + ".json");
            fs::path native_path = path; native_path.make_preferred();
            HANDLE file = CreateFileW(native_path.c_str(), GENERIC_READ | DELETE | FILE_READ_ATTRIBUTES,
                    FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (file == INVALID_HANDLE_VALUE) continue;
            FILE_ATTRIBUTE_TAG_INFO tag{};
            LARGE_INTEGER size{};
            bool valid = GetFileInformationByHandleEx(file, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                    !(tag.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) &&
                    GetFileSizeEx(file, &size) && size.QuadPart >= 0 && uint64_t(size.QuadPart) <= max_manifest_bytes;
            std::string bytes;
            if (valid) {
                bytes.resize(static_cast<size_t>(size.QuadPart));
                size_t offset = 0;
                while (offset < bytes.size()) {
                    DWORD got = 0;
                    const DWORD ask = static_cast<DWORD>(std::min<size_t>(bytes.size() - offset, 1u << 20));
                    if (!ReadFile(file, bytes.data() + offset, ask, &got, nullptr) || !got) { valid = false; break; }
                    offset += got;
                }
            }
            if (valid && sha256(bytes) == item.first) {
                try { (void)parse_node(json::parse(bytes)); }
                catch (...) { valid = false; }
            } else valid = false;
            if (valid) {
                FILE_DISPOSITION_INFO disposition{TRUE};
                (void)SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition));
            }
            CloseHandle(file);
        }
    } catch (...) {
        // Collection is optional and fail-closed; no metadata error changes a
        // committed branch head or authorizes deletion of an unknown object.
    }
#else
    (void)base; // No unlink without a platform-specific held-handle proof.
#endif
}

bool same_model_scope(const identity & a, const identity & b) {
    return a.profile_id == b.profile_id && a.model_id == b.model_id && a.config_id == b.config_id;
}

bool same_identity(const identity & a, const identity & b) {
    return same_model_scope(a, b) && a.conversation_id == b.conversation_id;
}

resolved_chain resolve_chain(const fs::path & base, const identity & expected,
        const std::string & branch, const std::string & head, const options & opt,
        bool require_private_head = true) {
    require(is_hex64(head), "invalid chain head node id");
    require(safe_component(expected.profile_id) && safe_component(expected.model_id) && safe_component(expected.config_id) &&
            expected.conversation_id.size() <= max_identity_bytes && expected.conversation_id.find('\0') == std::string::npos &&
            (expected.conversation_id.empty() ? branch == "shared" : true) && safe_component(branch),
            "chain read identity is empty or exceeds bounds");
    uint64_t metadata_bytes = 0;
    node current = read_node(base, head, metadata_bytes);
    require(same_model_scope(current.owner, expected), "chain head model/profile/config mismatch");
    if (require_private_head) {
        require(same_identity(current.owner, expected) && current.branch == branch,
                "chain head scope/branch mismatch");
    } else if (current.owner.conversation_id != expected.conversation_id) {
        require(current.shareable && current.owner.conversation_id.empty(), "chain parent is private to another conversation");
    }
    require(current.block_bytes == opt.block_bytes && current.logical_bytes <= opt.maximum_logical_bytes,
            "chain node geometry/size exceeds reader limits");
    resolved_chain result;
    result.info.node_id = head;
    result.info.parent_node_id = current.parent;
    result.info.prefix_hash = current.prefix_hash;
    result.info.logical_bytes = current.logical_bytes;
    result.info.block_bytes = current.block_bytes;
    result.info.block_count = current.block_count;
    result.info.chain_depth = current.chain_depth ? current.chain_depth :
            chain_depth_for_writer(base, head, opt.maximum_chain_depth);
    result.info.user_metadata = current.user_metadata;
    result.owner = current.owner;
    result.branch = current.branch;
    result.shareable = current.shareable;
    result.compression_format = current.compression_format;
    result.blocks = current.blocks;
    result.packs = current.packs;
    result.shareable_ancestors = current.shareable_ancestors;
    if (current.shareable) result.shareable_ancestors.insert(current.prefix_hash);
    if (current.segment_boundaries) {
        result.logical_offsets.reserve(result.blocks.size() + 1);
        result.logical_offsets.push_back(0);
    }
    uint64_t logical_offset = 0;
    for (size_t i = 0; i < result.blocks.size(); ++i) {
        const auto & ref = result.blocks[i];
        const uint64_t remaining = current.logical_bytes - logical_offset;
        require(ref.bytes <= remaining && (current.segment_boundaries ||
                ref.bytes == std::min(current.block_bytes, remaining)) && result.packs.count(ref.pack_id),
                "resolved block length or pack is invalid");
        logical_offset += ref.bytes;
        if (current.segment_boundaries) result.logical_offsets.push_back(logical_offset);
        const auto & pack = result.packs.at(ref.pack_id);
        require(ref.pack_offset <= pack.descriptor.logical_bytes && ref.stored_bytes <= pack.descriptor.logical_bytes - ref.pack_offset,
                "resolved block exceeds pack bounds");
    }
    require(logical_offset == current.logical_bytes, "resolved blocks do not cover the logical stream");
    return result;
}

std::string publish_node(const fs::path & base, const node & value) {
    const std::string bytes = node_json(value).dump();
    require(bytes.size() <= max_manifest_bytes, "chain node manifest exceeds metadata limit");
    const std::string id = sha256(bytes);
    const fs::path path = base / "nodes" / (id + ".json");
    if (fs::exists(path)) {
        std::string existing;
        require(read_file_bounded(path, existing, max_manifest_bytes) && existing == bytes,
                "content-addressed chain node collision or corruption");
    } else {
        write_file_atomic(path, bytes, false);
    }
    return id;
}

void publish_head(const fs::path & base, const identity & id, const std::string & branch,
        const std::string & new_node, const std::string & previous_node) {
    json payload = {{"schema", 1}, {"identity", identity_json(id)}, {"branch_id", branch},
        {"node_id", new_node}, {"previous_node_id", previous_node}};
    payload["sha256"] = sha256(payload.dump());
    write_file_atomic(base / "heads" / (head_key(id, branch) + ".json"), payload.dump(), true);
}

uint64_t tree_bytes(const fs::path & base) {
    uint64_t total = 0;
    std::error_code ec;
        for (fs::recursive_directory_iterator it(base, fs::directory_options::none, ec), end; it != end; it.increment(ec)) {
        if (ec) return UINT64_MAX;
        const auto status = it->symlink_status(ec);
        if (ec || fs::is_symlink(status)) return UINT64_MAX;
        if (fs::is_directory(status)) {
#if defined(_WIN32)
            try { directory_pin pin(it->path()); } catch (...) { return UINT64_MAX; }
#endif
            continue;
        }
        if (!fs::is_regular_file(status)) return UINT64_MAX;
        uint64_t size = 0;
        try { size = bounded_file_size(it->path(), UINT64_MAX); }
        catch (...) { return UINT64_MAX; }
        if (size > UINT64_MAX - total) return UINT64_MAX;
        total += size;
    }
    if (ec) return UINT64_MAX;
    return total;
}

} // namespace

bool head_exists(const std::string & root, const identity & expected,
        const std::string & branch) {
    require(safe_component(expected.profile_id) && safe_component(expected.model_id) &&
            safe_component(expected.config_id) && expected.conversation_id.size() <= max_identity_bytes &&
            expected.conversation_id.find('\0') == std::string::npos &&
            (expected.conversation_id.empty() ? branch == "shared" : true) && safe_component(branch),
            "chain head hint identity is empty or exceeds bounds");
    const auto store = chain_store_path(root);
    const auto base = scope_path(store, expected);
    const auto heads = base / "heads";
    const auto path = heads / (head_key(expected, branch) + ".json");
    const auto present = [](const fs::path & value, fs::file_type wanted, const char * message) {
        std::error_code ec;
        const auto status = fs::symlink_status(value, ec);
        if (ec == std::errc::no_such_file_or_directory || status.type() == fs::file_type::not_found)
            return false;
        require(!ec && !fs::is_symlink(status) && status.type() == wanted, message);
        return true;
    };
    if (!present(store, fs::file_type::directory, "chain store root is not an owned directory")) return false;
    if (!present(base, fs::file_type::directory, "chain scope is not an owned directory")) return false;
    if (!present(heads, fs::file_type::directory, "chain heads path is not an owned directory")) return false;
    return present(path, fs::file_type::regular, "chain head is not an owned regular file");
}

struct writer::impl {
    fs::path store_root;
    fs::path base;
    identity owner;
    std::string branch;
    std::string parent;
    std::string expected_head;
    std::string parent_prefix;
    std::string prefix;
    std::string published_parent;
    std::string published_parent_prefix;
    uint32_t published_depth = 1;
    uint64_t logical_bytes = 0;
    options opt;
    bool shareable = false;
    std::string user_metadata;
    uint64_t received = 0;
    uint64_t block_index = 0;
    uint64_t reserved_blocks = 0;
    bool segmented = false;
    size_t block_filled = 0;
    std::vector<unsigned char> block_buffer;
    std::vector<unsigned char> compressed_buffer;
    llama_storage::workspace_ticket block_ticket;
    llama_storage::workspace_ticket compression_ticket;
    llama_storage::workspace_ticket metadata_ticket;
    resolved_chain parent_chain;
    bool has_parent = false;
    std::unordered_map<std::string, block_ref> reusable;
    std::map<uint64_t, block_ref> overrides;
    std::map<std::string, pack_info> new_packs;
    std::unique_ptr<scope_lock> writer_lock;
#if defined(_WIN32)
    std::vector<std::unique_ptr<directory_pin>> directory_pins;
#endif
    std::unique_ptr<stream_writer> pack_writer;
    std::string pending_pack_path;
    uint64_t pack_written = 0;
    std::string new_pack_id;
    uint64_t new_pack_physical_bytes = 0;
    llama_storage::stream_metrics new_pack_metrics;
    bool borrowed = false;
    size_t borrowed_capacity = 0;
    bool finished = false;
    bool cancelled = false;

    impl(const std::string & root, const identity & id, const std::string & branch_id,
            const std::string & parent_id, const std::string & expected_head_id,
            const std::string & expected_parent_hash, const std::string & prefix_hash,
            uint64_t bytes, const options & input_options, bool shareable_value,
            const std::string & metadata_value)
        : owner(id), branch(branch_id), parent(parent_id), expected_head(expected_head_id),
          parent_prefix(expected_parent_hash), prefix(prefix_hash), published_parent(parent_id),
          published_parent_prefix(expected_parent_hash), logical_bytes(bytes), opt(input_options),
          shareable(shareable_value), user_metadata(metadata_value) {
        require(safe_component(owner.profile_id) && safe_component(owner.model_id) && safe_component(owner.config_id) &&
                safe_component(branch), "chain writer identity is empty or exceeds bounds");
        require((shareable && owner.conversation_id.empty() && branch == "shared") ||
                (!shareable && safe_component(owner.conversation_id)), "shareable chain nodes must be explicitly conversation-free roots");
        require(is_hex64(prefix) && logical_bytes && logical_bytes <= opt.maximum_logical_bytes &&
                opt.maximum_logical_bytes && opt.maximum_storage_bytes >= 8192 &&
                user_metadata.size() <= 64 * 1024 &&
                opt.block_bytes >= 65536 && opt.block_bytes <= 64ull * 1024 * 1024 &&
                !(opt.block_bytes & (opt.block_bytes - 1)), "chain writer size/hash metadata is invalid");
        require(opt.maximum_chain_depth && opt.maximum_chain_depth <= max_chain_nodes, "chain depth option exceeds hard bound");
        require(opt.compression_level <= 9, "chain compression level exceeds bound");
        require((parent.empty() ? parent_prefix.empty() : (is_hex64(parent) && is_hex64(parent_prefix))) &&
                (expected_head.empty() || is_hex64(expected_head)),
                "chain parent/head identity is invalid");
        store_root = chain_store_path(root);
        base = scope_path(store_root, owner);
        fs::create_directories(base / "nodes");
        fs::create_directories(base / "heads");
        fs::create_directories(base / "objects");
#if defined(_WIN32)
        directory_pins.emplace_back(std::make_unique<directory_pin>(store_root));
        directory_pins.emplace_back(std::make_unique<directory_pin>(base));
        directory_pins.emplace_back(std::make_unique<directory_pin>(base / "nodes"));
        directory_pins.emplace_back(std::make_unique<directory_pin>(base / "heads"));
        directory_pins.emplace_back(std::make_unique<directory_pin>(base / "objects"));
#endif
        writer_lock = std::make_unique<scope_lock>(base / "writer.lock", true);
        collect_unreferenced(base);
        require(head_node(base, owner, branch) == expected_head, "chain branch head changed before writer start");
        const uint64_t current_blocks = logical_bytes / opt.block_bytes + (logical_bytes % opt.block_bytes != 0);
        require(current_blocks <= max_blocks, "chain block count exceeds bounded manifest capacity");
        reserved_blocks = std::min<uint64_t>(max_blocks,
                current_blocks + (opt.segment_boundaries ? reserved_segment_blocks : 0));
        const uint64_t estimated_current_node_bytes = 4096 + reserved_blocks * 256;
        uint64_t parent_node_bytes = 0;
        if (!parent.empty()) parent_node_bytes = bounded_file_size(base / "nodes" / (parent + ".json"), max_manifest_bytes);
        const uint64_t metadata_blocks = std::min<uint64_t>(max_blocks,
                std::max<uint64_t>(reserved_blocks, parent_node_bytes / 64));
        auto metadata_memory = llama_storage::shared_workspace().try_acquire(
                chain_metadata_ticket_bytes(std::max(parent_node_bytes, estimated_current_node_bytes), metadata_blocks));
        if (!metadata_memory) throw std::runtime_error("chain ancestry workspace admission failed");
        metadata_ticket = std::move(metadata_memory);
        if (!parent.empty()) {
            parent_chain = resolve_chain(base, owner, branch, parent, opt, false);
            require(parent_chain.info.prefix_hash == parent_prefix && parent_chain.info.block_bytes == opt.block_bytes,
                    "chain parent prefix or block geometry mismatch");
            if (parent_chain.owner.conversation_id != owner.conversation_id) {
                require(parent_chain.shareable && parent_chain.owner.conversation_id.empty(), "private chain parent crosses conversations");
            }
            has_parent = true;
            const uint32_t parent_depth = chain_depth_for_writer(base, parent, opt.maximum_chain_depth);
            if (parent_depth >= opt.maximum_chain_depth) {
                // Keep the verified parent as the block-reuse source while
                // publishing a self-contained node with a fresh bounded lineage.
                published_parent.clear();
                published_parent_prefix.clear();
                published_depth = 1;
            } else {
                published_depth = parent_depth + 1;
            }
            for (size_t i = 0; i < parent_chain.blocks.size(); ++i) {
                const auto & ref = parent_chain.blocks[i];
                const std::string key = ref.sha + ":" + std::to_string(ref.bytes);
                reusable.emplace(key, ref);
            }
        }
        auto memory = llama_storage::shared_workspace().try_acquire(opt.block_bytes);
        if (!memory) throw std::runtime_error("chain block workspace admission failed");
        block_ticket = std::move(memory);
        block_buffer.resize(static_cast<size_t>(opt.block_bytes));
        if (opt.compress_blocks) {
            // One extra block-sized scratch: a compressed block is staged there
            // while the original logical bytes remain intact for hashing.
            auto compression_memory = llama_storage::shared_workspace().try_acquire(opt.block_bytes);
            if (!compression_memory) throw std::runtime_error("chain compression workspace admission failed");
            compression_ticket = std::move(compression_memory);
            compressed_buffer.resize(static_cast<size_t>(opt.block_bytes));
        }
    }

    void ensure_pack_writer() {
        if (pack_writer) return;
        const fs::path pack_dir = object_directory(base, owner, shareable, prefix);
        fs::create_directories(pack_dir);
#if defined(_WIN32)
        directory_pins.emplace_back(std::make_unique<directory_pin>(pack_dir));
#endif
        pending_pack_path = (pack_dir / ("pending-" + nonce() + ".bin")).u8string();
        auto stream_options = opt.stream;
        if (stream_options.cache_root.empty()) stream_options.cache_root = base.u8string();
        stream_options.logical_bytes = llama_storage::unknown_logical_bytes;
        stream_options.maximum_logical_bytes = logical_bytes;
        stream_options.integrity_chunk_bytes = opt.block_bytes;
        pack_writer = stream_writer::create(pending_pack_path, stream_options);
    }

    void accept_block(size_t bytes) {
        require(block_index < reserved_blocks, "chain block count exceeds admitted workspace");
        const std::string hash = block_sha256(block_buffer.data(), bytes, opt.stream.abort, opt.stream.abort_data);
        const std::string key = hash + ":" + std::to_string(bytes);
        auto found = reusable.find(key);
        if (found != reusable.end()) {
            if (!has_parent || block_index >= parent_chain.blocks.size() ||
                    parent_chain.blocks[static_cast<size_t>(block_index)].sha != hash ||
                    parent_chain.blocks[static_cast<size_t>(block_index)].bytes != bytes) {
                overrides.emplace(block_index, found->second);
            }
        } else {
            ensure_pack_writer();
            block_ref ref;
            ref.pack_offset = pack_written;
            ref.bytes = bytes;
            ref.stored_bytes = bytes;
            ref.sha = hash;
            // Final pack id is assigned after the stream root is known.
            ref.pack_id = "@current";
            if (opt.compress_blocks && compressed_buffer.size() >= bytes) {
                mz_ulong compressed = mz_ulong(compressed_buffer.size());
                const int status = mz_compress2(compressed_buffer.data(), &compressed,
                        block_buffer.data(), mz_ulong(bytes), int(opt.compression_level));
                // Keep the compressed form only when it is strictly smaller;
                // an incompressible block retains its exact bytes.
                if (status == MZ_OK && compressed < bytes) {
                    pack_writer->append(compressed_buffer.data(), size_t(compressed));
                    ref.stored_bytes = uint64_t(compressed);
                    ref.codec = block_codec_deflate;
                }
            }
            if (ref.codec == block_codec_none) pack_writer->append(block_buffer.data(), bytes);
            pack_written += ref.stored_bytes;
            overrides.emplace(block_index, std::move(ref));
            reusable.emplace(key, overrides.at(block_index));
        }
        ++block_index;
        block_filled = 0;
    }

    void begin_segment() {
        if (!opt.segment_boundaries || !block_filled) return;
        require(!finished && !cancelled && !borrowed, "chain writer cannot split a borrowed or closed block");
        const uint64_t remaining = logical_bytes - received;
        const uint64_t minimum_tail_blocks = remaining / opt.block_bytes + (remaining % opt.block_bytes != 0);
        if (block_index + 1 + minimum_tail_blocks > reserved_blocks) return;
        segmented = true;
        accept_block(block_filled);
    }

    void append(const void * data, size_t bytes) {
        require(data || !bytes, "null chain writer input");
        const auto * input = static_cast<const unsigned char *>(data);
        while (bytes) {
            const auto borrowed_buffer = acquire();
            const size_t n = std::min(bytes, borrowed_buffer.capacity);
            std::memcpy(borrowed_buffer.data, input, n);
            commit(n);
            input += n;
            bytes -= n;
        }
    }

    llama_storage::mutable_buffer acquire() {
        require(!finished && !cancelled && !borrowed, "chain writer buffer is already borrowed or closed");
        require(received < logical_bytes, "chain writer is already at its declared length");
        const size_t capacity = static_cast<size_t>(std::min<uint64_t>(
                opt.block_bytes - block_filled, logical_bytes - received));
        require(capacity > 0, "chain writer has no input capacity");
        borrowed = true;
        borrowed_capacity = capacity;
        return {block_buffer.data() + block_filled, capacity};
    }

    void commit(size_t bytes) {
        require(borrowed && bytes <= borrowed_capacity, "chain writer buffer commit is invalid");
        borrowed = false;
        borrowed_capacity = 0;
        block_filled += bytes;
        received += bytes;
        if (block_filled == opt.block_bytes || received == logical_bytes) accept_block(block_filled);
    }

    node_info finish() {
        require(!opt.stream.abort || !opt.stream.abort(opt.stream.abort_data),
                "chain generation cancelled before publication work");
        require(!finished && !cancelled && !borrowed && received == logical_bytes && block_filled == 0,
                "chain writer received an incomplete full snapshot");
        pack_info current_pack;
        if (pack_writer) {
            const auto saved = pack_writer->finish();
            current_pack.id = hex_root(saved.root) + "-" + std::to_string(saved.logical_bytes);
            const std::string object_subdir = shareable ? ("shared-" + prefix) : ("private-" + sha256(owner.conversation_id));
            current_pack.relative_path = "objects/" + object_subdir + "/" + current_pack.id + ".bin";
            current_pack.descriptor = saved;
            current_pack.owner_conversation = owner.conversation_id;
            current_pack.shareable = shareable;
            current_pack.shareable_prefix_hash = shareable ? prefix : std::string();
            new_pack_physical_bytes = saved.physical_bytes;
            new_pack_metrics = saved.metrics;
            const auto final_path = pack_path(base, current_pack.relative_path);
            if (fs::exists(final_path)) {
                file_pin existing_pin(final_path);
                auto read_options = opt.stream;
                if (read_options.cache_root.empty()) read_options.cache_root = base.u8string();
                read_options.maximum_logical_bytes = logical_bytes;
                auto existing = stream_reader::open(final_path.u8string(), saved, read_options);
                existing->verify_all();
                existing->cancel_and_drain();
                pack_writer->cancel_and_drain();
                pack_writer.reset();
            } else {
                pack_writer->publish_as(final_path.u8string());
                pack_writer.reset();
            }
            new_packs.emplace(current_pack.id, current_pack);
            for (auto & entry : overrides) if (entry.second.pack_id == "@current") entry.second.pack_id = current_pack.id;
            reusable.clear();
        }

        node value;
        value.owner = owner;
        value.branch = branch;
        value.shareable = shareable;
        value.parent = published_parent;
        value.parent_prefix_hash = published_parent_prefix;
        value.prefix_hash = prefix;
        value.user_metadata = user_metadata;
        value.logical_bytes = logical_bytes;
        value.block_bytes = opt.block_bytes;
        value.block_count = block_index;
        value.segment_boundaries = segmented;
        value.chain_depth = published_depth;
        value.blocks.resize(static_cast<size_t>(value.block_count));
        if (has_parent) {
            value.shareable_ancestors = parent_chain.shareable_ancestors;
            if (parent_chain.shareable) value.shareable_ancestors.insert(parent_prefix);
            value.packs = parent_chain.packs;
            for (size_t i = 0; i < std::min(parent_chain.blocks.size(), value.blocks.size()); ++i)
                value.blocks[i] = parent_chain.blocks[i];
        }
        for (const auto & pack : new_packs) value.packs[pack.first] = pack.second;
        if (shareable) value.shareable_ancestors.insert(prefix);
        for (const auto & over : overrides) {
            require(over.first < value.blocks.size(), "chain override index exceeds current generation");
            value.blocks[static_cast<size_t>(over.first)] = over.second;
        }
        std::map<std::string, pack_info> used_packs;
        uint64_t logical_offset = 0;
        for (size_t i = 0; i < value.blocks.size(); ++i) {
            auto & ref = value.blocks[i];
            const uint64_t remaining = logical_bytes - logical_offset;
            require(ref.bytes && ref.bytes <= std::min(opt.block_bytes, remaining) &&
                    (segmented || ref.bytes == std::min(opt.block_bytes, remaining)),
                    "new full snapshot has a block without exact parent/new data");
            logical_offset += ref.bytes;
            const auto pack = value.packs.find(ref.pack_id);
            if (pack == value.packs.end()) throw std::runtime_error("new full snapshot references a pack without metadata");
            used_packs.emplace(pack->first, pack->second);
        }
        require(logical_offset == logical_bytes, "new full snapshot does not cover its declared length");
        value.packs = std::move(used_packs);
        if (published_parent.empty()) {
            for (size_t i = 0; i < value.blocks.size(); ++i)
                value.overrides.emplace(i, value.blocks[i]);
        } else {
            value.overrides = std::move(overrides);
        }
        // Record the payload format in the node header: schema 3 whenever this
        // writer may emit compressed blocks or reuses one from a parent pack.
        // The prefix hash above is independent of the payload representation.
        value.compression_format = opt.compress_blocks;
        for (const auto & ref : value.blocks)
            if (ref.codec != block_codec_none) value.compression_format = true;
        const std::string id = publish_node(base, value);
        const std::string old_head = head_node(base, owner, branch);
        require(old_head == expected_head, "chain branch head changed during writer execution");
        const uint64_t used = tree_bytes(store_root);
        require(used <= opt.maximum_storage_bytes &&
                opt.preexisting_storage_bytes <= opt.maximum_storage_bytes - used &&
                8192 <= opt.maximum_storage_bytes - used - opt.preexisting_storage_bytes,
                "chain storage quota admission refused before head publication");
        require(!opt.stream.abort || !opt.stream.abort(opt.stream.abort_data),
                "chain generation cancelled before atomic head publication");
        publish_head(base, owner, branch, id, expected_head);
        collect_unreferenced(base);
        finished = true;
        block_ticket.reset();
        compression_ticket.reset();
        writer_lock.reset();
        uint64_t reachable_bytes = 0;
        for (const auto & pack : value.packs) {
            require(pack.second.descriptor.physical_bytes <= UINT64_MAX - reachable_bytes, "chain physical size overflow");
            reachable_bytes += pack.second.descriptor.physical_bytes;
        }
        node_info result{id, published_parent, prefix, logical_bytes, opt.block_bytes, value.block_count};
        result.chain_depth = published_depth;
        result.reachable_pack_bytes = reachable_bytes;
        result.new_pack_bytes = new_pack_physical_bytes;
        result.pack_metrics = new_pack_metrics;
        result.user_metadata = user_metadata;
        parent_chain = {};
        reusable.clear();
        overrides.clear();
        value = node{};
        new_packs.clear();
        block_buffer.clear();
        block_buffer.shrink_to_fit();
        metadata_ticket.reset();
        return result;
    }

    void cancel() noexcept {
        if (cancelled || finished) return;
        cancelled = true;
        if (pack_writer) pack_writer->cancel_and_drain();
        pack_writer.reset();
        block_ticket.reset();
        compression_ticket.reset();
        metadata_ticket.reset();
        writer_lock.reset();
    }
};

writer::writer(std::unique_ptr<impl> state) : state(std::move(state)) {}
writer::~writer() { if (state) state->cancel(); }
std::unique_ptr<writer> writer::create(const std::string & root, const identity & owner,
        const std::string & branch, const std::string & parent, const std::string & expected_head,
        const std::string & expected_parent_prefix_hash, const std::string & current_prefix_hash,
        uint64_t logical_bytes, const options & opt, bool shareable_prefix, const std::string & user_metadata) {
    return std::unique_ptr<writer>(new writer(std::make_unique<impl>(root, owner, branch, parent,
            expected_head, expected_parent_prefix_hash, current_prefix_hash, logical_bytes, opt, shareable_prefix, user_metadata)));
}
void writer::append(const void * data, size_t bytes) { state->append(data, bytes); }
llama_storage::mutable_buffer writer::acquire_buffer() { return state->acquire(); }
void writer::begin_segment() { state->begin_segment(); }
bool writer::pin_staging(llama_storage::staging_register_callback, llama_storage::staging_unregister_callback) { return false; }
void writer::commit_buffer(size_t bytes) { state->commit(bytes); }
node_info writer::finish_and_publish() { return state->finish(); }
void writer::cancel_and_drain() noexcept { if (state) state->cancel(); }

namespace {
void accumulate(stream_metrics & total, const stream_metrics & value) noexcept {
    total.read_bytes += value.read_bytes;
    total.read_unique_bytes += value.read_unique_bytes;
    total.read_reread_bytes += value.read_reread_bytes;
    total.io_requests += value.io_requests;
    total.io_completion_packets += value.io_completion_packets;
    total.io_job_callbacks += value.io_job_callbacks;
    total.workspace_peak_bytes = std::max(total.workspace_peak_bytes, value.workspace_peak_bytes);
    total.io_peak_outstanding = std::max(total.io_peak_outstanding, value.io_peak_outstanding);
    total.total_ms += value.total_ms;
    total.read_io_ms += value.read_io_ms;
    total.hash_wait_ms += value.hash_wait_ms;
    total.verify_ms += value.verify_ms;
    total.copy_ms += value.copy_ms;
    if (std::isfinite(value.hash_cpu_ms)) {
        if (!std::isfinite(total.hash_cpu_ms)) total.hash_cpu_ms = value.hash_cpu_ms;
        else total.hash_cpu_ms += value.hash_cpu_ms;
    }
    if (value.io_mode != 0 && total.io_mode == 0) total.io_mode = value.io_mode;
    if (value.io_block_bytes != 0) total.io_block_bytes = std::max(total.io_block_bytes, value.io_block_bytes);
    if (value.io_queue_depth != 0) total.io_queue_depth = std::max(total.io_queue_depth, value.io_queue_depth);
    if (value.profile.volume_id[0] && !total.profile.volume_id[0]) total.profile = value.profile;
    total.staging_pin_attempted = total.staging_pin_attempted || value.staging_pin_attempted;
    total.staging_pin_succeeded = total.staging_pin_succeeded || value.staging_pin_succeeded;
    total.staging_pin_fallback = total.staging_pin_fallback || value.staging_pin_fallback;
    total.staging_pin_ms += value.staging_pin_ms;
    total.staging_pinned_bytes = std::max(total.staging_pinned_bytes, value.staging_pinned_bytes);
    total.prefetch_scheduled_leaves += value.prefetch_scheduled_leaves;
    total.prefetch_no_slot_events += value.prefetch_no_slot_events;
    total.prefetch_busy_at_refusal_max = std::max(total.prefetch_busy_at_refusal_max, value.prefetch_busy_at_refusal_max);
    total.prefetch_view_reclaimed_slots += value.prefetch_view_reclaimed_slots;
    total.prime_no_slot_events += value.prime_no_slot_events;
    total.slot_wait_ms += value.slot_wait_ms;
    total.slot_wait_events += value.slot_wait_events;
    total.verified_leaf_wait_ms += value.verified_leaf_wait_ms;
    total.verified_leaf_wait_events += value.verified_leaf_wait_events;
    total.setup_ms += value.setup_ms;
    total.setup_profile_lookup_ms += value.setup_profile_lookup_ms;
    total.setup_open_validate_ms += value.setup_open_validate_ms;
    total.setup_path_pin_ms += value.setup_path_pin_ms;
    total.setup_queue_create_ms += value.setup_queue_create_ms;
    total.setup_frame_io_ms += value.setup_frame_io_ms;
    total.setup_table_verify_ms += value.setup_table_verify_ms;
    total.setup_worker_start_ms += value.setup_worker_start_ms;
    total.hash_leaf_work_wall_sum_ms += value.hash_leaf_work_wall_sum_ms;
    if (value.metadata_io_mode != 0 && total.metadata_io_mode == 0) total.metadata_io_mode = value.metadata_io_mode;
    total.metadata_buffered_attempted = total.metadata_buffered_attempted || value.metadata_buffered_attempted;
    total.metadata_buffered_succeeded = total.metadata_buffered_succeeded || value.metadata_buffered_succeeded;
    total.metadata_buffered_read_bytes += value.metadata_buffered_read_bytes;
}
}

struct reader::impl {
    fs::path base;
    identity expected;
    std::string branch;
    options opt;
    resolved_chain chain;
    node_info details;
    llama_storage_chain::descriptor chain_descriptor;
    llama_storage::workspace_ticket buffer_ticket;
    llama_storage::workspace_ticket metadata_ticket;
    llama_storage::workspace_ticket verified_ticket;
    std::unique_ptr<scope_lock> reader_lock;
#if defined(_WIN32)
    std::vector<std::unique_ptr<directory_pin>> directory_pins;
#endif
    std::map<std::string, std::unique_ptr<file_pin>> pack_pins;
    std::vector<unsigned char> block_buffer;
    std::vector<unsigned char> compressed_buffer;
    std::vector<unsigned char> verified_bitmap;
    llama_storage::workspace_ticket compression_ticket;
    size_t cached_block = SIZE_MAX;
    bool cache_valid = false;
    llama_storage::stream_metrics evicted_metrics;
    struct cached_reader { std::string id; std::unique_ptr<stream_reader> value; };
    std::list<cached_reader> readers;
    static constexpr size_t max_cached_readers = 2;
    bool cancelled = false;

    impl(const std::string & root, const identity & id, const std::string & branch_id,
            const std::string & node_id, const options & options_value)
        : expected(id), branch(branch_id), opt(options_value) {
        require(opt.block_bytes >= 65536 && opt.block_bytes <= 64ull * 1024 * 1024 &&
                !(opt.block_bytes & (opt.block_bytes - 1)), "chain reader block geometry is invalid");
        base = scope_path(chain_store_path(root), expected);
#if defined(_WIN32)
        directory_pins.emplace_back(std::make_unique<directory_pin>(base));
        directory_pins.emplace_back(std::make_unique<directory_pin>(base / "nodes"));
        directory_pins.emplace_back(std::make_unique<directory_pin>(base / "heads"));
#endif
        const uint64_t node_bytes = bounded_file_size(base / "nodes" / (node_id + ".json"), max_manifest_bytes);
        const uint64_t estimated_blocks = std::min<uint64_t>(max_blocks, node_bytes / 64);
        auto metadata_memory = llama_storage::shared_workspace().try_acquire(chain_metadata_ticket_bytes(node_bytes, estimated_blocks));
        if (!metadata_memory) throw std::runtime_error("chain ancestry workspace admission failed");
        metadata_ticket = std::move(metadata_memory);
        reader_lock = std::make_unique<scope_lock>(base / "writer.lock", false);
        chain = resolve_chain(base, expected, branch, node_id, opt);
        require(chain.info.block_bytes == opt.block_bytes, "chain reader block geometry differs from node");
        details = chain.info;
        chain_descriptor.node_id = chain.info.node_id;
        chain_descriptor.prefix_hash = chain.info.prefix_hash;
        chain_descriptor.logical_bytes = chain.info.logical_bytes;
        chain_descriptor.block_bytes = chain.info.block_bytes;
        chain_descriptor.block_count = chain.info.block_count;
        chain_descriptor.compression_format = chain.compression_format ? 1u : 0u;
        std::set<std::string> reachable;
        for (const auto & block : chain.blocks) reachable.insert(block.pack_id);
        for (const auto & pack_id : reachable) {
            const uint64_t size = chain.packs.at(pack_id).descriptor.physical_bytes;
            require(size <= UINT64_MAX - chain_descriptor.reachable_pack_bytes, "chain physical size overflow");
            chain_descriptor.reachable_pack_bytes += size;
            const auto path = pack_path(base, chain.packs.at(pack_id).relative_path);
#if defined(_WIN32)
            directory_pins.emplace_back(std::make_unique<directory_pin>(path.parent_path()));
#endif
            pack_pins.emplace(pack_id, std::make_unique<file_pin>(path));
        }
        reader_lock.reset();
        auto memory = llama_storage::shared_workspace().try_acquire(opt.block_bytes);
        if (!memory) throw std::runtime_error("chain reader block workspace admission failed");
        buffer_ticket = std::move(memory);
        block_buffer.resize(static_cast<size_t>(opt.block_bytes));
        if (chain.compression_format) {
            // Staging for one stored (compressed) block before it is inflated
            // into the logical block buffer.
            auto compression_memory = llama_storage::shared_workspace().try_acquire(opt.block_bytes);
            if (!compression_memory) throw std::runtime_error("chain reader compression workspace admission failed");
            compression_ticket = std::move(compression_memory);
            compressed_buffer.resize(static_cast<size_t>(opt.block_bytes));
        }
        const uint64_t bitmap_bytes = (chain.info.block_count + 7) / 8;
        auto verified_memory = llama_storage::shared_workspace().try_acquire(std::max<uint64_t>(bitmap_bytes, 1));
        if (!verified_memory) throw std::runtime_error("chain reader verified-block bitmap admission failed");
        verified_ticket = std::move(verified_memory);
        verified_bitmap.resize(static_cast<size_t>(bitmap_bytes), 0);
    }

    bool is_verified(size_t index) const {
        return (verified_bitmap.at(index >> 3) & static_cast<unsigned char>(1u << (index & 7))) != 0;
    }

    void set_verified(size_t index) {
        verified_bitmap.at(index >> 3) |= static_cast<unsigned char>(1u << (index & 7));
    }

    void decompress_block(const block_ref & ref) {
        mz_ulong output = mz_ulong(ref.bytes);
        const int status = mz_uncompress(block_buffer.data(), &output,
                compressed_buffer.data(), mz_ulong(ref.stored_bytes));
        require(status == MZ_OK && output == ref.bytes,
                "chain compressed block payload is corrupt or truncated");
    }

    stream_reader & open_pack(const std::string & id) {
        for (auto it = readers.begin(); it != readers.end(); ++it) {
            if (it->id == id) {
                readers.splice(readers.begin(), readers, it);
                return *readers.front().value;
            }
        }
        const auto found = chain.packs.find(id);
        require(found != chain.packs.end(), "chain references an absent pack");
        if (readers.size() >= max_cached_readers) {
            readers.back().value->cancel_and_drain();
            accumulate(evicted_metrics, readers.back().value->metrics());
            readers.pop_back();
        }
        auto stream_options = opt.stream;
        if (stream_options.cache_root.empty()) stream_options.cache_root = base.u8string();
        stream_options.maximum_logical_bytes = std::min(stream_options.maximum_logical_bytes, opt.maximum_logical_bytes);
        auto loaded = stream_reader::open(pack_path(base, found->second.relative_path).u8string(),
                found->second.descriptor, stream_options);
        readers.push_front({id, std::move(loaded)});
        return *readers.front().value;
    }

    void visit_block_run(size_t first, size_t count, uint64_t request_begin, uint64_t request_end,
            const verified_consumer & consumer, uint64_t prefetch_view_end = 0) {
        cache_valid = false;
        try {
        require(count > 0 && first + count <= chain.blocks.size(), "invalid chain sequential run");
        const auto & initial = chain.blocks[first];
        uint64_t total_stored = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto & ref = chain.blocks[first + i];
            require(ref.pack_id == initial.pack_id && ref.pack_offset == initial.pack_offset + total_stored,
                    "chain sequential refs are not physically adjacent");
            require(ref.stored_bytes <= UINT64_MAX - total_stored, "chain sequential run length overflow");
            total_stored += ref.stored_bytes;
        }
        // Extend the underlying pack's sequential lookahead window across physically contiguous
        // blocks inside the caller's trusted view_end so qd=N reads stay in flight while
        // block_sha256 and consumer run on the current block.
        uint64_t pack_prefetch_end = initial.pack_offset + total_stored;
        if (prefetch_view_end > chain.block_begin(first + count)) {
            size_t look = first + count;
            while (look < chain.blocks.size() && chain.block_begin(look) < prefetch_view_end) {
                const auto & ref = chain.blocks[look];
                if (ref.pack_id != initial.pack_id || ref.pack_offset != pack_prefetch_end) break;
                if (ref.stored_bytes > UINT64_MAX - pack_prefetch_end) break;
                pack_prefetch_end += ref.stored_bytes;
                ++look;
            }
        }
        auto & pack = open_pack(initial.pack_id);
        size_t block_number = 0;
        size_t within_stored = 0;
        uint64_t copied = 0;
        pack.visit_verified_sequential(initial.pack_offset, total_stored, initial.pack_offset,
                pack_prefetch_end,
            [&](uint64_t at, const unsigned char * data, size_t bytes) {
                require(at == initial.pack_offset + copied, "chain pack delivered a nonsequential span");
                while (bytes) {
                    const auto & ref = chain.blocks[first + block_number];
                    if (!within_stored) cache_valid = false;
                    auto * destination = ref.codec == block_codec_none
                            ? block_buffer.data() : compressed_buffer.data();
                    const size_t n = std::min<size_t>(bytes, static_cast<size_t>(ref.stored_bytes) - within_stored);
                    std::memcpy(destination + within_stored, data, n);
                    within_stored += n;
                    copied += n;
                    data += n;
                    bytes -= n;
                    if (within_stored == ref.stored_bytes) {
                        if (ref.codec != block_codec_none) decompress_block(ref);
                        const size_t logical_index = first + block_number;
                        if (!is_verified(logical_index)) {
                            require(block_sha256(block_buffer.data(), ref.bytes,
                                    opt.stream.abort, opt.stream.abort_data) == ref.sha,
                                    "chain content block hash mismatch");
                            set_verified(logical_index);
                        }
                        cached_block = logical_index;
                        cache_valid = true;
                        const uint64_t logical_begin = chain.block_begin(logical_index);
                        const uint64_t logical_end = logical_begin + ref.bytes;
                        const uint64_t deliver_begin = std::max(request_begin, logical_begin);
                        const uint64_t deliver_end = std::min(request_end, logical_end);
                        if (deliver_begin < deliver_end) {
                            const size_t at_block = static_cast<size_t>(deliver_begin - logical_begin);
                            consumer(deliver_begin, block_buffer.data() + at_block,
                                    static_cast<size_t>(deliver_end - deliver_begin));
                        }
                        ++block_number;
                        within_stored = 0;
                    }
                }
            });
        require(copied == total_stored && block_number == count && within_stored == 0,
                "chain sequential read ended inside a content block");
        } catch (...) {
            cache_valid = false;
            cached_block = SIZE_MAX;
            throw;
        }
    }

    void visit(uint64_t offset, uint64_t bytes, uint64_t view_begin, uint64_t view_end,
            const verified_consumer & consumer) {
        require(!cancelled && bool(consumer) && view_begin <= view_end && view_end <= chain.info.logical_bytes &&
                offset >= view_begin && offset <= view_end && bytes <= view_end - offset,
                "chain verified visit exceeds its logical view");
        if (opt.stream.abort && opt.stream.abort(opt.stream.abort_data)) {
            cache_valid = false;
            cached_block = SIZE_MAX;
            throw std::runtime_error("chain verified visit cancelled");
        }
        const uint64_t end = offset + bytes;
        while (offset < end) {
            const size_t index = chain.block_at(offset);
            const uint64_t logical_begin = chain.block_begin(index);
            const uint64_t logical_end = logical_begin + chain.blocks[index].bytes;
            if (cache_valid && cached_block == index) {
                try {
                    if (opt.stream.abort && opt.stream.abort(opt.stream.abort_data))
                        throw std::runtime_error("chain cached block read cancelled");
                    const uint64_t deliver_end = std::min(end, logical_end);
                    consumer(offset, block_buffer.data() + static_cast<size_t>(offset - logical_begin),
                            static_cast<size_t>(deliver_end - offset));
                    offset = deliver_end;
                    continue;
                } catch (...) {
                    cache_valid = false;
                    cached_block = SIZE_MAX;
                    throw;
                }
            }
            size_t after = index + 1;
            const size_t last = chain.block_at(end - 1);
            while (after <= last) {
                if (cache_valid && cached_block == after) break;
                const auto & prev = chain.blocks[after - 1];
                const auto & next = chain.blocks[after];
                if (next.pack_id != prev.pack_id || next.pack_offset != prev.pack_offset + prev.stored_bytes) break;
                ++after;
            }
            const uint64_t run_end = std::min<uint64_t>(end, chain.block_begin(after));
            visit_block_run(index, after - index, offset, run_end, consumer, view_end);
            offset = run_end;
        }
    }

    llama_storage::stream_metrics verify_all() {
        require(!cancelled, "chain reader is cancelled");
        if (opt.stream.abort && opt.stream.abort(opt.stream.abort_data)) {
            cache_valid = false;
            cached_block = SIZE_MAX;
            throw std::runtime_error("chain verify cancelled");
        }
        size_t index = 0;
        while (index < chain.blocks.size()) {
            if (is_verified(index)) {
                if (opt.stream.abort && opt.stream.abort(opt.stream.abort_data)) {
                    cache_valid = false;
                    cached_block = SIZE_MAX;
                    throw std::runtime_error("chain verify cancelled");
                }
                ++index;
                continue;
            }
            size_t after = index + 1;
            uint64_t expected_pack_offset = chain.blocks[index].pack_offset + chain.blocks[index].stored_bytes;
            while (after < chain.blocks.size() && !is_verified(after) &&
                    chain.blocks[after].pack_id == chain.blocks[index].pack_id &&
                    chain.blocks[after].pack_offset == expected_pack_offset) {
                expected_pack_offset += chain.blocks[after].stored_bytes;
                ++after;
            }
            const uint64_t begin = chain.block_begin(index);
            const uint64_t end = chain.block_begin(after);
            visit_block_run(index, after - index, begin, end,
                    [](uint64_t, const unsigned char *, size_t) {});
            index = after;
        }
        return metrics();
    }

    llama_storage::stream_metrics metrics() const {
        auto total = evicted_metrics;
        for (const auto & item : readers) accumulate(total, item.value->metrics());
        return total;
    }

    void cancel() noexcept {
        if (cancelled) return;
        cancelled = true;
        cache_valid = false;
        cached_block = SIZE_MAX;
        for (auto & cached : readers) {
            cached.value->cancel_and_drain();
            accumulate(evicted_metrics, cached.value->metrics());
        }
        readers.clear();
        block_buffer.clear();
        compressed_buffer.clear();
        verified_bitmap.clear();
        pack_pins.clear();
        reader_lock.reset();
        buffer_ticket.reset();
        compression_ticket.reset();
        verified_ticket.reset();
        metadata_ticket.reset();
    }
};

reader::reader(std::unique_ptr<impl> state) : state(std::move(state)) {}
reader::~reader() { if (state) state->cancel(); }
std::unique_ptr<reader> reader::open(const std::string & root, const identity & expected,
        const std::string & branch, const std::string & node_id, const options & opt) {
    return std::unique_ptr<reader>(new reader(std::make_unique<impl>(root, expected, branch, node_id, opt)));
}
std::unique_ptr<reader> reader::open_head(const std::string & root, const identity & expected,
        const std::string & branch, const options & opt) {
    const auto base = scope_path(chain_store_path(root), expected);
    scope_lock read_lock(base / "writer.lock", false);
    const auto id = head_node(base, expected, branch);
    require(!id.empty(), "chain branch has no published head");
    return open(root, expected, branch, id, opt);
}
std::unique_ptr<reader> reader::try_open_head(const std::string & root, const identity & expected,
        const std::string & branch, const options & opt) {
    const auto base = scope_path(chain_store_path(root), expected);
    const auto head_path = base / "heads" / (head_key(expected, branch) + ".json");
    std::error_code ec;
    const auto status = fs::symlink_status(head_path, ec);
    if (ec == std::errc::no_such_file_or_directory || status.type() == fs::file_type::not_found) return nullptr;
    require(!ec && fs::is_regular_file(status), "chain head is not an owned regular file");
    scope_lock read_lock(base / "writer.lock", false);
    if (load_head(base, expected, branch).empty()) return nullptr;
    return open_head(root, expected, branch, opt);
}
const node_info & reader::info() const noexcept { return state->details; }
const llama_storage_chain::descriptor & reader::storage_descriptor() const noexcept { return state->chain_descriptor; }
const std::string & reader::user_metadata() const noexcept { return state->details.user_metadata; }
stream_result reader::descriptor() const {
    stream_result out;
    out.format_version = 2;
    out.integrity_algorithm = 1;
    out.logical_bytes = state->chain_descriptor.logical_bytes;
    out.physical_bytes = state->chain_descriptor.reachable_pack_bytes;
    out.chunk_bytes = state->chain_descriptor.block_bytes;
    out.leaf_count = state->chain_descriptor.block_count;
    out.root = parse_root(state->chain_descriptor.node_id);
    out.alignment_bytes = 1;
    return out;
}
llama_storage::stream_provenance reader::provenance() const noexcept {
    return llama_storage::stream_provenance::expected_root;
}
uint64_t reader::logical_size() const noexcept { return state->chain.info.logical_bytes; }
void reader::read_at(uint64_t offset, void * destination, size_t bytes) {
    require(destination || !bytes, "null chain read destination");
    uint64_t copied = 0;
    state->visit(offset, bytes, 0, state->chain.info.logical_bytes,
        [&](uint64_t at, const unsigned char * data, size_t count) {
            std::memcpy(static_cast<unsigned char *>(destination) + (at - offset), data, count);
            copied += count;
        });
    require(copied == bytes, "chain read did not cover requested range");
}
void reader::visit_verified(uint64_t offset, uint64_t bytes, const verified_consumer & consumer) {
    state->visit(offset, bytes, 0, state->chain.info.logical_bytes, consumer);
}
void reader::visit_verified_sequential(uint64_t offset, uint64_t bytes, uint64_t view_begin,
        uint64_t view_end, const verified_consumer & consumer) {
    state->visit(offset, bytes, view_begin, view_end, consumer);
}
void reader::prefetch_view_begin(uint64_t view_begin, uint64_t view_end) {
    require(view_begin <= view_end && view_end <= state->chain.info.logical_bytes,
            "chain prefetch view exceeds logical size");
    if (view_begin == view_end) return;
    const size_t index = state->chain.block_at(view_begin);
    const auto & ref = state->chain.blocks.at(index);
    auto & pack = state->open_pack(ref.pack_id);
    pack.prefetch_view_begin(ref.pack_offset, ref.pack_offset + ref.stored_bytes);
}
llama_storage::stream_metrics reader::verify_all() {
    return state->verify_all();
}
llama_storage::stream_metrics reader::metrics() const {
    return state->metrics();
}
bool reader::pin_staging(llama_storage::staging_register_callback, llama_storage::staging_unregister_callback) { return false; }
llama_storage::stream_metrics reader::diagnostic_raw_read() {
    throw std::runtime_error("raw diagnostic reads are not supported for a block chain");
}
void reader::cancel_and_drain() noexcept { if (state) state->cancel(); }

} // namespace llama_storage_chain
