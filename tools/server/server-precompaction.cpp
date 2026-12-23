#include "server-precompaction.h"

#include "hash/hash.h"
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
std::string sha256_hex(const std::string & value) {
    return hash_sha256_hex(value.data(), value.size());
}

std::string sha256_context_hex(sha256_t context) {
    static constexpr char digits[] = "0123456789abcdef";
    const unsigned char close = ']';
    unsigned char digest[SHA256_DIGEST_SIZE]{};
    sha256_update(&context, &close, 1);
    sha256_final(&context, digest);
    std::string result;
    result.reserve(64);
    for (const auto byte : digest) {
        result.push_back(digits[byte >> 4]);
        result.push_back(digits[byte & 15]);
    }
    return result;
}

void sha256_context_begin(sha256_t & context) {
    sha256_init(&context);
    const unsigned char open = '[';
    sha256_update(&context, &open, 1);
}

void sha256_context_add(sha256_t & context, const std::string & source_id, bool first) {
    if (!first) {
        const unsigned char comma = ',';
        sha256_update(&context, &comma, 1);
    }
    const std::string encoded = server_memory_archive::json(source_id).dump();
    sha256_update(&context, reinterpret_cast<const unsigned char *>(encoded.data()), encoded.size());
}

bool same_conversation(const server_memory_archive::identity & a, const server_memory_archive::identity & b) {
    return a.profile_id == b.profile_id && a.conversation_id == b.conversation_id &&
            a.transcript_scoped == b.transcript_scoped;
}
}

bool server_precompaction::valid_inputs(const identity & id, const std::string & branch_id,
        const std::string & prefix_hash, const std::vector<std::string> & source_ids) {
    if (!id || branch_id.empty() || branch_id.size() > server_idle_work::MAX_KEY_FIELD_BYTES ||
            prefix_hash.empty() || prefix_hash.size() > server_idle_work::MAX_HASH_BYTES ||
            source_ids.empty() || source_ids.size() > MAX_SOURCE_IDS || id.profile_id.size() > server_idle_work::MAX_KEY_FIELD_BYTES ||
            id.conversation_id.size() > server_idle_work::MAX_KEY_FIELD_BYTES) return false;
    size_t bytes = id.profile_id.size() + id.conversation_id.size() + branch_id.size() + prefix_hash.size();
    for (const auto & source_id : source_ids) {
        if (source_id.empty() || source_id.size() > server_idle_work::MAX_ID_BYTES ||
                source_id.size() > server_idle_work::MAX_SOURCE_BYTES - bytes) return false;
        bytes += source_id.size();
    }
    return true;
}

bool server_precompaction::active_branch_matches(server_memory_archive::archive & archive,
        const identity & id, const std::string & branch_id, std::string & error) {
    const auto active = archive.active_branch(id, error);
    if (active.empty()) {
        if (error.empty()) error = "archive has no active branch";
        return false;
    }
    if (active != branch_id) {
        error = "archive branch changed during precompaction";
        return false;
    }
    return true;
}

server_memory_archive::archive_json_read_status server_precompaction::load_original(
        server_memory_archive::archive & archive, const identity & id,
        const std::string & branch_id, const std::string & source_id, json & original, std::string & error) const {
    json loaded;
    server_memory_archive::archive_json_read_status status = server_memory_archive::archive_json_read_status::failed;
    if (!archive.get_json_bounded(id, branch_id, source_id, MAX_SOURCE_BYTES, loaded, error, &status)) return status;
    original = std::move(loaded);
    return server_memory_archive::archive_json_read_status::loaded;
}

server_precompaction::json server_precompaction::apply_original(const json & previous_state,
        const json & original, const std::string & source_id, const std::string & frontier_hash, size_t count) {
    if (count == 0 || source_id.empty() || frontier_hash.size() != 64) {
        throw std::invalid_argument("invalid source prefix metadata");
    }
    return server_memory_archive::build_working_state(json::array({original}),
            std::vector<std::string>{source_id}, previous_state, frontier_hash, count);
}

void server_precompaction::publish_prefix(const identity & id, const std::string & branch_id,
        const std::string & prefix_hash, const std::string & source_hash,
        size_t count, const json & state) {
    if (count == 0 || source_hash.empty()) return;
    json compact_state = state;
    const size_t bytes = compact_state.dump().size();
    if (bytes == 0 || bytes > MAX_RETAINED_STATE_BYTES) return;

    std::lock_guard<std::mutex> lock(mutex_);
    for (auto & entry : cache_) {
        if (same_conversation(entry.id, id) && entry.branch_id == branch_id && entry.prefix_hash == prefix_hash &&
                entry.source_count == count && entry.source_prefix_hash == source_hash) {
            retained_bytes_ -= entry.bytes;
            entry.state = std::move(compact_state);
            entry.bytes = bytes;
            entry.use_order = ++use_order_;
            retained_bytes_ += bytes;
            return;
        }
    }

    while (!cache_.empty() && (cache_.size() >= MAX_CACHE_ENTRIES ||
            bytes > MAX_RETAINED_STATE_BYTES - retained_bytes_)) {
        const auto oldest = std::min_element(cache_.begin(), cache_.end(), [](const auto & a, const auto & b) {
            return a.use_order < b.use_order;
        });
        retained_bytes_ -= oldest->bytes;
        cache_.erase(oldest);
    }
    if (bytes > MAX_RETAINED_STATE_BYTES - retained_bytes_) return;
    cache_.push_back(cache_entry{id, branch_id, prefix_hash, source_hash, count, bytes, ++use_order_, std::move(compact_state)});
    retained_bytes_ += bytes;
}

bool server_precompaction::find_longest_prefix(const identity & id, const std::string & branch_id,
        const std::string & prefix_hash, const std::vector<std::string> & source_ids,
        const std::string & trusted_parent_branch, size_t & count, json & state) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> prefix_hashes(source_ids.size() + 1);
    sha256_t context{};
    sha256_context_begin(context);
    prefix_hashes[0] = sha256_context_hex(context);
    for (size_t i = 0; i < source_ids.size(); ++i) {
        sha256_context_add(context, source_ids[i], i == 0);
        prefix_hashes[i + 1] = sha256_context_hex(context);
    }
    cache_entry * best = nullptr;
    for (auto & entry : cache_) {
        const bool branch_matches = entry.branch_id == branch_id ||
                (!trusted_parent_branch.empty() && entry.branch_id == trusted_parent_branch);
        if (!same_conversation(entry.id, id) || !branch_matches || entry.prefix_hash != prefix_hash ||
                entry.source_count > source_ids.size()) continue;
        if (entry.source_prefix_hash != prefix_hashes[entry.source_count]) continue;
        if (!best || entry.source_count > best->source_count) best = &entry;
    }
    if (!best) return false;
    count = best->source_count;
    state = best->state;
    best->use_order = ++use_order_;
    return true;
}

server_idle_work_request server_precompaction::make_request(
        server_memory_archive::archive & archive,
        identity id,
        std::string branch_id,
        std::string prefix_hash,
        std::vector<std::string> source_ids,
        current_check is_current,
        uint64_t prefix_revision) {
    server_idle_work_request request;
    if (!valid_inputs(id, branch_id, prefix_hash, source_ids) || !is_current) return request;

    // Job state remains private to the queued callback and contains one
    // accumulated deterministic aggregate plus the next source index.
    struct incremental_state {
        size_t next = 0;
        json state = json::object();
        sha256_t source_digest{};
        bool digest_initialized = false;
    };
    auto progress = std::make_shared<incremental_state>();

    request.kind = server_idle_work_kind::speculative_precompaction;
    request.key = {id.profile_id, id.conversation_id, branch_id, prefix_revision};
    request.archive.prefix_revision = prefix_revision;
    const std::string source_ids_json = json(source_ids).dump();
    request.archive.source_hash = hash_sha256_hex(source_ids_json.data(), source_ids_json.size());
    request.archive.source_ids = std::move(source_ids);
    request.is_current = is_current;
    request.step = [this, &archive, id = std::move(id), branch_id = std::move(branch_id),
            prefix_hash = std::move(prefix_hash), progress, is_current = std::move(is_current)](
            const server_idle_work_key & key, const server_idle_archive_snapshot & snapshot,
            const std::function<bool()> & should_yield) mutable {
        auto check_current = [&]() {
            return !should_yield() && is_current(key, snapshot);
        };
        if (!check_current()) return server_idle_step_result::progress;
        if (progress->next >= snapshot.source_ids.size()) return server_idle_step_result::complete;
        if (!progress->digest_initialized) {
            sha256_context_begin(progress->source_digest);
            progress->digest_initialized = true;
        }
        std::string error;
        if (!active_branch_matches(archive, id, branch_id, error)) {
            throw std::runtime_error(error.empty() ? "archive branch validation failed" : error);
        }
        const size_t index = progress->next;
        json original;
        if (load_original(archive, id, branch_id, snapshot.source_ids[index], original, error) !=
                server_memory_archive::archive_json_read_status::loaded) {
            throw std::runtime_error(error.empty() ? "archived source read failed" : error);
        }
        if (!check_current()) return server_idle_step_result::progress;
        if (!active_branch_matches(archive, id, branch_id, error)) {
            throw std::runtime_error(error.empty() ? "archive branch validation failed" : error);
        }
        const json prior_state = progress->state;
        const sha256_t prior_digest = progress->source_digest;
        sha256_context_add(progress->source_digest, snapshot.source_ids[index], index == 0);
        const std::string source_hash = sha256_context_hex(progress->source_digest);
        progress->state = apply_original(progress->state, original, snapshot.source_ids[index], source_hash, index + 1);
        const size_t aggregate_bytes = progress->state.dump().size();
        if (aggregate_bytes > MAX_RETAINED_STATE_BYTES) {
            throw std::runtime_error("precompaction aggregate exceeds 512 KiB");
        }
        if (!is_current(key, snapshot)) {
            progress->state = prior_state;
            progress->source_digest = prior_digest;
            return server_idle_step_result::progress;
        }
        publish_prefix(id, branch_id, prefix_hash, source_hash, index + 1, progress->state);
        ++progress->next;
        return progress->next == snapshot.source_ids.size()
                ? server_idle_step_result::complete : server_idle_step_result::progress;
    };
    request.commit = [](const server_idle_work_key &, const server_idle_archive_snapshot &) {};
    request.on_error = [](std::exception_ptr) {};
    return request;
}

bool server_precompaction::build_state(server_memory_archive::archive & archive,
        const identity & id, const std::string & branch_id, const std::string & prefix_hash,
        const std::vector<std::string> & source_ids, json & state, std::string & error,
        const std::string & trusted_parent_branch, size_t * reused_source_count,
        server_memory_archive::frozen_summary_prepare_status * status) {
    using prepare_status = server_memory_archive::frozen_summary_prepare_status;
    auto set_status = [&](prepare_status value) { if (status) *status = value; };
    set_status(prepare_status::archive_failure);
    try {
    if (!id || branch_id.empty() || branch_id.size() > server_idle_work::MAX_KEY_FIELD_BYTES ||
            prefix_hash.empty() || prefix_hash.size() > server_idle_work::MAX_HASH_BYTES ||
            id.profile_id.size() > server_idle_work::MAX_KEY_FIELD_BYTES ||
            id.conversation_id.size() > server_idle_work::MAX_KEY_FIELD_BYTES ||
            trusted_parent_branch.size() > server_idle_work::MAX_KEY_FIELD_BYTES) {
        error = "precompaction identity, branch, prefix or authorization input is invalid";
        return false;
    }
    bool source_limit = source_ids.size() > MAX_SOURCE_IDS;
    size_t source_bytes = id.profile_id.size() + id.conversation_id.size() +
            branch_id.size() + prefix_hash.size();
    if (source_bytes > server_idle_work::MAX_SOURCE_BYTES) source_limit = true;
    if (!source_limit) {
        for (const auto & source_id : source_ids) {
            if (source_id.size() > server_idle_work::MAX_ID_BYTES ||
                    source_id.size() > server_idle_work::MAX_SOURCE_BYTES -
                            std::min(source_bytes, server_idle_work::MAX_SOURCE_BYTES)) {
                source_limit = true;
                break;
            }
            source_bytes += source_id.size();
        }
    }
    if (source_limit) {
        error = "precompaction source set exceeds its bounded limits";
        set_status(prepare_status::unavailable);
        return false;
    }
    if (!valid_inputs(id, branch_id, prefix_hash, source_ids)) {
        error = "precompaction input exceeds bounds or is incomplete";
        return false;
    }
    if (!active_branch_matches(archive, id, branch_id, error)) return false;

    size_t count = 0;
    json aggregate = json::object();
    if (!find_longest_prefix(id, branch_id, prefix_hash, source_ids,
            trusted_parent_branch, count, aggregate)) count = 0;
    sha256_t source_digest{};
    sha256_context_begin(source_digest);
    for (size_t i = 0; i < count; ++i) sha256_context_add(source_digest, source_ids[i], i == 0);

    for (size_t i = count; i < source_ids.size(); ++i) {
        if (!active_branch_matches(archive, id, branch_id, error)) return false;
        json original;
        const auto loaded = load_original(archive, id, branch_id, source_ids[i], original, error);
        if (loaded != server_memory_archive::archive_json_read_status::loaded) {
            if (loaded == server_memory_archive::archive_json_read_status::size_limit) {
                set_status(prepare_status::unavailable);
            }
            return false;
        }
        sha256_context_add(source_digest, source_ids[i], i == 0);
        const std::string source_hash = sha256_context_hex(source_digest);
        aggregate = apply_original(aggregate, original, source_ids[i], source_hash, i + 1);
        if (aggregate.dump().size() > MAX_RETAINED_STATE_BYTES) {
            error = "precompaction aggregate exceeds 512 KiB";
            set_status(prepare_status::unavailable);
            return false;
        }
        publish_prefix(id, branch_id, prefix_hash, source_hash, i + 1, aggregate);
    }
    if (!active_branch_matches(archive, id, branch_id, error)) return false;
    state = std::move(aggregate);
    if (reused_source_count) *reused_source_count = count;
    error.clear();
    set_status(prepare_status::ready);
    return true;
    } catch (const std::exception & exception) {
        error = exception.what();
        return false;
    } catch (...) {
        error = "precompaction failed with an unknown error";
        return false;
    }
}

size_t server_precompaction::retained_state_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return retained_bytes_;
}

size_t server_precompaction::retained_state_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cache_.size();
}

void server_precompaction::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    cache_.clear();
    retained_bytes_ = 0;
}
