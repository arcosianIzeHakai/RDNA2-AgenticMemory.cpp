#include "server-compaction-admission.h"

#include "hash/hash.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <utility>

namespace {
using json = server_memory_archive::json;

std::string sha256_hex(const std::string & value) {
    return hash_sha256_hex(value.data(), value.size());
}

bool bounded(const std::string & value, size_t max_bytes, bool allow_empty = false) {
    return (allow_empty || !value.empty()) && value.size() <= max_bytes;
}
std::string string_field(const json & value, const char * name) {
    return value.contains(name) && value.at(name).is_string() ? value.at(name).get<std::string>() : std::string();
}

std::string bounded_error(std::string error) {
    if (error.size() > server_compaction_admission::MAX_TEXT_BYTES) {
        error.resize(server_compaction_admission::MAX_TEXT_BYTES);
    }
    return error;
}
}

bool server_compaction_admission::valid_key(const key & request) {
    return bounded(request.profile_id, 256) && bounded(request.conversation_id, 512) &&
            bounded(request.branch_id, 256) && bounded(request.request_operation_id, 256) &&
            bounded(request.receipt_key, 256);
}

bool server_compaction_admission::valid_refusal(const refusal & event) {
    return bounded(event.stage, MAX_TEXT_BYTES) && bounded(event.reason, MAX_TEXT_BYTES) &&
            bounded(event.candidate, MAX_TEXT_BYTES, true) && event.available_memory_bytes >= 0 &&
            event.required_memory_bytes >= -1 && event.available_workspace_bytes >= -1 &&
            event.required_workspace_bytes >= -1 && event.payload_bytes >= -1 && event.observed_us >= 0;
}

std::string server_compaction_admission::dedupe_key(const key & request, uint64_t sequence) {
    const std::string identity = json({
            {"profile_id", request.profile_id},
            {"conversation_id", request.conversation_id},
            {"branch_id", request.branch_id},
            {"request_operation_id", request.request_operation_id},
            {"receipt_key", request.receipt_key},
            {"sequence", sequence},
    }).dump();
    return "compaction-admission-v1:" + sha256_hex(identity);
}

bool server_compaction_admission::record(const key & request, const refusal & event,
        const persist_callback & persist, std::string & error) {
    if (!valid_key(request) || !valid_refusal(event) || !persist) {
        error = "compaction admission metadata is invalid or incomplete";
        return false;
    }

    uint64_t sequence = 0;
    json payload;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = std::find_if(requests_.begin(), requests_.end(), [&](const auto & entry) {
            return entry.identity == request;
        });
        if (found == requests_.end()) {
            if (requests_.size() >= MAX_REQUESTS) {
                error = "compaction admission request registry reached its bound";
                return false;
            }
            requests_.push_back({request, {}});
            found = std::prev(requests_.end());
        }
        if (found->retiring) {
            error = "compaction admission request is already retired";
            return false;
        }
        if (found->events.size() >= MAX_REFUSALS_PER_REQUEST) {
            error = "compaction admission refusal count exceeded its per-request bound";
            return false;
        }
        sequence = found->events.size();
        payload = {
            {"schema", 1},
            {"profile_id", request.profile_id},
            {"conversation_id", request.conversation_id},
            {"branch_id", request.branch_id},
            {"request_operation_id", request.request_operation_id},
            {"compaction_receipt_key", request.receipt_key},
            {"sequence", sequence},
            {"stage", event.stage},
            {"reason", event.reason},
            {"candidate", event.candidate},
            {"available_memory_bytes", event.available_memory_bytes},
            {"available_workspace_bytes", event.available_workspace_bytes < 0 ? json(nullptr) : json(event.available_workspace_bytes)},
            {"required_workspace_bytes", event.required_workspace_bytes < 0 ? json(nullptr) : json(event.required_workspace_bytes)},
            {"required_memory_bytes", event.required_memory_bytes < 0 ? json(nullptr) : json(event.required_memory_bytes)},
            {"payload_bytes", event.payload_bytes < 0 ? json(nullptr) : json(event.payload_bytes)},
            {"observed_us", event.observed_us},
        };
        found->events.push_back({sequence, payload, false, {}, {}});
        ++found->pending_writes;
    }

    std::string source_id;
    std::string persist_error;
    bool persisted = false;
    try {
        persisted = persist(request, sequence, payload,
                dedupe_key(request, sequence), source_id, persist_error);
    } catch (const std::exception & ex) {
        persist_error = bounded_error(ex.what());
    } catch (...) {
        persist_error = "compaction admission persistence callback failed";
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = std::find_if(requests_.begin(), requests_.end(), [&](const auto & entry) {
            return entry.identity == request;
        });
        if (found != requests_.end() && sequence < found->events.size()) {
            auto & stored = found->events[static_cast<size_t>(sequence)];
            stored.persisted = persisted;
            stored.source_id = std::move(source_id);
            stored.persistence_error = bounded_error(persist_error);
            if (found->pending_writes > 0) --found->pending_writes;
            if (found->retiring && found->pending_writes == 0) requests_.erase(found);
        }
    }
    error = persisted ? std::string() : bounded_error(persist_error.empty()
            ? "compaction admission event could not be persisted" : persist_error);
    return persisted;
}

bool server_compaction_admission::merge(const key & request, json & receipt, std::string & error) const {
    if (!valid_key(request) || !receipt.is_object()) {
        error = "compaction receipt or admission identity is invalid";
        return false;
    }
    if (string_field(receipt, "profile_id") != request.profile_id ||
            string_field(receipt, "conversation_id") != request.conversation_id ||
            string_field(receipt, "branch_id") != request.branch_id ||
            string_field(receipt, "receipt_key") != request.receipt_key ||
            string_field(receipt, "request_operation_id") != request.request_operation_id) {
        error = "compaction receipt identity does not match admission records";
        for (const auto & field : {std::pair{"profile_id", request.profile_id},
                std::pair{"conversation_id", request.conversation_id}, std::pair{"branch_id", request.branch_id},
                std::pair{"receipt_key", request.receipt_key},
                std::pair{"request_operation_id", request.request_operation_id}}) {
            const std::string actual = string_field(receipt, field.first);
            if (actual != field.second)
                error += std::string(": ") + field.first + " receipt=" + actual + " admission=" + field.second;
        }
        return false;
    }

    std::vector<recorded_refusal> events;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto found = std::find_if(requests_.begin(), requests_.end(), [&](const auto & entry) {
            return entry.identity == request;
        });
        if (found != requests_.end()) {
            if (found->pending_writes != 0) {
                error = "compaction admission writes are still pending";
                return false;
            }
            events = found->events;
        }
    }
    if (events.empty()) {
        receipt["ram_admission_refusal"] = nullptr;
        error.clear();
        return true;
    }

    json event_list = json::array();
    for (const auto & event : events) {
        json item = event.payload;
        item["persisted"] = event.persisted;
        if (!event.source_id.empty()) item["source_id"] = event.source_id;
        if (!event.persistence_error.empty()) item["persistence_error"] = event.persistence_error;
        event_list.push_back(std::move(item));
    }
    receipt["ram_admission_refusal"] = {{"count", events.size()}, {"events", std::move(event_list)}};
    error.clear();
    return true;
}

size_t server_compaction_admission::request_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return requests_.size();
}

void server_compaction_admission::retire(const key & request) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = std::find_if(requests_.begin(), requests_.end(), [&](const auto & entry) {
        return entry.identity == request;
    });
    if (found == requests_.end()) return;
    found->retiring = true;
    if (found->pending_writes == 0) requests_.erase(found);
}

bool server_compaction_admission::reuse_persisted_receipt(const key & request,
        const json & candidate, const json & persisted, json & output, std::string & error) {
    const auto matches=[&](const json & value) {
        return value.is_object() && string_field(value,"profile_id")==request.profile_id &&
            string_field(value,"conversation_id")==request.conversation_id &&
            string_field(value,"branch_id")==request.branch_id &&
            string_field(value,"request_operation_id")==request.request_operation_id &&
            string_field(value,"receipt_key")==request.receipt_key;
    };
    if (!valid_key(request) || !matches(candidate) || !matches(persisted)) {
        error="existing compaction receipt does not match request identity";return false;
    }
    auto proposed=candidate;
    auto prior=persisted;
    proposed.erase("ram_admission_refusal");prior.erase("ram_admission_refusal");
    if (proposed!=prior) {
        error="existing compaction receipt has conflicting status or metrics";return false;
    }
    output=persisted;error.clear();return true;
}
