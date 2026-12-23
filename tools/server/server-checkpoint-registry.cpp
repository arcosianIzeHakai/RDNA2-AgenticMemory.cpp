#include "server-checkpoint-registry.h"

#include "hash/hash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace server_checkpoint_registry {

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

} // namespace

const char * error_code_name(error_code value) {
    switch (value) {
        case error_code::none:                return "none";
        case error_code::unknown_checkpoint:  return "unknown_checkpoint";
        case error_code::checkpoint_evicted:  return "checkpoint_evicted";
        case error_code::restore_queue_full:  return "restore_queue_full";
        case error_code::fork_limit_reached:  return "fork_limit_reached";
        case error_code::pin_limit_reached:   return "pin_limit_reached";
        case error_code::storage_exhausted:   return "storage_exhausted";
        case error_code::invalid_request:     return "invalid_request";
        case error_code::fingerprint_mismatch: return "fingerprint_mismatch";
        case error_code::adapter_mismatch:     return "adapter_mismatch";
    }
    return "none";
}

namespace {

void set_error(std::string * error, error_code * code, error_code value,
        const std::string & message) {
    if (error) *error = std::string(error_code_name(value)) + ": " + message;
    if (code) *code = value;
}

} // namespace

const char * kind_name(kind value) {
    switch (value) {
        case kind::prompt_boundary: return "prompt_boundary";
        case kind::decode_window:   return "decode_window";
        case kind::manual:          return "manual";
        case kind::ssd_snapshot:    return "ssd_snapshot";
    }
    return "unknown";
}

bool kind_from_name(const std::string & name, kind & out) {
    for (kind value : {kind::prompt_boundary, kind::decode_window, kind::manual, kind::ssd_snapshot}) {
        if (name == kind_name(value)) {
            out = value;
            return true;
        }
    }
    return false;
}

std::string registry::make_id(const std::string & conversation_id,
        const std::string & branch_id, int64_t token_position, kind k) {
    const std::string canonical = "checkpoint-v1|" + conversation_id + "|" + branch_id + "|" +
            std::to_string(token_position) + "|" + kind_name(k);
    return "ckpt-" + hash_sha256_hex(canonical.data(), canonical.size()).substr(0, 16);
}

std::string newest_available_checkpoint(const json & entries,
        const std::string & conversation_id, const std::string & branch_id) {    if (conversation_id.empty() || !entries.is_array()) return {};
    std::string best_id;
    int64_t best_pos = std::numeric_limits<int64_t>::min();
    for (const auto & e : entries) {
        if (!e.is_object()) continue;
        if (!e.contains("available") || !e.at("available").is_boolean() || !e.at("available").get<bool>()) continue;
        if (e.contains("corrupt") && e.at("corrupt").is_boolean() && e.at("corrupt").get<bool>()) continue;
        const auto field = [&](const char * key) {
            if (!e.contains(key) || !e.at(key).is_string()) return std::string();
            return e.at(key).get<std::string>();
        };
        const std::string entry_conv = field("conversation_id");
        if (!entry_conv.empty() && entry_conv != conversation_id) continue;
        const std::string entry_branch = field("branch_id");
        if (!branch_id.empty() && !entry_branch.empty() && entry_branch != branch_id) continue;
        const int64_t pos = e.contains("token_position") && e.at("token_position").is_number_integer()
                ? e.at("token_position").get<int64_t>() : int64_t(0);
        if (pos >= best_pos) {
            best_pos = pos;
            best_id = field("id");
        }
    }
    return best_id;
}

bool agent_scope_allows(const entry & e, const std::string & conversation_id) {
    return e.conversation_id.empty() || e.conversation_id == conversation_id;
}

double residency_value(const json & entries, const std::string & conversation_id,
        const std::string & branch_id, int64_t token_position) {
    if (conversation_id.empty() || !entries.is_array()) return 0.0;
    for (const auto & e : entries) {
        if (!e.is_object()) continue;
        const auto field = [&](const char * key) {
            if (!e.contains(key) || !e.at(key).is_string()) return std::string();
            return e.at(key).get<std::string>();
        };
        const auto position = e.contains("token_position") && e.at("token_position").is_number_integer()
                ? e.at("token_position").get<int64_t>() : int64_t(-1);
        if (field("conversation_id") != conversation_id || position != token_position) continue;
        if (!branch_id.empty() && field("branch_id") != branch_id) continue;
        if (!e.contains("restore_count") || !e.at("restore_count").is_number_unsigned()) return 0.0;
        return double(e.at("restore_count").get<uint64_t>());
    }
    return 0.0;
}

const char * residency_tier_name(residency_tier value) {
    switch (value) {
        case residency_tier::vram:    return "vram";
        case residency_tier::ram:     return "ram";
        case residency_tier::ssd:     return "ssd";
        case residency_tier::evicted: return "evicted";
    }
    return "evicted";
}

size_t residency_plan::count(residency_tier tier) const {
    return size_t(std::count_if(placements.begin(), placements.end(),
            [tier](const residency_placement & p) { return p.tier == tier; }));
}

json residency_plan::account() const {
    return {
        {"vram", {{"bytes", vram_bytes}, {"value", vram_value}, {"items", count(residency_tier::vram)}}},
        {"ram", {{"bytes", ram_bytes}, {"value", ram_value}, {"items", count(residency_tier::ram)}}},
        {"ssd", {{"bytes", ssd_bytes}, {"value", ssd_value}, {"items", count(residency_tier::ssd)}}},
        {"evicted", {{"items", count(residency_tier::evicted)}}},
        {"omitted_pinned", omitted_pinned},
    };
}

residency_plan plan_checkpoint_residency(const std::vector<residency_candidate> & candidates,
        const residency_limits & limits) {
    residency_plan plan;
    std::vector<size_t> pinned, optional;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto & c = candidates[i];
        if (c.pinned) {
            pinned.push_back(i);
        } else if (std::isfinite(c.value) && c.value > 0.0) {
            optional.push_back(i);
        } else {
            // Worthless without a pin: never consume a tier.
            plan.placements.push_back({c.id, residency_tier::evicted, c.size_bytes, c.value});
        }
    }
    auto density = [&](size_t i) {
        const auto & c = candidates[i];
        return c.size_bytes == 0 ? c.value : c.value / static_cast<double>(c.size_bytes);
    };
    const auto pinned_order = [&](size_t a, size_t b) {
        const auto & ca = candidates[a];
        const auto & cb = candidates[b];
        if (ca.value != cb.value) return ca.value > cb.value;
        if (ca.last_used_ms != cb.last_used_ms) return ca.last_used_ms > cb.last_used_ms;
        return ca.id < cb.id;
    };
    const auto optional_order = [&](size_t a, size_t b) {
        const double da = density(a), db = density(b);
        if (da != db) return da > db;
        return pinned_order(a, b);
    };
    std::sort(pinned.begin(), pinned.end(), pinned_order);
    std::sort(optional.begin(), optional.end(), optional_order);

    uint64_t room[3] = {limits.vram_bytes, limits.ram_bytes, limits.ssd_bytes};
    auto place = [&](size_t i) {
        const auto & c = candidates[i];
        for (int tier = 0; tier < 3; ++tier) {
            if (c.size_bytes <= room[tier]) {
                room[tier] -= c.size_bytes;
                plan.placements.push_back({c.id, static_cast<residency_tier>(tier), c.size_bytes, c.value});
                return true;
            }
        }
        plan.placements.push_back({c.id, residency_tier::evicted, c.size_bytes, c.value});
        return false;
    };
    for (const size_t i : pinned) {
        if (!place(i)) plan.omitted_pinned.push_back(candidates[i].id);
    }
    for (const size_t i : optional) {
        (void) place(i);
    }
    for (const auto & p : plan.placements) {
        switch (p.tier) {
            case residency_tier::vram: plan.vram_bytes += p.size_bytes; plan.vram_value += p.value; break;
            case residency_tier::ram:  plan.ram_bytes  += p.size_bytes; plan.ram_value  += p.value; break;
            case residency_tier::ssd:  plan.ssd_bytes  += p.size_bytes; plan.ssd_value  += p.value; break;
            case residency_tier::evicted: break;
        }
    }
    return plan;
}

bool registry::protected_entry(const std::string & id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    if (it != entries_.end() && it->second.is_persistent) return true;
    if (forks_.count(id)) return true;
    return std::find(restores_.begin(), restores_.end(), id) != restores_.end();
}

void registry::set_active_adapter_identity(std::string identity) {
    std::lock_guard<std::mutex> lock(mutex_);
    active_adapter_identity_ = std::move(identity);
}

std::string registry::active_adapter_identity() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_adapter_identity_;
}

std::string registry::add(entry e, std::string * error, error_code * code) {
    if (e.id.empty()) {
        e.id = make_id(e.conversation_id, e.branch_id, e.token_position, e.k);
    }
    if (e.created_at_unix_ms == 0) e.created_at_unix_ms = now_ms();
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(e.id);
    if (it != entries_.end()) {
        const bool pinned = it->second.is_persistent;
        const bool available = it->second.available;
        const std::string label = e.label.empty() ? it->second.label : e.label;
        const int64_t created = it->second.created_at_unix_ms;
        // A probe reference and a corruption verdict belong to the payload,
        // not to the metadata being refreshed: never lose them on re-add.
        const std::string fingerprint = it->second.logit_fingerprint;
        const bool corrupt = it->second.corrupt;
        it->second = std::move(e);
        it->second.is_persistent = pinned;
        it->second.available = available;
        it->second.label = label;
        it->second.created_at_unix_ms = created;
        it->second.logit_fingerprint = fingerprint;
        it->second.corrupt = corrupt;
        return it->first;
    }
    const std::string id = e.id;
    if (entries_.size() >= max_entries) {
        // Eviction policy: unavailable entries first (their payload is gone),
        // then the oldest by creation time, then by id for determinism. Pinned,
        // restore-queued and fork-pending entries are never evicted. The
        // reserved slots guarantee a victim exists; storage_exhausted is the
        // fail-safe if that invariant is ever broken.
        auto victim = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->second.is_persistent) continue;
            if (forks_.count(it->first)) continue;
            if (std::find(restores_.begin(), restores_.end(), it->first) != restores_.end()) continue;
            if (victim == entries_.end() ||
                    (victim->second.available && !it->second.available) ||
                    (victim->second.available == it->second.available &&
                     (it->second.created_at_unix_ms < victim->second.created_at_unix_ms ||
                      (it->second.created_at_unix_ms == victim->second.created_at_unix_ms &&
                       it->first < victim->first)))) {
                victim = it;
            }
        }
        if (victim == entries_.end()) {
            set_error(error, code, error_code::storage_exhausted,
                    "no evictable checkpoint entry remains");
            return {};
        }
        entries_.erase(victim);
    }
    entries_.emplace(id, std::move(e));
    return id;
}

bool registry::pin(const std::string & id, bool persistent, std::string & error,
        error_code * code) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        set_error(&error, code, error_code::unknown_checkpoint, "unknown checkpoint: " + id);
        return false;
    }
    if (persistent && !it->second.is_persistent) {
        // Reserve capacity: a pin may never consume the slots kept free for
        // new checkpoints, so a checkpoint can always be stored later.
        size_t pinned = 0;
        for (const auto & item : entries_) {
            if (item.second.is_persistent) ++pinned;
        }
        if (pinned >= max_pins) {
            set_error(&error, code, error_code::pin_limit_reached,
                    "pin limit reached (" + std::to_string(pinned) + " of " +
                    std::to_string(max_pins) + " pins, " +
                    std::to_string(reserved_slots) + " slots reserved for new checkpoints)");
            return false;
        }
    }
    it->second.is_persistent = persistent;
    return true;
}

bool registry::is_pinned(const std::string & id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    return it != entries_.end() && it->second.is_persistent;
}

size_t registry::pin_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t pinned = 0;
    for (const auto & item : entries_) {
        if (item.second.is_persistent) ++pinned;
    }
    return pinned;
}

size_t registry::entry_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

bool registry::remove(const std::string & id) {
    std::lock_guard<std::mutex> lock(mutex_);
    forks_.erase(id);
    return entries_.erase(id) != 0;
}

bool registry::get(const std::string & id, entry & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    if (it == entries_.end()) return false;
    out = it->second;
    return true;
}

static json entry_row(const entry & e) {
    return {
        {"id", e.id}, {"kind", kind_name(e.k)}, {"token_position", e.token_position},
        {"profile_id", e.profile_id}, {"conversation_id", e.conversation_id},
        {"branch_id", e.branch_id}, {"label", e.label}, {"task_id", e.task_id},
        {"created_at_unix_ms", e.created_at_unix_ms}, {"size_bytes", e.size_bytes},
        {"is_persistent", e.is_persistent}, {"available", e.available},
        {"has_logit_fingerprint", !e.logit_fingerprint.empty()}, {"corrupt", e.corrupt},
        {"adapter_identity", e.adapter_identity},
        {"restore_count", e.restore_count}, {"last_restored_ms", e.last_restored_ms},
    };
}

json registry::list(const std::string & conversation_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    json out = json::array();
    for (const auto & item : entries_) {
        const auto & e = item.second;
        if (!conversation_id.empty() && e.conversation_id != conversation_id) continue;
        out.push_back(entry_row(e));
    }
    return out;
}

json registry::list_for_agent(const std::string & conversation_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    json out = json::array();
    for (const auto & item : entries_) {
        if (!agent_scope_allows(item.second, conversation_id)) continue;
        out.push_back(entry_row(item.second));
    }
    return out;
}

size_t registry::sync_task(int64_t task_id, const std::vector<std::string> & live_ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t changed = 0;
    for (auto & item : entries_) {
        auto & e = item.second;
        if (e.task_id != task_id) continue;
        const bool live = std::find(live_ids.begin(), live_ids.end(), e.id) != live_ids.end();
        if (e.available != live) {
            e.available = live;
            ++changed;
        }
    }
    return changed;
}

bool registry::request_restore(const std::string & id, std::string & error, error_code * code) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        set_error(&error, code, error_code::unknown_checkpoint, "unknown checkpoint: " + id);
        return false;
    }
    if (it->second.corrupt) {
        set_error(&error, code, error_code::fingerprint_mismatch,
                "checkpoint was quarantined by a failed logit fingerprint probe: " + id);
        return false;
    }
    if (!it->second.available) {
        set_error(&error, code, error_code::checkpoint_evicted,
                "checkpoint data was evicted: " + id);
        return false;
    }
    // 1134 - KV state is only valid for the weights that produced it. Both
    // sides must be known to prove a match; an unknown side is legacy and is
    // allowed, a known mismatch is refused.
    if (!it->second.adapter_identity.empty() && !active_adapter_identity_.empty() &&
            it->second.adapter_identity != active_adapter_identity_) {
        set_error(&error, code, error_code::adapter_mismatch,
                "checkpoint adapter stack " + it->second.adapter_identity.substr(0, 16) +
                "... does not match active " + active_adapter_identity_.substr(0, 16) + "...: " + id);
        return false;
    }
    // Idempotent while pending: an already queued id is accepted even when the
    // queue is at its bound.
    if (std::find(restores_.begin(), restores_.end(), id) == restores_.end()) {
        if (restores_.size() >= max_pending_restores) {
            set_error(&error, code, error_code::restore_queue_full, "restore queue is full");
            return false;
        }
        restores_.push_back(id);
    }
    return true;
}

bool registry::set_logit_fingerprint(const std::string & id, const std::string & fingerprint_sha256,
        std::string & error, error_code * code) {
    if (fingerprint_sha256.empty() || fingerprint_sha256.size() > 128) {
        set_error(&error, code, error_code::invalid_request,
                "logit fingerprint must be 1..128 bytes");
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        set_error(&error, code, error_code::unknown_checkpoint, "unknown checkpoint: " + id);
        return false;
    }
    it->second.logit_fingerprint = fingerprint_sha256;
    it->second.corrupt = false;
    return true;
}

registry::fingerprint_verdict registry::verify_restore_fingerprint(const std::string & id,
        const std::string & observed_sha256) {
    fingerprint_verdict verdict;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        verdict.detail = "unknown checkpoint: " + id;
        return verdict;
    }
    if (it->second.logit_fingerprint.empty()) {
        verdict.detail = "no reference fingerprint; restore is unverified";
        return verdict;
    }
    verdict.checked = true;
    if (!observed_sha256.empty() && observed_sha256 == it->second.logit_fingerprint) {
        verdict.matched = true;
        verdict.detail = "logit fingerprint matches the reference";
        last_restore_ = {{"id", id}, {"ok", true}, {"detail", verdict.detail},
                {"fingerprint_verified", true}, {"timestamp_ms", now_ms()}};
        return verdict;
    }
    // A mismatch is corruption evidence: quarantine the payload so it can
    // never be restored again.
    it->second.corrupt = true;
    it->second.available = false;
    verdict.corrupt = true;
    verdict.detail = observed_sha256.empty()
            ? "no probe logits were observed"
            : "logit fingerprint mismatch (expected " + it->second.logit_fingerprint.substr(0, 16) +
              "..., observed " + observed_sha256.substr(0, 16) + "...)";
    last_restore_ = {{"id", id}, {"ok", false}, {"detail", verdict.detail},
            {"fingerprint_verified", true}, {"timestamp_ms", now_ms()}};
    return verdict;
}

bool registry::peek_restore(entry & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto & id : restores_) {
        const auto it = entries_.find(id);
        if (it == entries_.end() || !it->second.available || it->second.corrupt) continue;
        out = it->second;
        return true;
    }
    return false;
}

bool registry::pop_restore(const std::string & id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = std::find(restores_.begin(), restores_.end(), id);
    if (it == restores_.end()) return false;
    restores_.erase(it);
    // 1124 - the restore was consumed: this checkpoint is worth more to the
    // residency plan than an equally sized one that was never restored.
    const auto entry = entries_.find(id);
    if (entry != entries_.end()) {
        ++entry->second.restore_count;
        entry->second.last_restored_ms = now_ms();
    }
    return true;
}

bool registry::take_restore(entry & out) {
    std::lock_guard<std::mutex> lock(mutex_);
    while (!restores_.empty()) {
        const std::string id = restores_.front();
        restores_.pop_front();
        const auto it = entries_.find(id);
        if (it == entries_.end() || !it->second.available || it->second.corrupt) continue;
        ++it->second.restore_count;
        it->second.last_restored_ms = now_ms();
        out = it->second;
        return true;
    }
    return false;
}

size_t registry::pending_restores() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return restores_.size();
}

void registry::record_restore(const std::string & id, bool ok, const std::string & detail) {
    std::lock_guard<std::mutex> lock(mutex_);
    last_restore_ = {{"id", id}, {"ok", ok}, {"detail", detail}, {"timestamp_ms", now_ms()}};
}

json registry::restore_status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {{"pending", restores_.size()}, {"last", last_restore_}};
}

bool registry::request_fork(const std::string & id, fork_request request, std::string & error,
        error_code * code) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = entries_.find(id);
    if (it == entries_.end()) {
        set_error(&error, code, error_code::unknown_checkpoint, "unknown checkpoint: " + id);
        return false;
    }
    if (!it->second.available) {
        set_error(&error, code, error_code::checkpoint_evicted,
                "checkpoint data was evicted: " + id);
        return false;
    }
    if (it->second.corrupt) {
        set_error(&error, code, error_code::fingerprint_mismatch,
                "checkpoint was quarantined by a failed logit fingerprint probe: " + id);
        return false;
    }
    if (!it->second.adapter_identity.empty() && !active_adapter_identity_.empty() &&
            it->second.adapter_identity != active_adapter_identity_) {
        set_error(&error, code, error_code::adapter_mismatch,
                "checkpoint adapter stack does not match the active stack: " + id);
        return false;
    }
    if (request.fork_branch == it->second.branch_id) {
        set_error(&error, code, error_code::invalid_request,
                "counterfactual fork cannot reuse the checkpoint branch");
        return false;
    }
    if (request.parent_branch.empty()) request.parent_branch = it->second.branch_id;
    if (request.parent_branch != it->second.branch_id) {
        set_error(&error, code, error_code::invalid_request,
                "counterfactual fork parent does not match the checkpoint branch");
        return false;
    }
    if (request.diff_against.empty()) request.diff_against = request.parent_branch;
    // Idempotent while pending: the first descriptor wins, like restores, and
    // an already queued id is accepted even at the bounds.
    const bool already_queued = std::find(restores_.begin(), restores_.end(), id) != restores_.end();
    if (forks_.find(id) == forks_.end()) {
        if (forks_.size() >= max_pending_forks) {
            set_error(&error, code, error_code::fork_limit_reached,
                    "counterfactual fork limit reached");
            return false;
        }
        if (!already_queued && restores_.size() >= max_pending_restores) {
            set_error(&error, code, error_code::restore_queue_full, "restore queue is full");
            return false;
        }
        if (request.created_at_unix_ms == 0) request.created_at_unix_ms = now_ms();
        forks_.emplace(id, std::move(request));
    }
    if (!already_queued) restores_.push_back(id);
    return true;
}

bool registry::peek_fork(const std::string & id, fork_request & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = forks_.find(id);
    if (it == forks_.end()) return false;
    out = it->second;
    return true;
}

bool registry::attach_fork_branch(const std::string & conversation_id, const std::string & branch_id) {
    if (branch_id.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto & item : forks_) {
        const auto entry = entries_.find(item.first);
        if (entry == entries_.end() || entry->second.conversation_id != conversation_id) continue;
        item.second.fork_branch = branch_id;
        return true;
    }
    return false;
}

bool registry::finish_fork(const std::string & id, bool ok, const std::string & detail) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = forks_.find(id);
    if (it == forks_.end()) return false;
    const auto entry = entries_.find(id);
    last_fork_ = {{"id", id}, {"ok", ok}, {"detail", detail},
            {"conversation_id", entry != entries_.end() ? entry->second.conversation_id : std::string()},
            {"parent_branch", it->second.parent_branch}, {"fork_branch", it->second.fork_branch},
            {"diff_against", it->second.diff_against}, {"diff_ready", false},
            {"timestamp_ms", now_ms()}};
    forks_.erase(it);
    return true;
}

bool registry::record_fork_diff(const std::string & branch_id, json diff) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!last_fork_.is_object()) return false;
    // The branch is archive-assigned and normally a string. Compare the
    // bounded serialized text of any other shape instead of throwing a json
    // type error (the same tolerance used for model-derived archive fields).
    std::string stored_branch;
    if (last_fork_.contains("fork_branch")) {
        const auto & value = last_fork_.at("fork_branch");
        if (value.is_string()) {
            stored_branch = value.get<std::string>();
        } else {
            stored_branch = value.dump();
            if (stored_branch.size() > 512) stored_branch.resize(512);
        }
    }
    if (stored_branch != branch_id) return false;
    last_fork_["diff"]            = std::move(diff);
    last_fork_["diff_ready"]      = true;
    last_fork_["diff_timestamp_ms"] = now_ms();
    return true;
}

json registry::fork_status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    json pending = json::array();
    for (const auto & item : forks_) {
        pending.push_back({{"id", item.first}, {"parent_branch", item.second.parent_branch},
                {"fork_branch", item.second.fork_branch}, {"diff_against", item.second.diff_against},
                {"settings", item.second.settings}, {"created_at_unix_ms", item.second.created_at_unix_ms}});
    }
    return {{"pending", pending}, {"last", last_fork_}};
}

} // namespace server_checkpoint_registry

