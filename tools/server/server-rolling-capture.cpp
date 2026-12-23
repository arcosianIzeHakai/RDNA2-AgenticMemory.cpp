#include "server-rolling-capture.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <unordered_set>

bool server_rolling_snapshot_id::operator==(const server_rolling_snapshot_id & other) const {
    return request_epoch == other.request_epoch && slot_epoch == other.slot_epoch && slot_id == other.slot_id &&
            profile == other.profile && chat_id == other.chat_id && branch_id == other.branch_id &&
            prefix_revision == other.prefix_revision && prefix_hash == other.prefix_hash &&
            token_count == other.token_count && tool_hash == other.tool_hash && model_id == other.model_id &&
            fingerprint == other.fingerprint;
}

bool server_rolling_capture_controller::valid_metadata(
        const server_rolling_snapshot_id & id, const std::vector<std::string> & kinds,
        size_t & metadata_bytes) {
    metadata_bytes = 0;
    const auto add = [&metadata_bytes](size_t bytes, size_t maximum) {
        if (bytes == 0 || bytes > maximum || bytes > MAX_METADATA_BYTES - metadata_bytes) return false;
        metadata_bytes += bytes;
        return true;
    };
    if (id.request_epoch == 0 || id.slot_epoch == 0 || id.slot_id < 0 || id.token_count == 0 ||
            kinds.empty() || kinds.size() > MAX_KINDS ||
            !add(id.profile.size(), MAX_PROFILE_BYTES) || !add(id.chat_id.size(), MAX_CHAT_ID_BYTES) ||
            !add(id.branch_id.size(), MAX_BRANCH_ID_BYTES) || !add(id.prefix_hash.size(), MAX_HASH_BYTES) ||
            !add(id.tool_hash.size(), MAX_HASH_BYTES) || !add(id.model_id.size(), MAX_MODEL_ID_BYTES) ||
            !add(id.fingerprint.size(), MAX_HASH_BYTES)) return false;
    std::unordered_set<std::string> unique;
    for (const auto & kind : kinds) {
        if (!add(kind.size(), MAX_KIND_BYTES) || !unique.insert(kind).second) return false;
    }
    return true;
}

bool server_rolling_capture_controller::same_entry(const server_rolling_snapshot_id & id) const {
    return !(state_ == server_rolling_capture_state::empty) && id_ == id;
}

size_t server_rolling_capture_controller::next_pending_kind() const {
    for (size_t i = 0; i < kinds_.size(); ++i) {
        if (!kinds_[i].durable) return i;
    }
    return kinds_.size();
}

server_rolling_enqueue_result server_rolling_capture_controller::begin_candidate(
        const server_rolling_snapshot_id & id, const std::vector<std::string> & kinds) {
    size_t ignored_bytes = 0;
    if (!valid_metadata(id, kinds, ignored_bytes)) return server_rolling_enqueue_result::rejected;
    if (same_entry(id)) {
        const bool same_kinds = kinds.size() == kinds_.size() && std::equal(kinds.begin(), kinds.end(), kinds_.begin(),
                [](const std::string & requested, const kind_entry & stored) { return requested == stored.name; });
        return same_kinds ? server_rolling_enqueue_result::duplicate : server_rolling_enqueue_result::rejected;
    }
    if (state_ == server_rolling_capture_state::queued || state_ == server_rolling_capture_state::pending ||
            state_ == server_rolling_capture_state::exporting) return server_rolling_enqueue_result::rejected;

    id_ = id;
    kinds_.clear();
    kinds_.reserve(kinds.size());
    for (const auto & kind : kinds) kinds_.push_back({kind, false});
    state_ = server_rolling_capture_state::queued;
    active_ticket_serial_ = 0;
    active_kind_ = 0;
    mandatory_drain_ = false;
    return server_rolling_enqueue_result::queued;
}

bool server_rolling_capture_controller::mark_completed(const server_rolling_snapshot_id & id) {
    if (!same_entry(id) || state_ != server_rolling_capture_state::queued) return false;
    mandatory_drain_ = true;
    return true;
}

bool server_rolling_capture_controller::cancel_candidate(const server_rolling_snapshot_id & id) {
    if (!same_entry(id) || state_ != server_rolling_capture_state::queued || mandatory_drain_) return false;
    state_ = server_rolling_capture_state::cancelled;
    return true;
}

bool server_rolling_capture_controller::invalidate_candidate(const server_rolling_snapshot_id & id) {
    if (!same_entry(id) || state_ != server_rolling_capture_state::queued || mandatory_drain_) return false;
    state_ = server_rolling_capture_state::invalidated;
    return true;
}

server_rolling_enqueue_result server_rolling_capture_controller::enqueue_completed(
        const server_rolling_snapshot_id & id, const std::vector<std::string> & kinds) {
    const auto result = begin_candidate(id, kinds);
    if (result == server_rolling_enqueue_result::duplicate && same_entry(id) &&
            state_ == server_rolling_capture_state::queued && !mandatory_drain_) {
        return mark_completed(id) ? server_rolling_enqueue_result::queued : server_rolling_enqueue_result::rejected;
    }
    if (result != server_rolling_enqueue_result::queued) return result;
    if (!mark_completed(id)) {
        state_ = server_rolling_capture_state::invalidated;
        return server_rolling_enqueue_result::rejected;
    }
    return server_rolling_enqueue_result::queued;
}

server_rolling_capture_state server_rolling_capture_controller::state() const {
    return state_;
}

bool server_rolling_capture_controller::peek(
        server_rolling_snapshot_id & id, std::string & next_kind) const {
    if (!mandatory_drain_ ||
            (state_ != server_rolling_capture_state::queued && state_ != server_rolling_capture_state::pending)) return false;
    const size_t next = next_pending_kind();
    if (next >= kinds_.size()) return false;
    id = id_;
    next_kind = kinds_[next].name;
    return true;
}

server_rolling_claim_result server_rolling_capture_controller::claim(
        const server_rolling_snapshot_id & expected, const server_rolling_snapshot_id & live,
        server_rolling_capture_ticket & ticket) {
    ticket = {};
    if (state_ != server_rolling_capture_state::queued && state_ != server_rolling_capture_state::pending) {
        return state_ == server_rolling_capture_state::empty || state_ == server_rolling_capture_state::committed ||
                state_ == server_rolling_capture_state::cancelled || state_ == server_rolling_capture_state::invalidated
                ? server_rolling_claim_result::no_work : server_rolling_claim_result::invalid_state;
    }
    if (!mandatory_drain_) return server_rolling_claim_result::invalid_state;
    if (!same_entry(expected)) return server_rolling_claim_result::stale_identity;
    if (!(expected == live)) return server_rolling_claim_result::stale_identity;
    const size_t next = next_pending_kind();
    if (next >= kinds_.size()) return server_rolling_claim_result::no_work;
    if (next_ticket_serial_ == 0 || next_ticket_serial_ == std::numeric_limits<uint64_t>::max()) next_ticket_serial_ = 1;
    active_ticket_serial_ = next_ticket_serial_++;
    active_kind_ = next;
    ticket.serial = active_ticket_serial_;
    ticket.kind = kinds_[next].name;
    state_ = server_rolling_capture_state::exporting;
    return server_rolling_claim_result::claimed;
}

server_rolling_record_result server_rolling_capture_controller::record_kind(
        const server_rolling_capture_ticket & ticket, const server_rolling_snapshot_id & live,
        server_rolling_kind_result result) {
    if (state_ != server_rolling_capture_state::exporting || !ticket ||
            ticket.serial != active_ticket_serial_ || active_kind_ >= kinds_.size() ||
            ticket.kind != kinds_[active_kind_].name) return server_rolling_record_result::invalid_ticket;
    if (!(live == id_)) {
        // Do not acknowledge a potentially stale publish. Keep the mandatory
        // obligation pending so the caller fails the mutation closed.
        state_ = server_rolling_capture_state::pending;
        active_ticket_serial_ = 0;
        return server_rolling_record_result::stale_identity;
    }
    active_ticket_serial_ = 0;
    if (result != server_rolling_kind_result::durable_success) {
        state_ = server_rolling_capture_state::pending;
        return server_rolling_record_result::pending;
    }
    kinds_[active_kind_].durable = true;
    if (next_pending_kind() == kinds_.size()) {
        state_ = server_rolling_capture_state::committed;
        mandatory_drain_ = false;
        return server_rolling_record_result::committed;
    }
    state_ = server_rolling_capture_state::pending;
    return server_rolling_record_result::pending;
}

server_rolling_mutation_result server_rolling_capture_controller::before_mutation(
        const server_rolling_snapshot_id & live) const {
    if (!mandatory_drain_ || state_ == server_rolling_capture_state::committed ||
            state_ == server_rolling_capture_state::cancelled || state_ == server_rolling_capture_state::invalidated ||
            state_ == server_rolling_capture_state::empty) return server_rolling_mutation_result::no_drain_required;
    if (!(live == id_)) return server_rolling_mutation_result::fail_closed_mismatch;
    return server_rolling_mutation_result::drain_required;
}

server_rolling_shutdown_plan server_rolling_capture_controller::shutdown_plan(size_t bounded_attempts) const {
    if (!mandatory_drain_ || state_ == server_rolling_capture_state::committed ||
            state_ == server_rolling_capture_state::cancelled || state_ == server_rolling_capture_state::invalidated ||
            state_ == server_rolling_capture_state::empty || bounded_attempts == 0) return {};
    return {server_rolling_shutdown_action::drain_pending,
            std::min({bounded_attempts, remaining_kinds(), MAX_KINDS})};
}

size_t server_rolling_capture_controller::remaining_kinds() const {
    return static_cast<size_t>(std::count_if(kinds_.begin(), kinds_.end(), [](const kind_entry & item) {
        return !item.durable;
    }));
}

size_t server_rolling_capture_controller::metadata_bytes() const {
    if (state_ == server_rolling_capture_state::empty) return 0;
    return id_.profile.size() + id_.chat_id.size() + id_.branch_id.size() + id_.prefix_hash.size() +
            id_.tool_hash.size() + id_.model_id.size() + id_.fingerprint.size() +
            std::accumulate(kinds_.begin(), kinds_.end(), size_t(0), [](size_t bytes, const kind_entry & item) {
                return bytes + item.name.size();
            });
}
