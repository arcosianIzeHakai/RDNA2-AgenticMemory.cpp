#include "../../tools/server/server-rolling-capture.h"

#include <cassert>
static unsigned checks=0;
#define CHECK(...) do {++checks;if(!(__VA_ARGS__))throw std::runtime_error("rolling capture check failed at line "+std::to_string(__LINE__));} while(0)
#include <cstdio>
#include <stdexcept>

static server_rolling_snapshot_id make_id() {
    server_rolling_snapshot_id id;
    id.request_epoch = 10;
    id.slot_epoch = 4;
    id.slot_id = 0;
    id.profile = "profile";
    id.chat_id = "chat";
    id.branch_id = "branch-a";
    id.prefix_revision = 12;
    id.prefix_hash = "sha256:prefix";
    id.token_count = 128;
    id.tool_hash = "sha256:tools";
    id.model_id = "model";
    id.fingerprint = "sha256:fingerprint";
    return id;
}

static void test_response_returns_before_idle_export() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling_k", "rolling_v"}) == server_rolling_enqueue_result::queued);
    // Queueing is metadata-only; it performs no export before the response returns.
    CHECK(controller.state() == server_rolling_capture_state::queued);
    CHECK(controller.remaining_kinds() == 2);
    server_rolling_snapshot_id peeked;
    std::string kind;
    CHECK(controller.peek(peeked, kind) && peeked == id && kind == "rolling_k");
    CHECK(controller.state() == server_rolling_capture_state::queued);

    server_rolling_capture_ticket ticket;
    CHECK(controller.claim(id, id, ticket) == server_rolling_claim_result::claimed);
    CHECK(ticket.kind == "rolling_k");
    CHECK(controller.record_kind(ticket, id, server_rolling_kind_result::durable_success) ==
            server_rolling_record_result::pending);
    CHECK(controller.state() == server_rolling_capture_state::pending);
}

static void test_yield_and_failure_retain_pending_obligation() {
    for (const auto outcome : {server_rolling_kind_result::yielded, server_rolling_kind_result::failed}) {
        server_rolling_capture_controller controller;
        const auto id = make_id();
        CHECK(controller.enqueue_completed(id, {"rolling"}) == server_rolling_enqueue_result::queued);
        server_rolling_capture_ticket ticket;
        CHECK(controller.claim(id, id, ticket) == server_rolling_claim_result::claimed);
        CHECK(controller.record_kind(ticket, id, outcome) == server_rolling_record_result::pending);
        CHECK(controller.state() == server_rolling_capture_state::pending);
        CHECK(controller.remaining_kinds() == 1);
        CHECK(controller.before_mutation(id) == server_rolling_mutation_result::drain_required);
    }
}

static void test_all_kinds_must_be_durable_before_commit() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling_k", "rolling_v"}) == server_rolling_enqueue_result::queued);
    server_rolling_capture_ticket ticket;
    CHECK(controller.claim(id, id, ticket) == server_rolling_claim_result::claimed);
    CHECK(controller.record_kind(ticket, id, server_rolling_kind_result::durable_success) ==
            server_rolling_record_result::pending);
    CHECK(controller.state() == server_rolling_capture_state::pending);
    CHECK(controller.remaining_kinds() == 1);
    CHECK(controller.claim(id, id, ticket) == server_rolling_claim_result::claimed);
    CHECK(ticket.kind == "rolling_v");
    CHECK(controller.record_kind(ticket, id, server_rolling_kind_result::durable_success) ==
            server_rolling_record_result::committed);
    CHECK(controller.state() == server_rolling_capture_state::committed);
    CHECK(controller.remaining_kinds() == 0);
    CHECK(controller.before_mutation(id) == server_rolling_mutation_result::no_drain_required);
}

static void test_stale_live_identity_never_acknowledges_publish() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling"}) == server_rolling_enqueue_result::queued);
    server_rolling_capture_ticket ticket;
    CHECK(controller.claim(id, id, ticket) == server_rolling_claim_result::claimed);
    auto changed = id;
    changed.branch_id = "branch-b";
    CHECK(controller.record_kind(ticket, changed, server_rolling_kind_result::durable_success) ==
            server_rolling_record_result::stale_identity);
    CHECK(controller.state() == server_rolling_capture_state::pending);
    CHECK(controller.remaining_kinds() == 1);
    CHECK(controller.before_mutation(changed) == server_rolling_mutation_result::fail_closed_mismatch);
    CHECK(controller.before_mutation(id) == server_rolling_mutation_result::drain_required);
}

static void test_duplicate_enqueue_does_not_reset_progress() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling_k", "rolling_v"}) == server_rolling_enqueue_result::queued);
    server_rolling_capture_ticket ticket;
    CHECK(controller.claim(id, id, ticket) == server_rolling_claim_result::claimed);
    CHECK(controller.record_kind(ticket, id, server_rolling_kind_result::durable_success) ==
            server_rolling_record_result::pending);
    CHECK(controller.enqueue_completed(id, {"rolling_k", "rolling_v"}) == server_rolling_enqueue_result::duplicate);
    CHECK(controller.remaining_kinds() == 1);
    server_rolling_snapshot_id peeked;
    std::string next;
    CHECK(controller.peek(peeked, next) && next == "rolling_v");
}

static void test_new_request_branch_or_slot_mutation_requires_drain_first() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling"}) == server_rolling_enqueue_result::queued);
    CHECK(controller.before_mutation(id) == server_rolling_mutation_result::drain_required);
    server_rolling_capture_ticket ticket;
    for (int mutation = 0; mutation < 3; ++mutation) {
        auto changed = id;
        if (mutation == 0) ++changed.request_epoch;
        if (mutation == 1) changed.branch_id = "branch-b";
        if (mutation == 2) ++changed.slot_epoch;
        CHECK(controller.claim(id, changed, ticket) == server_rolling_claim_result::stale_identity);
        CHECK(controller.before_mutation(changed) == server_rolling_mutation_result::fail_closed_mismatch);
        CHECK(controller.state() == server_rolling_capture_state::queued);
    }
}

static void test_late_stop_cannot_cancel_completed_capture() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling"}) == server_rolling_enqueue_result::queued);
    CHECK(!controller.cancel_candidate(id));
    CHECK(controller.state() == server_rolling_capture_state::queued);

    auto partial = id;
    ++partial.request_epoch;
    // A completed generation must be durably drained before a new candidate
    // can occupy the single entry; late Stop cannot bypass that obligation.
    CHECK(controller.begin_candidate(partial, {"rolling"}) == server_rolling_enqueue_result::rejected);
    server_rolling_capture_ticket ticket;
    CHECK(controller.claim(id,id,ticket)==server_rolling_claim_result::claimed);
    CHECK(controller.record_kind(ticket,id,server_rolling_kind_result::durable_success)==server_rolling_record_result::committed);
    CHECK(controller.begin_candidate(partial, {"rolling"}) == server_rolling_enqueue_result::queued);
    CHECK(controller.cancel_candidate(partial));
    CHECK(controller.state() == server_rolling_capture_state::cancelled);

    auto invalid = partial;
    ++invalid.request_epoch;
    CHECK(controller.begin_candidate(invalid, {"rolling"}) == server_rolling_enqueue_result::queued);
    CHECK(controller.invalidate_candidate(invalid));
    CHECK(controller.state() == server_rolling_capture_state::invalidated);
}

static void test_shutdown_plan_is_bounded_and_retains_pending_metadata() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling_k", "rolling_v"}) == server_rolling_enqueue_result::queued);
    const auto empty = controller.shutdown_plan(0);
    CHECK(empty.action == server_rolling_shutdown_action::nothing_to_drain);
    const auto limited = controller.shutdown_plan(1);
    CHECK(limited.action == server_rolling_shutdown_action::drain_pending && limited.max_attempts == 1);
    const auto full = controller.shutdown_plan(1000);
    CHECK(full.action == server_rolling_shutdown_action::drain_pending && full.max_attempts == 2);
    CHECK(controller.state() == server_rolling_capture_state::queued);
    CHECK(controller.remaining_kinds() == 2);
}

static void test_bounds_reject_without_replacing_existing_pending_capture() {
    server_rolling_capture_controller controller;
    const auto id = make_id();
    CHECK(controller.enqueue_completed(id, {"rolling"}) == server_rolling_enqueue_result::queued);
    const auto original_bytes = controller.metadata_bytes();

    auto other = id;
    ++other.request_epoch;
    CHECK(controller.enqueue_completed(other, {"rolling"}) == server_rolling_enqueue_result::rejected);
    auto oversized = id;
    oversized.profile.assign(server_rolling_capture_controller::MAX_PROFILE_BYTES + 1, 'p');
    CHECK(controller.enqueue_completed(oversized, {"rolling"}) == server_rolling_enqueue_result::rejected);
    std::vector<std::string> too_many(server_rolling_capture_controller::MAX_KINDS + 1, "k");
    CHECK(controller.enqueue_completed(other, too_many) == server_rolling_enqueue_result::rejected);

    CHECK(controller.state() == server_rolling_capture_state::queued);
    CHECK(controller.metadata_bytes() == original_bytes);
    CHECK(controller.remaining_kinds() == 1);
    CHECK(controller.before_mutation(id) == server_rolling_mutation_result::drain_required);
}

static void test_production_rolling_kind_and_identity_bounds_are_admitted() {
    server_rolling_capture_controller controller;
    auto id = make_id();
    id.profile.assign(server_rolling_capture_controller::MAX_PROFILE_BYTES, 'p');
    id.chat_id.assign(server_rolling_capture_controller::MAX_CHAT_ID_BYTES, 'c');
    id.branch_id.assign(server_rolling_capture_controller::MAX_BRANCH_ID_BYTES, 'b');
    id.model_id.assign(server_rolling_capture_controller::MAX_MODEL_ID_BYTES, 'm');

    std::vector<std::string> kinds;
    for (size_t i = 0; i < server_rolling_capture_controller::MAX_KINDS; ++i) {
        std::string digest(64, 'a');
        digest[0] = "0123456789abcdef"[i];
        const std::string kind = "rolling_" + digest;
        CHECK(kind.size() == server_rolling_capture_controller::MAX_KIND_BYTES);
        kinds.push_back(kind);
    }
    CHECK(controller.enqueue_completed(id, kinds) == server_rolling_enqueue_result::queued);
    CHECK(controller.state() == server_rolling_capture_state::queued);
    CHECK(controller.remaining_kinds() == server_rolling_capture_controller::MAX_KINDS);
    CHECK(controller.metadata_bytes() <= server_rolling_capture_controller::MAX_METADATA_BYTES);
    server_rolling_snapshot_id captured;
    std::string next;
    CHECK(controller.peek(captured, next) && captured == id && next == kinds.front());
}

int main() {
    try {
        test_response_returns_before_idle_export();
        test_yield_and_failure_retain_pending_obligation();
        test_all_kinds_must_be_durable_before_commit();
        test_stale_live_identity_never_acknowledges_publish();
        test_duplicate_enqueue_does_not_reset_progress();
        test_new_request_branch_or_slot_mutation_requires_drain_first();
        test_late_stop_cannot_cancel_completed_capture();
        test_shutdown_plan_is_bounded_and_retains_pending_metadata();
        test_bounds_reject_without_replacing_existing_pending_capture();
        test_production_rolling_kind_and_identity_bounds_are_admitted();
        std::printf("rolling capture controller: %u model-free checks passed\n",checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "rolling capture controller fixture failed: %s\n", error.what());
        return 1;
    }
}
