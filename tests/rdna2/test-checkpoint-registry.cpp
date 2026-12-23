#include "server-checkpoint-registry.h"

#include <iostream>
#include <limits>
#include <stdexcept>

using namespace server_checkpoint_registry;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        registry r;

        // Stable, field-sensitive IDs.
        const auto id_a = registry::make_id("conv", "main", 1024, kind::prompt_boundary);
        CHECK(id_a == registry::make_id("conv", "main", 1024, kind::prompt_boundary));
        CHECK(id_a != registry::make_id("conv", "main", 2048, kind::prompt_boundary));
        CHECK(id_a != registry::make_id("conv", "other", 1024, kind::prompt_boundary));
        CHECK(id_a != registry::make_id("conv", "main", 1024, kind::decode_window));
        // An explicit KV checkpoint is marked manual: same position, distinct id.
        CHECK(id_a != registry::make_id("conv", "main", 1024, kind::manual));
        CHECK(std::string(kind_name(kind::manual)) == "manual");
        CHECK(id_a.rfind("ckpt-", 0) == 0 && id_a.size() == 21);

        kind parsed;
        CHECK(kind_from_name("manual", parsed) && parsed == kind::manual);
        CHECK(kind_from_name("decode_window", parsed) && parsed == kind::decode_window);
        CHECK(!kind_from_name("bogus", parsed));

        entry e;
        e.k = kind::prompt_boundary;
        e.token_position = 1024;
        e.conversation_id = "conv";
        e.branch_id = "main";
        e.task_id = 7;
        e.size_bytes = 4096;
        const auto id = r.add(e);
        CHECK(id == id_a);

        // Re-adding keeps pin state but updates metadata.
        std::string error;
        CHECK(r.pin(id, true, error));
        CHECK(r.is_pinned(id));
        entry again = e;
        again.size_bytes = 8192;
        CHECK(r.add(again) == id);
        entry stored;
        CHECK(r.get(id, stored));
        CHECK(stored.size_bytes == 8192);
        CHECK(stored.is_persistent);

        // Restore requests: unknown and evicted are refused, valid is queued.
        CHECK(!r.request_restore("ckpt-unknown", error));
        CHECK(r.request_restore(id, error));
        CHECK(r.request_restore(id, error)); // idempotent while pending
        CHECK(r.pending_restores() == 1);
        entry taken;
        CHECK(r.take_restore(taken));
        CHECK(taken.id == id);
        CHECK(!r.take_restore(taken));

        // Counterfactual fork descriptors ride the restore queue and are
        // validated against the checkpoint they fork.
        fork_request fork;
        fork.fork_branch = "branch-what-if";
        CHECK(!r.request_fork("ckpt-unknown", fork, error));
        CHECK(r.request_fork(id, fork, error));
        CHECK(r.request_fork(id, fork, error)); // idempotent while pending
        CHECK(r.pending_restores() == 1);
        fork_request stored_fork;
        CHECK(r.peek_fork(id, stored_fork));
        CHECK(stored_fork.parent_branch == "main"); // defaulted from the checkpoint
        CHECK(stored_fork.diff_against == "main");
        CHECK(stored_fork.fork_branch == "branch-what-if");
        CHECK(r.fork_status()["pending"].size() == 1);
        // The archive assigns the run branch during capture; it completes the
        // descriptor before the slot consumes it.
        CHECK(r.attach_fork_branch("conv", "branch-actual"));
        CHECK(r.peek_fork(id, stored_fork));
        CHECK(stored_fork.fork_branch == "branch-actual");
        CHECK(!r.attach_fork_branch("other-conv", "branch-x"));
        CHECK(r.take_restore(taken));
        CHECK(r.finish_fork(id, true, "diff ready"));
        CHECK(!r.peek_fork(id, stored_fork));
        CHECK(r.fork_status()["last"]["ok"] == true);
        // The tail diff is attached only to the branch the fork ran on.
        CHECK(!r.record_fork_diff("branch-other", json::object()));
        CHECK(r.record_fork_diff("branch-actual", json{{"entries", json::array()}}));
        CHECK(r.fork_status()["last"]["diff_ready"] == true);
        // A fork needs a distinct branch and the checkpoint's own parent.
        fork.fork_branch = "main";
        CHECK(!r.request_fork(id, fork, error));
        fork.fork_branch = "branch-what-if";
        fork.parent_branch = "other";
        CHECK(!r.request_fork(id, fork, error));

        // Availability follows the slot's live set; evicted restores refused.
        CHECK(r.sync_task(7, {}) == 1);
        CHECK(!r.request_restore(id, error));
        CHECK(r.sync_task(7, {id}) == 1);
        CHECK(r.request_restore(id, error));
        r.record_restore(id, true, "restored");
        CHECK(r.restore_status()["last"]["ok"] == true);

        // 1219 - restore logit fingerprints: a reference makes a restore
        // verifiable; a mismatch quarantines the payload.
        {
            registry probe;
            entry item;
            item.conversation_id = "probe";
            item.branch_id = "main";
            item.token_position = 10;
            item.k = kind::decode_window;
            const std::string probe_id = probe.add(item);
            CHECK(!probe.set_logit_fingerprint("ckpt-unknown", "abc", error));
            CHECK(!probe.set_logit_fingerprint(probe_id, "", error));
            entry unverifiable_item = item;
            unverifiable_item.token_position = 11;
            const std::string unverifiable = probe.add(unverifiable_item);
            auto verdict = probe.verify_restore_fingerprint(unverifiable, "anything");
            CHECK(!verdict.checked && !verdict.corrupt); // no reference: not a failure
            CHECK(probe.set_logit_fingerprint(probe_id, "reference-hash", error));
            verdict = probe.verify_restore_fingerprint(probe_id, "reference-hash");
            CHECK(verdict.checked && verdict.matched && !verdict.corrupt);
            CHECK(probe.restore_status()["last"]["fingerprint_verified"] == true);
            verdict = probe.verify_restore_fingerprint(probe_id, "other-hash");
            CHECK(verdict.checked && !verdict.matched && verdict.corrupt);
            error_code code = error_code::none;
            CHECK(!probe.request_restore(probe_id, error, &code));
            CHECK(code == error_code::fingerprint_mismatch);
            entry quarantined;
            CHECK(probe.get(probe_id, quarantined) && quarantined.corrupt && !quarantined.available);
            bool listed_corrupt = false;
            for (const auto & row : probe.list("probe")) {
                if (row.value("id", std::string()) == probe_id) listed_corrupt = row.value("corrupt", false);
            }
            CHECK(listed_corrupt);
            // Re-adding metadata never loses the corruption verdict.
            entry readded = item;
            readded.id = probe_id;
            probe.add(readded);
            CHECK(probe.get(probe_id, quarantined) && quarantined.corrupt);
            // An explicit new reference clears it (an operator decision).
            CHECK(probe.set_logit_fingerprint(probe_id, "reference-hash", error));
            CHECK(probe.get(probe_id, quarantined) && !quarantined.corrupt);
        }

        // Listing filters by conversation and keeps unavailable entries visible.
        entry other = e;
        other.conversation_id = "other";
        other.token_position = 2048;
        r.add(other);
        CHECK(r.list().size() == 2);
        CHECK(r.list("conv").size() == 1);
        r.sync_task(7, {});
        CHECK(r.list("conv").size() == 1); // still listed, now unavailable
        CHECK(r.list("conv")[0]["available"] == false);

        CHECK(r.remove(id));
        CHECK(!r.get(id, stored));

        // 1171 - KV pairing selector for a workspace tool turn: newest
        // available, uncorrupted checkpoint of the exact branch; another
        // conversation never leaks in.
        {
            json entries = json::array();
            entries.push_back({{"id", "ckpt-a"}, {"conversation_id", "conv"}, {"branch_id", "main"}, {"token_position", 10}, {"available", true}});
            entries.push_back({{"id", "ckpt-b"}, {"conversation_id", "conv"}, {"branch_id", "main"}, {"token_position", 20}, {"available", true}});
            entries.push_back({{"id", "ckpt-c"}, {"conversation_id", "conv"}, {"branch_id", "main"}, {"token_position", 30}, {"available", false}});
            entries.push_back({{"id", "ckpt-d"}, {"conversation_id", "conv"}, {"branch_id", "other"}, {"token_position", 40}, {"available", true}});
            entries.push_back({{"id", "ckpt-e"}, {"conversation_id", "conv"}, {"branch_id", "main"}, {"token_position", 25}, {"available", true}, {"corrupt", true}});
            entries.push_back({{"id", "ckpt-f"}, {"conversation_id", "elsewhere"}, {"branch_id", "main"}, {"token_position", 50}, {"available", true}});
            CHECK(newest_available_checkpoint(entries, "conv", "main") == "ckpt-b");
            CHECK(newest_available_checkpoint(entries, "conv", "other") == "ckpt-d");
            CHECK(newest_available_checkpoint(entries, "conv", "") == "ckpt-d");
            CHECK(newest_available_checkpoint(entries, "", "main").empty());
            CHECK(newest_available_checkpoint(json::array(), "conv", "main").empty());
            // A structured field is ignored instead of throwing a type error.
            json tolerant = json::array();
            tolerant.push_back({{"id", "ckpt-g"}, {"conversation_id", "conv"}, {"branch_id", json{{"nested", 1}}}, {"token_position", json{{"bad", 1}}}, {"available", true}});
            CHECK(newest_available_checkpoint(tolerant, "conv", "main") == "ckpt-g");
        }

        // 1110 - the agent-facing KV tool may control only its own conversation's
        // checkpoints; a legacy entry without a conversation is not foreign.
        {
            entry mine;
            mine.conversation_id = "conv";
            entry legacy;
            entry foreign;
            foreign.conversation_id = "other";
            CHECK(agent_scope_allows(mine, "conv"));
            CHECK(!agent_scope_allows(foreign, "conv"));
            CHECK(agent_scope_allows(legacy, "conv"));
            CHECK(!agent_scope_allows(mine, ""));
            CHECK(agent_scope_allows(legacy, ""));
        }

        // 1110 - agent listing cannot be widened to another conversation.
        {
            registry scoped;
            entry own;
            own.conversation_id = "conv";
            own.branch_id = "b";
            own.token_position = 1;
            own.k = kind::prompt_boundary;
            const auto own_id = scoped.add(own);
            entry foreign = own;
            foreign.conversation_id = "other";
            foreign.token_position = 2;
            const auto foreign_id = scoped.add(foreign);
            entry legacy = own;
            legacy.conversation_id = "";
            legacy.token_position = 3;
            const auto legacy_id = scoped.add(legacy);
            const auto listed = scoped.list_for_agent("conv");
            CHECK(listed.size() == 2);
            bool saw_own = false, saw_legacy = false, saw_foreign = false;
            for (const auto & row : listed) {
                const auto row_id = row.value("id", std::string());
                if (row_id == own_id) saw_own = true;
                if (row_id == legacy_id) saw_legacy = true;
                if (row_id == foreign_id) saw_foreign = true;
            }
            CHECK(saw_own && saw_legacy && !saw_foreign);
            CHECK(scoped.list_for_agent("").size() == 1);
        }

        // 1124 - restore-queue telemetry feeds the residency value.
        {
            registry usage;
            entry usage_entry;
            usage_entry.conversation_id = "conv";
            usage_entry.branch_id = "main";
            usage_entry.token_position = 42;
            usage_entry.k = kind::prompt_boundary;
            const auto usage_id = usage.add(usage_entry);
            CHECK(usage.request_restore(usage_id, error));
            CHECK(usage.pop_restore(usage_id));
            entry after_use;
            CHECK(usage.get(usage_id, after_use) && after_use.restore_count == 1);
            CHECK(usage.list("conv")[0]["restore_count"] == 1);
            const auto usage_entries = usage.list("conv");
            CHECK(residency_value(usage_entries, "conv", "main", 42) == 1.0);
            CHECK(residency_value(usage_entries, "conv", "main", 43) == 0.0);
            CHECK(residency_value(usage_entries, "other", "main", 42) == 0.0);
            CHECK(residency_value(usage_entries, "conv", "other", 42) == 0.0);
        }

        // 1124 - explicit residency policy: pinned first, then value density,
        // with per-tier accounting of what was placed where.
        {
            std::vector<residency_candidate> cands = {
                {"hot", 100, 10.0, 5, false},      // density 0.1
                {"dense", 10, 6.0, 4, false},      // density 0.6
                {"pinned", 100, 1.0, 3, true},
                {"worthless", 10, 0.0, 2, false},
                {"legacy-big", 500, 2.0, 1, false},
            };
            const residency_limits lim{150, 200, 300};
            const auto plan = plan_checkpoint_residency(cands, lim);
            CHECK(plan.omitted_pinned.empty());
            CHECK(plan.vram_bytes == 110 && plan.ram_bytes == 100 && plan.ssd_bytes == 0);
            CHECK(plan.count(residency_tier::vram) == 2);
            CHECK(plan.count(residency_tier::ram) == 1);
            CHECK(plan.count(residency_tier::evicted) == 2);
            const auto tier_of = [&](const std::string & id) {
                for (const auto & p : plan.placements) if (p.id == id) return p.tier;
                return residency_tier::evicted;
            };
            CHECK(tier_of("pinned") == residency_tier::vram);
            CHECK(tier_of("dense") == residency_tier::vram);
            CHECK(tier_of("hot") == residency_tier::ram);
            CHECK(tier_of("legacy-big") == residency_tier::evicted);
            CHECK(tier_of("worthless") == residency_tier::evicted);
            const auto account = plan.account();
            CHECK(account.at("vram").at("bytes") == 110);
            CHECK(account.at("vram").at("items") == 2);
            CHECK(account.at("evicted").at("items") == 2);
            CHECK(std::string(residency_tier_name(residency_tier::ssd)) == "ssd");
        }
        // A pinned checkpoint that fits nowhere is reported, and a zero-size
        // item is free.
        {
            std::vector<residency_candidate> cands = {
                {"pinned-huge", 200, 1.0, 1, true},
                {"free", 0, 3.0, 2, false},
            };
            const auto plan = plan_checkpoint_residency(cands, {50, 50, 50});
            CHECK(plan.omitted_pinned.size() == 1 && plan.omitted_pinned[0] == "pinned-huge");
            CHECK(plan.count(residency_tier::vram) == 1);
            CHECK(plan.vram_bytes == 0);
        }
        // Ties are deterministic by id; non-finite values never consume a tier.
        {
            std::vector<residency_candidate> cands = {
                {"b", 10, 1.0, 0, false},
                {"a", 10, 1.0, 0, false},
                {"nan", 10, std::numeric_limits<double>::quiet_NaN(), 0, false},
            };
            const auto plan = plan_checkpoint_residency(cands, {10, 0, 0});
            CHECK(plan.count(residency_tier::vram) == 1);
            bool a_vram = false, b_vram = false;
            for (const auto & p : plan.placements) {
                if (p.id == "a") a_vram = p.tier == residency_tier::vram;
                if (p.id == "b") b_vram = p.tier == residency_tier::vram;
            }
            CHECK(a_vram && !b_vram);
        }

        // The metadata registry is bounded: a new entry evicts an unpinned,
        // unqueued entry instead of growing without limit, and a pinned entry
        // survives.
        {
            registry capped;
            std::string first;
            for (size_t i = 0; i < registry::max_entries; ++i) {
                entry item;
                item.conversation_id = "cap";
                item.branch_id = "b";
                item.token_position = int64_t(i);
                item.k = kind::decode_window;
                const std::string added = capped.add(item);
                CHECK(!added.empty());
                if (i == 0) first = added;
            }
            CHECK(capped.list().size() == registry::max_entries);
            CHECK(capped.pin(first, true, error));
            entry fresh;
            fresh.conversation_id = "cap";
            fresh.token_position = int64_t(1) << 30;
            CHECK(!capped.add(fresh).empty());
            entry stored_first;
            CHECK(capped.get(first, stored_first));
            CHECK(capped.list().size() == registry::max_entries);
        }

        // Reserve capacity: pins are refused at max_pins (typed), so a new
        // checkpoint can always be stored even when everything is pinned.
        {
            registry capped;
            std::vector<std::string> ids;
            ids.reserve(registry::max_entries);
            for (size_t i = 0; i < registry::max_entries; ++i) {
                entry item;
                item.conversation_id = "reserve";
                item.branch_id = "b";
                item.token_position = int64_t(i);
                item.created_at_unix_ms = int64_t(i) + 1;
                const std::string added = capped.add(item);
                CHECK(!added.empty());
                ids.push_back(added);
            }
            error_code code = error_code::none;
            size_t pinned = 0;
            for (const auto & id : ids) {
                std::string pin_error;
                if (!capped.pin(id, true, pin_error, &code)) {
                    CHECK(code == error_code::pin_limit_reached);
                    CHECK(pin_error.find("pin_limit_reached") == 0);
                    break;
                }
                ++pinned;
            }
            CHECK(pinned == registry::max_pins);
            CHECK(capped.pin_count() == registry::max_pins);
            CHECK(code == error_code::pin_limit_reached); // the refusal was typed
            // The reserved slots still hold a fresh checkpoint.
            entry fresh;
            fresh.conversation_id = "reserve";
            fresh.branch_id = "b";
            fresh.token_position = int64_t(1) << 40;
            std::string add_error;
            code = error_code::none;
            const std::string added = capped.add(fresh, &add_error, &code);
            CHECK(!added.empty());
            CHECK(code == error_code::none);
            CHECK(capped.entry_count() == registry::max_entries);
            // Unpinning frees a pin slot again.
            CHECK(capped.pin(ids.front(), false, error));
            CHECK(capped.pin(ids.front(), true, error));
            CHECK(capped.pin_count() == registry::max_pins);
        }

        // Eviction order: unavailable first, then oldest created, pinned kept.
        {
            registry evict;
            std::string first, second, third;
            entry one;
            one.conversation_id = "evict";
            one.branch_id = "b";
            one.token_position = 1;
            one.created_at_unix_ms = 10;
            first = evict.add(one);
            entry two = one;
            two.token_position = 2;
            two.created_at_unix_ms = 20;
            second = evict.add(two);
            entry three = one;
            three.token_position = 3;
            three.created_at_unix_ms = 5;
            third = evict.add(three); // oldest by creation time
            CHECK(evict.pin(first, true, error));
            // Make the newest entry unavailable: it is evicted before the
            // older available ones even though it is newer.
            CHECK(evict.sync_task(-1, {first, third}) == 1);
            for (size_t i = evict.entry_count(); i < registry::max_entries; ++i) {
                entry filler = one;
                filler.token_position = int64_t(1000 + i);
                filler.created_at_unix_ms = int64_t(1000 + i);
                CHECK(!evict.add(filler).empty());
            }
            CHECK(evict.entry_count() == registry::max_entries);
            entry next = one;
            next.token_position = 999999;
            next.created_at_unix_ms = 999999;
            CHECK(!evict.add(next).empty());
            entry stored;
            CHECK(evict.get(first, stored));   // pinned survives
            CHECK(evict.get(third, stored));   // older available survives the first pass
            CHECK(!evict.get(second, stored)); // unavailable was evicted first
            // Now the oldest available (third, created 5) goes next.
            entry another = next;
            another.token_position = 1000001;
            CHECK(!evict.add(another).empty());
            CHECK(!evict.get(third, stored));
            CHECK(evict.get(first, stored));
        }

        // Restore-queue refusals are typed too, and forks are bounded so the
        // reserved slots stay a real guarantee.
        {
            registry bounded;
            std::vector<std::string> ids;
            for (int i = 0; i < 10; ++i) {
                entry item;
                item.conversation_id = "queue";
                item.branch_id = "branch-" + std::to_string(i);
                item.token_position = i;
                ids.push_back(bounded.add(item));
            }
            for (int i = 0; i < int(registry::max_pending_restores); ++i) {
                CHECK(bounded.request_restore(ids[i], error));
            }
            error_code code = error_code::none;
            std::string queue_error;
            CHECK(!bounded.request_restore(ids[8], queue_error, &code));
            CHECK(code == error_code::restore_queue_full);

            // Forks ride the same queue; drain it so the fork table itself is
            // what the next refusal reports.
            entry drained;
            for (int i = 0; i < int(registry::max_pending_restores); ++i) CHECK(bounded.take_restore(drained));
            fork_request fork;
            for (int i = 0; i < int(registry::max_pending_forks); ++i) {
                fork.fork_branch = "fork-" + std::to_string(i);
                CHECK(bounded.request_fork(ids[i], fork, error));
                CHECK(bounded.take_restore(drained));
            }
            fork.fork_branch = "fork-overflow";
            code = error_code::none;
            CHECK(!bounded.request_fork(ids[8], fork, error, &code));
            CHECK(code == error_code::fork_limit_reached);
            CHECK(bounded.protected_entry(ids[0]));
        }

        // Guaranteed free slot under worst-case pressure: max pins plus a full
        // restore queue and fork table still leaves an evictable entry.
        {
            registry pressure;
            std::vector<std::string> ids;
            for (size_t i = 0; i < registry::max_entries; ++i) {
                entry item;
                item.conversation_id = "pressure";
                item.branch_id = "branch-" + std::to_string(i);
                item.token_position = int64_t(i);
                item.created_at_unix_ms = int64_t(i) + 1;
                ids.push_back(pressure.add(item));
            }
            std::string pin_error;
            for (size_t i = 0; i < registry::max_pins; ++i) CHECK(pressure.pin(ids[i], true, pin_error));
            for (size_t i = registry::max_pins; i < registry::max_pins + registry::max_pending_restores; ++i) {
                fork_request fork;
                fork.fork_branch = "pressure-fork-" + std::to_string(i);
                CHECK(pressure.request_fork(ids[i], fork, error));
                CHECK(pressure.request_restore(ids[i], error)); // idempotent, already queued
            }
            entry fresh;
            fresh.conversation_id = "pressure";
            fresh.branch_id = "fresh";
            fresh.token_position = 1;
            error_code code = error_code::none;
            CHECK(!pressure.add(fresh, &error, &code).empty());
            CHECK(code == error_code::none);
            CHECK(pressure.entry_count() == registry::max_entries);
        }

        std::cout << "PASS checkpoint_registry checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL checkpoint_registry checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}

