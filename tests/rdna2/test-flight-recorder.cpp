#include "../../tools/server/server-flight-recorder.h"

#include <atomic>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using server_flight_recorder::admission;
using server_flight_recorder::flight_recorder;
using server_flight_recorder::json;
using server_flight_recorder::record_fields;
using server_flight_recorder::reason;
using server_flight_recorder::stage;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("check failed"); } } while (0)

static std::string hash(char c) { return std::string(64, c); }

static record_fields fields(const std::string & scope, int64_t prompt_tokens) {
    record_fields value;
    value.scope_hash = scope;
    value.prefix_hash = hash('b');
    value.operation_id = "cit-" + hash('c');
    value.where = stage::cache_admission;
    value.decision = admission::refused;
    value.why = reason::memory_pressure;
    value.duration_ms = 17;
    value.prompt_tokens = prompt_tokens;
    value.generated_tokens = 5;
    value.cache_tokens = 4096;
    value.available_memory_bytes = 1024;
    value.required_memory_bytes = 2048;
    value.payload_bytes = 8192;
    value.workspace_available_bytes = 512;
    value.workspace_required_bytes = 1024;
    return value;
}

static void test_ring_eviction_and_scope_filter() {
    flight_recorder recorder(3);
    const auto scope_a = hash('a');
    const auto scope_b = hash('d');
    CHECK(recorder.record(fields(scope_a, 1)) == 1);
    CHECK(recorder.record(fields(scope_b, 2)) == 2);
    CHECK(recorder.record(fields(scope_a, 3)) == 3);
    CHECK(recorder.record(fields(scope_b, 4)) == 4); // sequence 1 is evicted

    const json snap_a = recorder.snapshot(scope_a);
    CHECK(snap_a.at("entries").size() == 1);
    CHECK(snap_a.at("entries").at(0).at("sequence").get<uint64_t>() == 3);
    CHECK(snap_a.at("entries").at(0).at("scope_hash").get<std::string>() == scope_a);
    const json snap_b = recorder.snapshot(scope_b);
    CHECK(snap_b.at("entries").size() == 2);
    CHECK(snap_b.at("entries").at(0).at("sequence").get<uint64_t>() == 2);
    CHECK(snap_b.at("entries").at(1).at("sequence").get<uint64_t>() == 4);
    CHECK(recorder.snapshot(hash('e')).at("entries").empty());
    CHECK(recorder.snapshot("not-a-hash").at("entries").empty());
}

static void test_typed_metadata_and_payload_budget() {
    flight_recorder recorder;
    const auto scope = hash('a');
    auto value = fields(scope, 123);
    CHECK(recorder.record(value) == 1);
    const json snap = recorder.snapshot(scope);
    const auto & item = snap.at("entries").at(0);
    CHECK(item.at("prefix_hash").get<std::string>() == hash('b'));
    CHECK(item.at("operation_id").get<std::string>() == "cit-" + hash('c'));
    CHECK(item.at("stage").get<std::string>() == "cache_admission");
    CHECK(item.at("admission").get<std::string>() == "refused");
    CHECK(item.at("reason").get<std::string>() == "memory_pressure");
    CHECK(item.at("prompt_tokens").get<int64_t>() == 123);
    CHECK(item.at("available_memory_bytes").get<int64_t>() == 1024);
    CHECK(item.at("payload_bytes").get<int64_t>() == 8192);
    CHECK(item.at("required_memory_bytes").get<int64_t>() == 2048);
    CHECK(item.at("workspace_available_bytes").get<int64_t>() == 512);
    CHECK(item.at("workspace_required_bytes").get<int64_t>() == 1024);
    CHECK(snap.dump().size() <= server_flight_recorder::max_snapshot_bytes);
    CHECK(recorder.capacity() == server_flight_recorder::max_entries);

    // The typed API has no free-text field. Malformed identifier fields are
    // rejected before entering the ring, rather than truncated into valid IDs.
    value.prefix_hash = std::string(1024 * 1024, 'x');
    CHECK(recorder.record(value) == 0);
    CHECK(recorder.snapshot(scope).at("entries").size() == 1);
}

static void test_dump_boundary_and_worst_case_size() {
    flight_recorder recorder;
    auto value = fields(hash('a'), std::numeric_limits<int64_t>::max());
    value.available_memory_bytes = value.required_memory_bytes = value.payload_bytes =
            value.workspace_available_bytes = value.workspace_required_bytes = std::numeric_limits<int64_t>::max();
    size_t writes = 0;
    auto sink = [&](uint64_t sequence, const json & snapshot) {
        ++writes;
        CHECK(sequence != 0);
        CHECK(snapshot.at("entries").size() == server_flight_recorder::max_entries);
        CHECK(snapshot.dump().size() <= server_flight_recorder::max_snapshot_bytes);
    };
    for (size_t i = 0; i < server_flight_recorder::max_entries; ++i)
        CHECK(server_flight_recorder::record_and_maybe_dump(recorder, value, false, sink) != 0);
    CHECK(writes == 0); // Successful recording never calls a durable sink.
    CHECK(server_flight_recorder::record_and_maybe_dump(recorder, value, true, sink) != 0);
    CHECK(writes == 1);
    value.prefix_hash = "private prompt must never reach the sink";
    CHECK(server_flight_recorder::record_and_maybe_dump(recorder, value, true, sink) == 0);
    CHECK(writes == 1);
}

static void test_concurrent_sequence_ids() {
    flight_recorder recorder(128);
    const auto scope = hash('f');
    std::atomic<bool> rejected{false};
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&recorder, &scope, &rejected, i]() {
            for (int j = 0; j < 16; ++j) {
                auto value = fields(scope, i * 16 + j);
                if (recorder.record(value) == 0) rejected.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto & worker : workers) worker.join();
    CHECK(!rejected.load(std::memory_order_relaxed));
    const json snap = recorder.snapshot(scope);
    CHECK(snap.at("entries").size() == 64);
    uint64_t previous = 0;
    for (size_t i = 0; i < snap.at("entries").size(); ++i) {
        const auto sequence = snap.at("entries").at(i).at("sequence").get<uint64_t>();
        CHECK(sequence > previous);
        previous = sequence;
    }
}

int main() {
    try {
        test_ring_eviction_and_scope_filter();
        test_typed_metadata_and_payload_budget();
        test_concurrent_sequence_ids();
        test_dump_boundary_and_worst_case_size();
        std::printf("flight recorder: %u assertions passed\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "flight recorder test failed after %u assertions: %s\n", checks, e.what());
        return 1;
    }
}
