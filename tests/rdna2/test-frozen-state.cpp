#include "../../tools/server/server-frozen-state.h"

#include <cstdio>
#include <stdexcept>
#include <string>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); throw std::runtime_error("frozen-state check failed"); } } while (0)

static common_json fixture() {
    return {{"schema",1},{"frontier",{{"sha256",std::string(64,'a')},{"count",3}}},
            {"goal",{{"text","Keep this goal"},{"source_id","source-a"},{"role","user"}}},
            {"current_step",{{"text","Current step"},{"source_id","source-b"},{"role","assistant"}}},
            {"tool_activity_manifest",{{"pending_calls",common_json::array()}}},
            {"identifier_ledger",common_json::array({{{"text","ID-1234"},{"source_id","source-c"}}})},
            {"key_values",common_json::array()},{"tool_activity",common_json::array()},
            {"open_items",common_json::array()},{"decisions",common_json::array()},{"constraints",common_json::array()}};
}

static void test_normal_preview_is_unchanged() {
    const common_json original = fixture();
    const auto bounded = server_frozen_state::bound(original);
    CHECK(bounded.valid && bounded.projection == server_frozen_state::mode::bounded_preview);
    CHECK(bounded.state.dump_safe() == original.dump_safe());
}

static void test_utf8_boundary_trimming_is_byte_bounded() {
    common_json state = fixture();
    std::string text(1023,'a');
    text += "\xc3\xa9";
    state["goal"]["text"] = text;
    const auto bounded = server_frozen_state::bound(std::move(state));
    CHECK(bounded.valid && bounded.projection == server_frozen_state::mode::bounded_preview);
    const auto preview = bounded.state["goal"]["text"].get<std::string>();
    CHECK(preview.size() == 1023 && preview.back() == 'a');
}

static void test_revision_envelope_keeps_final_summary_under_eight_kib() {
    common_json state = fixture();
    state["near_boundary"] = "";
    const size_t base = state.dump().size();
    CHECK(base < 8100);
    state["near_boundary"] = std::string(8100 - base, 'x');
    CHECK(state.dump().size() == 8100);
    auto bounded = server_frozen_state::bound(std::move(state));
    // Normal array pruning may already make this fit. Both modes must leave
    // enough room for the caller's final revision field.
    CHECK(bounded.valid);
    CHECK(bounded.state.dump().size() <= server_frozen_state::MAX_WITHOUT_REVISION_BYTES);
    bounded.state["revision_sha256"] = std::string(64, 'f');
    CHECK(bounded.state.dump().size() <= 8192);
}

static void test_escaped_fields_and_unknown_metadata_fall_back_safely() {
    common_json escaped = fixture();
    escaped["goal"]["text"] = std::string(3000,'\0');
    escaped["current_step"]["text"] = std::string(3000,'\0');
    const auto escaped_result = server_frozen_state::bound(std::move(escaped));
    CHECK(escaped_result.valid && escaped_result.projection == server_frozen_state::mode::archive_only);
    CHECK(escaped_result.state.dump_safe().size() <= 4096);
    CHECK(escaped_result.state["frontier"]["sha256"].get<std::string>() == std::string(64,'a'));
    CHECK(escaped_result.state["frontier"]["count"].get<int>() == 3);

    common_json unknown = fixture();
    unknown["future_metadata"] = std::string(20000,'x');
    unknown["frontier"]["future_extension"] = std::string(20000,'y');
    const auto unknown_result = server_frozen_state::bound(std::move(unknown));
    CHECK(unknown_result.valid && unknown_result.projection == server_frozen_state::mode::archive_only);
    CHECK(unknown_result.state.dump_safe().size() <= 4096);
    CHECK(!unknown_result.state.contains("future_metadata"));
    CHECK(!unknown_result.state["frontier"].contains("future_extension"));
}

static void test_invalid_frontier_fails_closed() {
    common_json state = fixture();
    state["frontier"]["sha256"] = "not-a-hash";
    const auto bad_hash = server_frozen_state::bound(std::move(state));
    CHECK(!bad_hash.valid && !bad_hash.error.empty());
    common_json no_count = fixture();
    no_count["frontier"]["count"] = 0;
    const auto bad_count = server_frozen_state::bound(std::move(no_count));
    CHECK(!bad_count.valid && !bad_count.error.empty());

    common_json wrapped_schema = fixture();
    wrapped_schema["schema"] = 4294967297LL;
    const auto bad_schema = server_frozen_state::bound(std::move(wrapped_schema));
    CHECK(!bad_schema.valid && !bad_schema.error.empty());

    common_json invalid_utf8 = fixture();
    invalid_utf8["future_metadata"] = std::string(1, static_cast<char>(0xff));
    const auto bad_text = server_frozen_state::bound(std::move(invalid_utf8));
    CHECK(!bad_text.valid && bad_text.error.find("valid JSON text") != std::string::npos);
}

int main() {
    try {
        test_normal_preview_is_unchanged();
        test_utf8_boundary_trimming_is_byte_bounded();
        test_revision_envelope_keeps_final_summary_under_eight_kib();
        test_escaped_fields_and_unknown_metadata_fall_back_safely();
        test_invalid_frontier_fails_closed();
        std::printf("frozen state: %u model-free checks passed\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr,"frozen-state test failed: %s\n",error.what());
        return 1;
    }
}
