// Model-free persistence, bounded projection, and atomic-head checks.
#include "server-memory-archive.h"
#include "server-working-state-v2.h"
#include "hash/hash.h"

#include <algorithm>
#include <chrono>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using json = server_memory_archive::json;
using state_v2 = server_working_state_v2;

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("working-state v2 assertion failed"); } } while (0)

static std::string digest(const std::string & value) {
    return hash_sha256_hex(value.data(), value.size());
}

static std::string replay_request_digest(const std::vector<std::string> & fields,
        const char * prefix = "tool_replay_v1") {
    std::string material = prefix;
    for (const auto & field : fields) {
        material += std::to_string(field.size());
        material.push_back(':');
        material += field;
    }
    return digest(material);
}

static std::string replay_receipt_digest(const std::string & request_sha256, const std::string & file_sha256,
        const std::string & result_sha256, bool replayable) {
    std::string material = "read_only_tool_receipt_v1";
    const std::vector<std::string> fields = {request_sha256, file_sha256, result_sha256, replayable ? "1" : "0"};
    for (const auto & field : fields) {
        material += std::to_string(field.size());
        material.push_back(':');
        material += field;
    }
    return digest(material);
}

static std::string repeated(size_t size, char c) {
    return std::string(size, c);
}

static std::string read_all(server_memory_archive::archive & archive,
        const server_memory_archive::identity & id, const state_v2::entry_ref & entry) {
    std::string result;
    uint64_t offset = 0;
    do {
        state_v2::value_page page;
        std::string error;
        CHECK(state_v2::read_value_page(archive, id, "main", entry, offset,
                state_v2::MAX_VALUE_PAGE_BYTES, page, error));
        CHECK(error.empty());
        CHECK(page.byte_offset == offset || (offset == 0 && page.byte_offset == 0));
        result += page.text;
        offset = page.next_offset;
        CHECK(offset <= page.total_bytes);
        if (page.text.empty()) break;
    } while (offset < entry.value_bytes);
    CHECK(result.size() == entry.value_bytes);
    CHECK(digest(result) == entry.value_sha256);
    return result;
}

int main() {
#if !defined(_WIN32)
    std::puts("Working-state v2 fixture is Windows-only");
    return 77;
#else
    const auto cwd = fs::absolute(fs::current_path());
    if (cwd.root_name() != L"D:") {
        std::fputs("Test fixture must run from D:\n", stderr);
        return 1;
    }
    const auto root = cwd / ("working-state-v2-fixture-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    bool owned = false;
    try {
        CHECK(root.parent_path() == cwd);
        CHECK(!fs::exists(root));
        CHECK(fs::create_directory(root));
        owned = true;
        const server_memory_archive::identity id{"profile-v2", "conversation-v2", "main"};
        server_memory_archive::archive archive(root, 32 * 1024 * 1024, 0);
        std::string error;

        state_v2::head current;
        std::vector<std::string> expected_values;
        for (size_t revision = 0; revision < 5; ++revision) {
            std::vector<state_v2::exact_claim> claims;
            auto add = [&](state_v2::field name, std::string value, bool is_slice = true) {
                std::string source_id;
                std::string error;
                const json original = {{"role", name == state_v2::field::current_step ? "assistant" : "user"},
                        {"content", value}};
                CHECK(archive.append_event(id, "main", original.at("role").get<std::string>(), "message", "success",
                        original, source_id, error));
                CHECK(error.empty());
                claims.push_back({name, value, source_id, is_slice, 0});
                expected_values.push_back(value);
            };
            if (revision == 0) {
                add(state_v2::field::goal, "goal:" + repeated(3000, 'G'));
                add(state_v2::field::current_step, "step:" + repeated(1800, 'S'));
                add(state_v2::field::decision, "decision:" + repeated(700, 'D'));
                add(state_v2::field::key_value, "UTF8:" + repeated(16380, 'x') + "🙂-tail");
                add(state_v2::field::key_value, "PAGE:" + repeated(65530, 'p') + "🙂-page-tail");
                add(state_v2::field::key_value, repeated(16383, 'a') + "€" + repeated(16382, 'b'));
            }
            for (size_t i = 0; i < 5; ++i) {
                add(state_v2::field::decision, "Decision " + std::to_string(revision) + "." + std::to_string(i) + ": " + repeated(600, 'd'));
                add(state_v2::field::constraint, "Constraint " + std::to_string(revision) + "." + std::to_string(i) + ": " + repeated(550, 'c'));
                add(state_v2::field::open_item, "Open item " + std::to_string(revision) + "." + std::to_string(i) + "? " + repeated(520, 'o'));
            }
            for (size_t i = 0; i < (revision == 4 ? 140 : 10); ++i) {
                add(state_v2::field::key_value, "Key " + std::to_string(revision) + "." + std::to_string(i) + " = " + repeated(530, 'k'));
            }
            state_v2::head next;
            const std::string expected_previous = current.source_id;
            CHECK(state_v2::publish_revision(archive, id, "main", expected_previous,
                    {digest("frontier-" + std::to_string(revision)), revision + 1}, claims, next, error));
            CHECK(error.empty());
            CHECK(next.previous_source_id == expected_previous);
            if (revision == 0) {
                state_v2::head retried;
                CHECK(state_v2::publish_revision(archive, id, "main", "",
                        {digest("frontier-0"), 1}, claims, retried, error));
                CHECK(retried.source_id == next.source_id && retried.revision_sha256 == next.revision_sha256);
            }
            current = std::move(next);
        }
        CHECK(current.field_entry_counts[static_cast<size_t>(state_v2::field::decision)] > 16);
        CHECK(current.field_entry_counts[static_cast<size_t>(state_v2::field::constraint)] > 16);
        CHECK(current.field_entry_counts[static_cast<size_t>(state_v2::field::open_item)] > 16);
        CHECK(current.field_entry_counts[static_cast<size_t>(state_v2::field::key_value)] > 48);
        CHECK(current.delta_page_source_ids.size() >= 2);
        CHECK(current.field_omission_counts == std::vector<uint64_t>(6, 0));

        // Projection pruning is a pure view; it cannot alter the durable head.
        const auto revision_hash = current.revision_sha256;
        std::vector<state_v2::entry_ref> recent_entries;
        CHECK(state_v2::read_revision_entries(archive, id, "main", current, 0, recent_entries, error));
        const json projection = state_v2::make_bounded_projection(current, recent_entries, 512, 2);
        CHECK(projection.at("schema") == 2);
        CHECK(projection.at("projection_omissions").is_array());
        CHECK(projection.at("recall_refs").size() <= 2);
        CHECK(projection.dump().size() <= 512);
        CHECK(current.revision_sha256 == revision_hash);

        // Archive reopen preserves the full chain and exact over-limit values.
        server_memory_archive::archive reopened(root, 32 * 1024 * 1024, 0);
        state_v2::head restored;
        CHECK(state_v2::load_latest_head(reopened, id, "main", restored, error));
        CHECK(restored.source_id == current.source_id && restored.revision_sha256 == current.revision_sha256);
        CHECK(restored.field_entry_counts == current.field_entry_counts);
        state_v2::head walk = restored;
        std::vector<state_v2::entry_ref> recovered;
        std::vector<std::vector<state_v2::entry_ref>> reverse_revisions;
        for (size_t n = 0; n < 5; ++n) {
            std::vector<state_v2::entry_ref> revision_entries;
            for (size_t page = 0; page < walk.delta_page_source_ids.size(); ++page) {
                std::vector<state_v2::entry_ref> entries;
                CHECK(state_v2::read_revision_entries(reopened, id, "main", walk, page, entries, error));
                revision_entries.insert(revision_entries.end(), entries.begin(), entries.end());
            }
            reverse_revisions.push_back(std::move(revision_entries));
            if (walk.previous_source_id.empty()) break;
            state_v2::head older;
            CHECK(state_v2::load_head(reopened, id, "main", walk.previous_source_id, older, error));
            CHECK(older.revision_sha256 == walk.previous_revision_sha256);
            walk = std::move(older);
        }
        for (auto revision = reverse_revisions.rbegin(); revision != reverse_revisions.rend(); ++revision)
            recovered.insert(recovered.end(), revision->begin(), revision->end());
        CHECK(recovered.size() == expected_values.size());
        for (size_t i = 0; i < recovered.size(); ++i) {
            CHECK(recovered[i].chunk_index_format == 1);
            CHECK(recovered[i].chunk_sha256.size() == recovered[i].chunk_source_ids.size());
            CHECK(recovered[i].chunk_byte_lengths.size() == recovered[i].chunk_source_ids.size());
            CHECK(recovered[i].chunk_byte_offsets.size() == recovered[i].chunk_source_ids.size());
            CHECK(read_all(reopened, id, recovered[i]) == expected_values[i]);
        }
        const auto & paged_entry = recovered[4];
        CHECK(paged_entry.chunk_source_ids.size() > 4);
        CHECK(recovered[5].value_bytes == 32768 && recovered[5].chunk_source_ids.size() == 3);
        state_v2::value_page first_value_page;
        CHECK(state_v2::read_value_page(reopened, id, "main", paged_entry, 0,
                state_v2::MAX_VALUE_PAGE_BYTES, first_value_page, error));
        CHECK(first_value_page.text == expected_values[4].substr(0, first_value_page.text.size()));
        CHECK(first_value_page.next_offset < paged_entry.value_bytes);
        auto corrupted_entry = recovered.front();
        corrupted_entry.value_sha256[0] = corrupted_entry.value_sha256[0] == '0' ? '1' : '0';
        state_v2::value_page corrupted_page;
        CHECK(!state_v2::read_value_page(reopened, id, "main", corrupted_entry, 0, 1024, corrupted_page, error));
        CHECK(!error.empty());
        error.clear();
        auto corrupted_chunk_index = paged_entry;
        corrupted_chunk_index.chunk_sha256.back()[0] =
                corrupted_chunk_index.chunk_sha256.back()[0] == '0' ? '1' : '0';
        CHECK(!state_v2::read_value_page(reopened, id, "main", corrupted_chunk_index,
                paged_entry.value_bytes - 64, 32, corrupted_page, error));
        CHECK(!error.empty());
        error.clear();

        // A regenerated lineage publishes against the old head with CAS but
        // starts a fresh logical chain and carries no claims from that branch.
        std::string fresh_source;
        const std::string fresh_goal = "Fresh user goal with key 9001\r\n";
        CHECK(reopened.append_event(id, "main", "user", "message", "success",
                json{{"role", "user"}, {"content", fresh_goal}}, fresh_source, error));
        std::vector<state_v2::exact_claim> fresh_claims;
        CHECK(state_v2::derive_claims_for_source(reopened, id, "main", fresh_source, fresh_claims, error));
        CHECK(fresh_claims.size() == 1 && fresh_claims[0].name == state_v2::field::goal &&
                fresh_claims[0].value_utf8 == fresh_goal && fresh_claims[0].has_source_slice);
        std::string formatted_source;
        const std::string formatted_body = "  Decision: Preserve 0314 exactly  \r\n";
        CHECK(reopened.append_event(id, "main", "user", "message", "success",
                json{{"role", "user"}, {"content", formatted_body}}, formatted_source, error));
        std::vector<state_v2::exact_claim> formatted_claims;
        CHECK(state_v2::derive_claims_for_source(reopened, id, "main", formatted_source, formatted_claims, error));
        bool found_verbatim_decision = false;
        for (const auto & claim : formatted_claims) {
            if (claim.name == state_v2::field::decision) {
                found_verbatim_decision = claim.value_utf8 == "  Decision: Preserve 0314 exactly  \r" &&
                        claim.source_byte_offset == 0;
            }
        }
        CHECK(found_verbatim_decision);
        std::string step_source;
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success",
                json{{"role", "assistant"}, {"content", "  Step 42   \r\n"}}, step_source, error));
        std::vector<state_v2::exact_claim> step_claims;
        CHECK(state_v2::derive_claims_for_source(reopened, id, "main", step_source, step_claims, error));
        CHECK(!step_claims.empty() && step_claims.front().name == state_v2::field::current_step &&
                step_claims.front().value_utf8 == "  Step 42   \r\n");
        const std::string raw_arguments = "{\"cmd\":\"echo  0314\\r\\n\"}";
        std::string tool_call_source;
        const json tool_call_message = {{"role", "assistant"}, {"content", ""},
                {"tool_calls", json::array({json{{"id", "call-exact"}, {"type", "function"},
                        {"function", json{{"name", "shell"}, {"arguments", raw_arguments}}}}})}};
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success",
                tool_call_message, tool_call_source, error));
        std::vector<state_v2::exact_claim> tool_call_claims;
        CHECK(state_v2::derive_claims_for_source(reopened, id, "main", tool_call_source,
                tool_call_claims, error));
        CHECK(tool_call_claims.size() == 1 && tool_call_claims.front().name == state_v2::field::current_step &&
                tool_call_claims.front().source_id == tool_call_source && !tool_call_claims.front().has_source_slice);
        const json saved_tool_call = json::parse(tool_call_claims.front().value_utf8);
        CHECK(saved_tool_call.at("phase") == "tool_call_proposed" &&
                saved_tool_call.at("tool_calls").at(0).at("function").at("arguments") == raw_arguments);

        // Typed activity indexing must follow the structured argument schema,
        // not a fixed set of familiar MCP tool names. The exact envelope stays
        // available beside every typed value, and repeated derivation is stable.
        const std::string custom_tool_args =
                R"({"options":{"target_path":"D:/repo/docs/plan.md","resource_id":4812,"api_token":"secret-value"},"operation":{"command_line":"git status --short","search_query":"cache miss","commit_sha":"a4b1d0","url":"https://example.test/item/4812"}})";
        const std::string custom_tool_call_id = "call-custom-manifest";
        std::string custom_tool_call_source;
        const json custom_tool_call = {{"role", "assistant"}, {"content", ""},
                {"tool_calls", json::array({json{{"id", custom_tool_call_id}, {"type", "function"},
                        {"function", json{{"name", "workspace.inspect"}, {"arguments", custom_tool_args}}}}})}};
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success",
                custom_tool_call, custom_tool_call_source, error));
        std::vector<state_v2::activity_entry> custom_activity;
        CHECK(state_v2::derive_activity_for_sources(reopened, id, "main", {custom_tool_call_source},
                custom_activity, error));
        CHECK(custom_activity.size() == 10);
        CHECK(custom_activity[0].kind == state_v2::activity_kind::tool_call &&
                custom_activity[0].tool_name == "workspace.inspect" &&
                custom_activity[0].call_source_id == custom_tool_call_source &&
                custom_activity[0].value_field == "arguments" &&
                custom_activity[0].value_utf8 == custom_tool_args);
        CHECK(custom_activity[1].kind == state_v2::activity_kind::command &&
                custom_activity[1].value_field == "command_line" &&
                custom_activity[1].value_utf8 == "git status --short");
        CHECK(custom_activity[2].kind == state_v2::activity_kind::command &&
                custom_activity[2].value_field == "arguments" && custom_activity[2].value_utf8 == custom_tool_args);
        CHECK(custom_activity[3].kind == state_v2::activity_kind::search &&
                custom_activity[3].value_field == "search_query" && custom_activity[3].value_utf8 == "cache miss");
        CHECK(custom_activity[4].kind == state_v2::activity_kind::search &&
                custom_activity[4].value_field == "arguments" && custom_activity[4].value_utf8 == custom_tool_args);
        CHECK(custom_activity[5].kind == state_v2::activity_kind::file_operation &&
                custom_activity[5].value_field == "target_path" &&
                custom_activity[5].value_utf8 == "D:/repo/docs/plan.md");
        CHECK(custom_activity[6].kind == state_v2::activity_kind::file_operation &&
                custom_activity[6].value_field == "arguments" && custom_activity[6].value_utf8 == custom_tool_args);
        CHECK(custom_activity[7].kind == state_v2::activity_kind::identifier &&
                custom_activity[7].value_field == "resource_id" && custom_activity[7].value_utf8 == "4812");
        CHECK(custom_activity[8].kind == state_v2::activity_kind::identifier &&
                custom_activity[8].value_field == "commit_sha" && custom_activity[8].value_utf8 == "a4b1d0");
        CHECK(custom_activity[9].kind == state_v2::activity_kind::identifier &&
                custom_activity[9].value_field == "url" && custom_activity[9].value_utf8 == "https://example.test/item/4812");
        std::vector<state_v2::activity_entry> custom_activity_retry;
        CHECK(state_v2::derive_activity_for_sources(reopened, id, "main", {custom_tool_call_source},
                custom_activity_retry, error));
        CHECK(custom_activity_retry.size() == custom_activity.size());
        for (size_t i = 0; i < custom_activity.size(); ++i) {
            CHECK(custom_activity_retry[i].kind == custom_activity[i].kind &&
                    custom_activity_retry[i].tool_name == custom_activity[i].tool_name &&
                    custom_activity_retry[i].call_id == custom_activity[i].call_id &&
                    custom_activity_retry[i].call_source_id == custom_activity[i].call_source_id &&
                    custom_activity_retry[i].value_field == custom_activity[i].value_field &&
                    custom_activity_retry[i].value_utf8 == custom_activity[i].value_utf8);
        }

        // JSON-shaped tool results expose exact machine identifiers as
        // source-linked activity rows; credential-like result fields remain
        // only in the exact archived tool_result row.
        std::string custom_tool_result_source;
        const json custom_tool_result = {
            {"role", "tool"}, {"name", "workspace.inspect"}, {"tool_call_id", custom_tool_call_id},
            {"isError", false},
            {"content", json{{"issue_id", "ISSUE-42"}, {"url", "https://example.test/issues/42"},
                    {"trace_id", 73194}, {"api_token", "must-not-be-indexed"}}}
        };
        CHECK(reopened.append_event(id, "main", "tool", "tool_result", "success",
                custom_tool_result, custom_tool_result_source, error));
        std::vector<state_v2::activity_entry> result_identifier_activity;
        CHECK(state_v2::derive_activity_for_sources(reopened, id, "main",
                {custom_tool_call_source, custom_tool_result_source}, result_identifier_activity, error));
        size_t result_identifier_count = 0;
        bool found_result_issue = false, found_result_url = false, found_result_trace = false;
        for (const auto & activity : result_identifier_activity) {
            if (activity.kind == state_v2::activity_kind::identifier &&
                    activity.result_source_id == custom_tool_result_source) {
                ++result_identifier_count;
                CHECK(activity.call_source_id == custom_tool_call_source && activity.call_id == custom_tool_call_id &&
                        activity.status == "result_received" && !activity.value_field.empty());
                if (activity.value_field == "issue_id" && activity.value_utf8 == "ISSUE-42") found_result_issue = true;
                if (activity.value_field == "url" && activity.value_utf8 == "https://example.test/issues/42") found_result_url = true;
                if (activity.value_field == "trace_id" && activity.value_utf8 == "73194") found_result_trace = true;
                CHECK(activity.value_field != "api_token" && activity.value_utf8 != "must-not-be-indexed");
            }
        }
        // The three argument identifiers are also linked to the completed
        // result source, hence six source-linked identifier rows in total.
        CHECK(result_identifier_count == 6 && found_result_issue && found_result_url && found_result_trace);

        json path_items = json::array();
        for (size_t i = 0; i < 140; ++i)
            path_items.push_back({{"path", "D:/work/later-path-" + std::to_string(i) + ".txt"}});
        const std::string long_path = "D:/work/" + repeated(1500, 'p') + "-deep.txt";
        json deep_path = {{"path", long_path}};
        for (size_t depth = 0; depth < 12; ++depth) deep_path = json{{"level", std::move(deep_path)}};
        const json file_arguments = {{"items", std::move(path_items)}, {"nested", std::move(deep_path)}};
        const std::string file_call_id = "call-many-files";
        std::string file_call_source, file_result_source;
        const json file_call = {{"role", "assistant"}, {"content", ""},
                {"tool_calls", json::array({json{{"id", file_call_id}, {"type", "function"},
                        {"function", json{{"name", "write_files"}, {"arguments", file_arguments.dump()}}}}})}};
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success", file_call, file_call_source, error));
        CHECK(reopened.append_event(id, "main", "tool", "tool_result", "error",
                json{{"role", "tool"}, {"name", "write_files"}, {"tool_call_id", file_call_id},
                        {"isError", true}, {"content", "some operations failed"}}, file_result_source, error));
        const std::string long_command = "powershell -NoProfile -Command \"" + repeated(3200, 'c') + "\"";
        const std::string command_call_id = "call-long-command";
        const std::string command_arguments = json{{"command", long_command}}.dump();
        std::string command_call_source, command_result_source;
        const json command_call = {{"role", "assistant"}, {"content", ""},
                {"tool_calls", json::array({json{{"id", command_call_id}, {"type", "function"},
                        {"function", json{{"name", "shell_execute"}, {"arguments", command_arguments}}}}})}};
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success", command_call, command_call_source, error));
        CHECK(reopened.append_event(id, "main", "tool", "tool_result", "success",
                json{{"role", "tool"}, {"name", "shell_execute"}, {"tool_call_id", command_call_id},
                        {"isError", false}, {"content", "completed"}}, command_result_source, error));
        const std::string read_call_id = "call-read-file";
        const std::string read_arguments = R"({"path":"D:/work/spec.txt","offset":12,"limit":64})";
        std::string read_call_source, read_result_source;
        const json read_call = {{"role", "assistant"}, {"content", ""},
                {"tool_calls", json::array({json{{"id", read_call_id}, {"type", "function"},
                        {"function", json{{"name", "read_file"}, {"arguments", read_arguments}}}}})}};
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success", read_call, read_call_source, error));
        CHECK(reopened.append_event(id, "main", "tool", "tool_result", "success",
                json{{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", read_call_id},
                        {"isError", false}, {"content", "exact file bytes"}}, read_result_source, error));
        const std::string search_call_id = "call-search";
        const std::string search_arguments = R"({"query":"needle","root":"D:/work","glob":"*.cpp"})";
        std::string search_call_source, search_result_source;
        const json search_call = {{"role", "assistant"}, {"content", ""},
                {"tool_calls", json::array({json{{"id", search_call_id}, {"type", "function"},
                        {"function", json{{"name", "search_files"}, {"arguments", search_arguments}}}}})}};
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success", search_call, search_call_source, error));
        CHECK(reopened.append_event(id, "main", "tool", "tool_result", "success",
                json{{"role", "tool"}, {"name", "search_files"}, {"tool_call_id", search_call_id},
                        {"isError", false}, {"content", "match at D:/work/a.cpp:5"}}, search_result_source, error));
        const std::string wait_call_id = "call-wait-unclassified";
        const std::string wait_arguments = R"({"job_key":"task-7","wait_ms":250})";
        std::string wait_call_source, wait_result_source;
        const json wait_call = {{"role", "assistant"}, {"content", ""},
                {"tool_calls", json::array({json{{"id", wait_call_id}, {"type", "function"},
                        {"function", json{{"name", "mcp__job_wait"}, {"arguments", wait_arguments}}}}})}};
        CHECK(reopened.append_event(id, "main", "assistant", "message", "success", wait_call, wait_call_source, error));
        CHECK(reopened.append_event(id, "main", "tool", "tool_result", "success",
                json{{"role", "tool"}, {"name", "mcp__job_wait"}, {"tool_call_id", wait_call_id},
                        {"isError", false}, {"content", "completed"}}, wait_result_source, error));
        std::vector<state_v2::activity_entry> activity_delta;
        const std::vector<std::string> activity_sources = {
            file_call_source, file_result_source, command_call_source, command_result_source,
            read_call_source, read_result_source, search_call_source, search_result_source,
            wait_call_source, wait_result_source};
        CHECK(state_v2::derive_activity_for_sources(reopened, id, "main", activity_sources, activity_delta, error));
        CHECK(activity_delta.size() == 153);
        size_t file_path_count = 0;
        bool found_late_path = false, found_deep_path = false, found_error_result = false,
                found_long_command = false, found_command_envelope = false,
                found_read_path = false, found_read_envelope = false, found_unclassified_wait = false,
                found_search_query = false, found_search_envelope = false;
        std::vector<std::string> ordered_paths;
        for (const auto & activity : activity_delta) {
            if (activity.kind == state_v2::activity_kind::file_operation && activity.value_field == "path") {
                ++file_path_count;
                ordered_paths.push_back(activity.value_utf8);
                if (activity.value_utf8 == "D:/work/later-path-139.txt") found_late_path = true;
                if (activity.value_utf8 == long_path) found_deep_path = true;
                if (activity.call_id == file_call_id) {
                    CHECK(activity.status == "result_received_error");
                    CHECK(activity.result_source_id == file_result_source && activity.result_is_error);
                    found_error_result = true;
                }
            }
            if (activity.kind == state_v2::activity_kind::command && activity.value_utf8 == long_command) {
                CHECK(activity.value_utf8.size() > 2048);
                CHECK(activity.call_id == command_call_id && activity.status == "result_received");
                CHECK(activity.result_source_id == command_result_source && activity.has_result_is_error && !activity.result_is_error);
                found_long_command = true;
            }
            if (activity.kind == state_v2::activity_kind::command && activity.call_id == command_call_id &&
                    activity.value_field == "arguments" && activity.value_utf8 == command_arguments) found_command_envelope = true;
            if (activity.kind == state_v2::activity_kind::file_operation && activity.call_id == read_call_id) {
                if (activity.value_field == "path" && activity.value_utf8 == "D:/work/spec.txt" &&
                        activity.status == "result_received" && activity.result_source_id == read_result_source) found_read_path = true;
                if (activity.value_field == "arguments" && activity.value_utf8 == read_arguments) found_read_envelope = true;
            }
            if (activity.kind == state_v2::activity_kind::search && activity.call_id == search_call_id) {
                if (activity.value_field == "query" && activity.value_utf8 == "needle" &&
                        activity.status == "result_received" && activity.result_source_id == search_result_source) found_search_query = true;
                if (activity.value_field == "arguments" && activity.value_utf8 == search_arguments) found_search_envelope = true;
            }
            if (activity.kind == state_v2::activity_kind::tool_call && activity.call_id == wait_call_id) {
                found_unclassified_wait = activity.tool_name == "mcp__job_wait" &&
                        activity.value_field == "arguments" && activity.value_utf8 == wait_arguments &&
                        activity.call_source_id == wait_call_source &&
                        activity.result_source_id == wait_result_source && activity.status == "result_received";
            }
        }
        CHECK(file_path_count == 142 && found_late_path && found_deep_path && found_error_result && found_long_command);
        CHECK(found_command_envelope && found_read_path && found_read_envelope && found_search_query && found_search_envelope);
        CHECK(found_unclassified_wait);
        CHECK(ordered_paths.front() == "D:/work/later-path-0.txt" &&
                ordered_paths[139] == "D:/work/later-path-139.txt" && ordered_paths[140] == long_path &&
                ordered_paths[141] == "D:/work/spec.txt");
        state_v2::head activity_head;
        CHECK(state_v2::publish_revision(reopened, id, "main", restored.source_id,
                {digest("activity-frontier"), 6}, {}, activity_head, error, false, activity_delta));
        CHECK(activity_head.activity_entry_count == 153 && activity_head.activity_delta_count == 153);
        CHECK(activity_head.activity_page_source_ids.size() == 2);
        std::vector<state_v2::activity_ref> activity_refs;
        CHECK(state_v2::read_activity_page(reopened, id, "main", activity_head, 0, activity_refs, error));
        CHECK(activity_refs.size() == state_v2::MAX_ENTRIES_PER_PAGE);
        CHECK(state_v2::read_activity_page(reopened, id, "main", activity_head, 1, activity_refs, error));
        CHECK(activity_refs.size() == 25);
        bool recalled_long_command = false, recalled_late_path = false;
        for (size_t page = 0; page < activity_head.activity_page_source_ids.size(); ++page) {
            CHECK(state_v2::read_activity_page(reopened, id, "main", activity_head, page, activity_refs, error));
            for (const auto & reference : activity_refs) {
                const std::string exact_value = read_all(reopened, id, reference.value);
                if (reference.metadata.kind == state_v2::activity_kind::command && exact_value == long_command) recalled_long_command = true;
                if (reference.metadata.kind == state_v2::activity_kind::file_operation &&
                        exact_value == "D:/work/later-path-139.txt") recalled_late_path = true;
            }
        }
        CHECK(recalled_long_command && recalled_late_path);
        bool recall_handled = false;
        server_memory_archive::text_range recalled;
        CHECK(state_v2::read_recall_range(reopened, id, "main", activity_refs.back().source_id,
                0, 4096, recalled, recall_handled, error));
        CHECK(recall_handled && !recalled.text.empty());
        state_v2::head activity_reopened;
        CHECK(state_v2::load_latest_head(reopened, id, "main", activity_reopened, error));
        CHECK(activity_reopened.source_id == activity_head.source_id &&
                activity_reopened.activity_entry_count == 153 && activity_reopened.activity_page_source_ids.size() == 2);

        // A replay receipt is useful only when it is bound to the exact
        // archived request and response. Use a separate branch so the tests
        // exercise the public projection publisher without changing the
        // larger activity-manifest fixture above.
        const std::string receipt_branch = "receipt";
        const fs::path receipt_workspace = root / "receipt-workspace";
        CHECK(fs::create_directory(receipt_workspace));
        const fs::path receipt_file = receipt_workspace / "receipt.txt";
        const std::string receipt_file_bytes = "receipt source\n";
        {
            std::ofstream file(receipt_file, std::ios::binary | std::ios::trunc);
            file.write(receipt_file_bytes.data(), static_cast<std::streamsize>(receipt_file_bytes.size()));
            CHECK(bool(file));
        }
        const std::string receipt_cwd = fs::canonical(receipt_workspace).u8string();
        const std::string receipt_canonical_path = fs::canonical(receipt_file).u8string();
        const std::string receipt_file_sha = digest(receipt_file_bytes);
        const std::string receipt_call_id = "call-receipt-exact";
        const json receipt_call_args = {{"path", "receipt.txt"}};
        const std::string receipt_result_bytes = R"({"plain_text_response":"receipt source\n"})";
        std::string receipt_call_source, receipt_result_source;
        CHECK(reopened.append_event(id, receipt_branch, "assistant", "message", "success",
                json{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                        json{{"id", receipt_call_id}, {"type", "function"},
                                {"function", json{{"name", "read_file"}, {"arguments", receipt_call_args.dump()}}}}})}},
                receipt_call_source, error));
        auto make_replay_event = [&](const json & params, const std::string & result_bytes,
                const std::string & event_conversation) {
            const std::string native_params = params.dump();
            const std::string native_request = json{{"tool", "read_file"}, {"params", params}}.dump();
            const std::string context_bytes = "application/json";
            const json envelope = {{"path", receipt_canonical_path},
                    {"native_wire_request_bytes", native_request}, {"native_wire_params_bytes", native_params},
                    {"effective_cwd", receipt_cwd}, {"response_type", context_bytes}};
            const std::string arguments_bytes = envelope.dump();
            const std::string request_sha = replay_request_digest({id.profile_id, event_conversation,
                    receipt_branch, "read_file", arguments_bytes, receipt_canonical_path,
                    receipt_file_sha, receipt_cwd, json::array({receipt_cwd, context_bytes}).dump()});
            const std::string result_sha = digest(result_bytes);
            const std::string receipt_sha = replay_receipt_digest(request_sha, receipt_file_sha, result_sha, true);
            return json{{"schema", "read_only_tool_replay_v1"}, {"profile_id", id.profile_id},
                    {"conversation_id", event_conversation}, {"branch_id", receipt_branch},
                    {"tool_name", "read_file"}, {"arguments_bytes", arguments_bytes},
                    {"canonical_path", receipt_canonical_path}, {"workspace_root", receipt_cwd},
                    {"file_sha256", receipt_file_sha},
                    {"context_bytes", json::array({receipt_cwd, context_bytes}).dump()},
                    {"result_success", true}, {"result_bytes", result_bytes},
                    {"receipt", json{{"schema", "read_only_tool_receipt_v1"},
                            {"request_sha256", request_sha}, {"file_sha256", receipt_file_sha},
                            {"result_sha256", result_sha}, {"receipt_sha256", receipt_sha},
                            {"replayable", true}, {"replayed", false}}}};
        };
        auto append_replay_event = [&](const std::string & key, const json & payload, std::string & source) {
            CHECK(reopened.append_auxiliary_event(id, receipt_branch, "tool", "read_only_tool_replay_v1",
                    "success", key, payload, source, error));
        };
        const json exact_replay_event = make_replay_event(receipt_call_args, receipt_result_bytes, id.conversation_id);
        std::string exact_receipt_source;
        append_replay_event("exact", exact_replay_event, exact_receipt_source);
        const std::string exact_receipt_sha = exact_replay_event.at("receipt").at("receipt_sha256").get<std::string>();
        const json wrapped_result = {{"_llama_tool_result_v1", {{"result_bytes", receipt_result_bytes},
                {"receipt_source_id", exact_receipt_source}, {"receipt_sha256", exact_receipt_sha}}}};
        CHECK(reopened.append_event(id, receipt_branch, "tool", "tool_result", "success",
                json{{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", receipt_call_id},
                        {"isError", false}, {"content", wrapped_result}}, receipt_result_source, error));
        std::vector<state_v2::activity_entry> receipt_activity;
        CHECK(state_v2::derive_activity_for_sources(reopened, id, receipt_branch,
                {receipt_call_source, receipt_result_source}, receipt_activity, error));
        CHECK(receipt_activity.size() == 4);
        CHECK(std::any_of(receipt_activity.begin(), receipt_activity.end(), [&](const auto & entry) {
            return entry.kind == state_v2::activity_kind::tool_call && entry.call_id == receipt_call_id &&
                    entry.value_field == "arguments" && entry.value_utf8 == receipt_call_args.dump() &&
                    entry.status == "result_received" && entry.result_source_id == receipt_result_source;
        }));
        CHECK(std::any_of(receipt_activity.begin(), receipt_activity.end(), [&](const auto & entry) {
            return entry.kind == state_v2::activity_kind::tool_result && entry.value_field == "content" &&
                    entry.value_utf8 == receipt_result_bytes && entry.replay_receipt_source_id == exact_receipt_source &&
                    entry.replay_receipt_sha256 == exact_receipt_sha;
        }));
        state_v2::head receipt_head;
        CHECK(state_v2::publish_revision(reopened, id, receipt_branch, {}, {digest("receipt-frontier"), 2},
                {}, receipt_head, error, false, receipt_activity));
        std::vector<state_v2::activity_ref> receipt_refs;
        CHECK(state_v2::read_activity_page(reopened, id, receipt_branch, receipt_head, 0, receipt_refs, error));
        CHECK(std::any_of(receipt_refs.begin(), receipt_refs.end(), [&](const auto & ref) {
            return ref.metadata.replay_receipt_source_id == exact_receipt_source &&
                    ref.metadata.replay_receipt_sha256 == exact_replay_event.at("receipt").at("receipt_sha256").get<std::string>();
        }));

        // These are internally valid, digest-consistent receipts from the same
        // archive scope, but neither matches the call/result pair being linked.
        const json wrong_args_event = make_replay_event({{"path", "receipt.txt"}, {"offset", 1}},
                receipt_result_bytes, id.conversation_id);
        std::string wrong_args_source;
        append_replay_event("wrong-args", wrong_args_event, wrong_args_source);
        const json wrong_result_event = make_replay_event(receipt_call_args, R"({"plain_text_response":"other"})",
                id.conversation_id);
        std::string wrong_result_source;
        append_replay_event("wrong-result", wrong_result_event, wrong_result_source);
        const json wrong_scope_event = make_replay_event(receipt_call_args, receipt_result_bytes, "other-conversation");
        std::string wrong_scope_source;
        append_replay_event("wrong-scope", wrong_scope_event, wrong_scope_source);
        size_t mismatch_index = 0;
        for (const auto & mismatch : {std::make_pair(wrong_args_source, wrong_args_event),
                    std::make_pair(wrong_result_source, wrong_result_event),
                    std::make_pair(wrong_scope_source, wrong_scope_event)}) {
            const std::string mismatch_call_id = "call-receipt-mismatch-" + std::to_string(mismatch_index++);
            std::string mismatch_call_source, mismatch_result_source;
            CHECK(reopened.append_event(id, receipt_branch, "assistant", "message", "success",
                    json{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                            json{{"id", mismatch_call_id}, {"type", "function"},
                                    {"function", json{{"name", "read_file"}, {"arguments", receipt_call_args.dump()}}}}})}},
                    mismatch_call_source, error));
            const std::string wrapped_mismatch_result = json{{"_llama_tool_result_v1", {
                    {"result_bytes", receipt_result_bytes}, {"receipt_source_id", mismatch.first},
                    {"receipt_sha256", mismatch.second.at("receipt").at("receipt_sha256")}}}}.dump();
            CHECK(reopened.append_event(id, receipt_branch, "tool", "tool_result", "success",
                    json{{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", mismatch_call_id},
                            {"isError", false}, {"content", wrapped_mismatch_result}}, mismatch_result_source, error));
            std::vector<state_v2::activity_entry> invalid_activity;
            CHECK(state_v2::derive_activity_for_sources(reopened, id, receipt_branch,
                    {mismatch_call_source, mismatch_result_source}, invalid_activity, error));
            state_v2::head rejected_head;
            error.clear();
            CHECK(!state_v2::publish_revision(reopened, id, receipt_branch, receipt_head.source_id,
                    {digest("receipt-frontier-mismatch-" + mismatch.first), 2}, {}, rejected_head,
                    error, false, invalid_activity));
            CHECK(error.find("does not match the exact archived tool call") != std::string::npos);
        }

        // A client that strips _llama_tool_result_v1 wrappers still gets its
        // matching read_only_tool_replay_v2 receipt linked automatically and
        // published through publish_revision().
        {
            const std::string stripped_branch = "stripped-receipt";
            const std::string stripped_call_id = "call-stripped-replay";
            json v2_replay = exact_replay_event;
            v2_replay["schema"] = "read_only_tool_replay_v2";
            v2_replay["branch_id"] = stripped_branch;
            const std::string v2_req_sha = replay_request_digest({id.profile_id, id.conversation_id,
                    stripped_branch, "read_file", v2_replay.at("arguments_bytes").get<std::string>(),
                    receipt_canonical_path, receipt_file_sha, receipt_cwd,
                    v2_replay.at("context_bytes").get<std::string>()}, "tool_replay_v2");
            const std::string v2_result_sha = digest(receipt_result_bytes);
            const std::string v2_receipt_sha = replay_receipt_digest(v2_req_sha, receipt_file_sha, v2_result_sha, true);
            v2_replay["receipt"]["request_sha256"] = v2_req_sha;
            v2_replay["receipt"]["receipt_sha256"] = v2_receipt_sha;
            std::string v2_receipt_source, stripped_call_source, stripped_result_source;
            CHECK(reopened.append_auxiliary_event(id, stripped_branch, "tool", "read_only_tool_replay_v2",
                    "success", "stripped-exact", v2_replay, v2_receipt_source, error));
            CHECK(reopened.append_event(id, stripped_branch, "assistant", "message", "success",
                    json{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                            json{{"id", stripped_call_id}, {"type", "function"},
                                    {"function", json{{"name", "read_file"}, {"arguments", receipt_call_args.dump()}}}}})}},
                    stripped_call_source, error));
            CHECK(reopened.append_event(id, stripped_branch, "tool", "tool_result", "success",
                    json{{"role", "tool"}, {"tool_call_id", stripped_call_id},
                            {"isError", false}, {"content", receipt_result_bytes}},
                    stripped_result_source, error));
            std::vector<state_v2::activity_entry> stripped_activity;
            CHECK(state_v2::derive_activity_for_sources(reopened, id, stripped_branch,
                    {stripped_call_source, stripped_result_source}, stripped_activity, error));
            CHECK(std::any_of(stripped_activity.begin(), stripped_activity.end(), [&](const auto & entry) {
                return entry.kind == state_v2::activity_kind::tool_result &&
                        entry.value_utf8 == receipt_result_bytes &&
                        entry.replay_receipt_source_id == v2_receipt_source &&
                        entry.replay_receipt_sha256 == v2_receipt_sha;
            }));
            state_v2::head stripped_head;
            CHECK(state_v2::publish_revision(reopened, id, stripped_branch, {},
                    {digest("stripped-frontier"), 2}, {}, stripped_head, error, false, stripped_activity));
        }

        // Member-scoped /tools read_only_tool_replay_v2 receipts use the
        // canonicalized replay envelope (no native_wire_request_bytes) with a
        // tool_replay_v2 digest and wrapped _llama_tool_result_v1 transcript
        // result on a forked choice-* branch. Verify both direct-branch and
        // inherited child-branch publish_revision() pass, while mismatched
        // args, result, or scope still fail closed.
        {
            server_memory_archive::identity member_id;
            member_id.profile_id = "argus";
            member_id.conversation_id = "mission-v2-member-0";
            member_id.branch_id = "branch-parent";
            std::string seed_source;
            CHECK(reopened.append_event(member_id, member_id.branch_id, "user", "message", "success",
                    json{{"role", "user"}, {"content", "read receipt.txt"}}, seed_source, error));
            server_memory_archive::branch_view parent_view;
            CHECK(reopened.snapshot_current_branch(member_id, member_id.branch_id, {seed_source}, parent_view, error));
            server_memory_archive::capture_result choice1_fork;
            CHECK(reopened.fork_branch_view(member_id, parent_view, "outer-turn-1", "0", choice1_fork, error));
            const std::string choice1 = choice1_fork.branch_id;

            std::string fwd_path = receipt_canonical_path;
            std::replace(fwd_path.begin(), fwd_path.end(), '\\', '/');
            const json member_call_args = {{"path", fwd_path}};
            const std::string member_call_id = "call-member-read-file";
            std::string member_call_source, member_result_source;
            CHECK(reopened.append_event(member_id, choice1, "assistant", "message", "success",
                    json{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                            json{{"id", member_call_id}, {"type", "function"},
                                    {"function", json{{"name", "read_file"}, {"arguments", member_call_args.dump()}}}}})}},
                    member_call_source, error));
            const std::string member_ctx = json::array({receipt_cwd, ""}).dump();
            auto make_v2_member_event = [&](const json & env_extra, const std::string & res_bytes,
                    const std::string & conv_id, const std::string & ev_branch) {
                json env = {{"path", receipt_canonical_path}, {"effective_cwd", receipt_cwd},
                        {"response_type", ""}, {"start_line", 1}, {"end_line", -1}, {"append_loc", false}};
                for (auto it = env_extra.begin(); it != env_extra.end(); ++it) env[it.key()] = it.value();
                const std::string args_bytes = env.dump();
                const std::string req_sha = replay_request_digest({member_id.profile_id, conv_id,
                        ev_branch, "read_file", args_bytes, receipt_canonical_path,
                        receipt_file_sha, receipt_cwd, member_ctx}, "tool_replay_v2");
                const std::string res_sha = digest(res_bytes);
                const std::string rc_sha = replay_receipt_digest(req_sha, receipt_file_sha, res_sha, true);
                return json{{"schema", "read_only_tool_replay_v2"}, {"profile_id", member_id.profile_id},
                        {"conversation_id", conv_id}, {"branch_id", ev_branch},
                        {"tool_name", "read_file"}, {"arguments_bytes", args_bytes},
                        {"canonical_path", receipt_canonical_path}, {"workspace_root", receipt_cwd},
                        {"file_sha256", receipt_file_sha}, {"context_bytes", member_ctx},
                        {"result_success", true}, {"result_bytes", res_bytes},
                        {"receipt", json{{"schema", "read_only_tool_receipt_v1"},
                                {"request_sha256", req_sha}, {"file_sha256", receipt_file_sha},
                                {"result_sha256", res_sha}, {"receipt_sha256", rc_sha},
                                {"replayable", true}, {"replayed", false}}}};
            };
            const json member_v2_ev = make_v2_member_event(json::object(), receipt_result_bytes,
                    member_id.conversation_id, choice1);
            std::string member_rc_source;
            CHECK(reopened.append_auxiliary_event(member_id, choice1, "tool", "read_only_tool_replay_v2",
                    "success", "member-v2-exact", member_v2_ev, member_rc_source, error));
            const std::string member_rc_sha = member_v2_ev.at("receipt").at("receipt_sha256").get<std::string>();
            const std::string member_wrapped = json{{"_llama_tool_result_v1", {
                    {"result_bytes", receipt_result_bytes}, {"receipt_source_id", member_rc_source},
                    {"receipt_sha256", member_rc_sha}}}}.dump();
            CHECK(reopened.append_event(member_id, choice1, "tool", "tool_result", "success",
                    json{{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", member_call_id},
                            {"isError", false}, {"content", member_wrapped}},
                    member_result_source, error));

            std::vector<state_v2::activity_entry> member_activity;
            CHECK(state_v2::derive_activity_for_sources(reopened, member_id, choice1,
                    {seed_source, member_call_source, member_result_source}, member_activity, error));
            state_v2::head member_head;
            CHECK(state_v2::publish_revision(reopened, member_id, choice1, {},
                    {digest("member-choice1-frontier"), 3}, {}, member_head, error, false, member_activity));

            // Fork a child choice-* branch inheriting the parent's v2 receipt;
            // publish_revision() with reset_lineage must still verify ancestry.
            server_memory_archive::branch_view choice1_view;
            CHECK(reopened.snapshot_current_branch(member_id, choice1,
                    {seed_source, member_call_source, member_result_source}, choice1_view, error));
            server_memory_archive::capture_result choice2_fork;
            CHECK(reopened.fork_branch_view(member_id, choice1_view, "outer-turn-2", "0", choice2_fork, error));
            state_v2::head child_head;
            CHECK(state_v2::publish_revision(reopened, member_id, choice2_fork.branch_id, member_head.source_id,
                    {digest("member-choice2-frontier"), 3}, {}, child_head, error, true, member_activity));

            // Verify capture_messages() prefers the requested forked choice-*
            // branch on an equal-length prefix tie instead of falling back to
            // the parent branch-* (which does not hold the choice's replay receipt).
            {
                server_memory_archive::identity tie_id;
                tie_id.profile_id = "argus";
                tie_id.conversation_id = "mission-v2-tie-member-0";
                tie_id.branch_id = "branch-parent";
                const json user_msg = json{{"role", "user"}, {"content", "read part1.txt"}};
                const auto cap1 = reopened.capture_messages(tie_id, json::array({user_msg}));
                CHECK(cap1.enabled && cap1.error.empty());
                server_memory_archive::branch_view tie_view;
                CHECK(reopened.snapshot_current_branch(tie_id, cap1.branch_id, cap1.source_ids, tie_view, error));
                server_memory_archive::capture_result tie_fork;
                CHECK(reopened.fork_branch_view(tie_id, tie_view, "tie-outer-1", "0", tie_fork, error));
                tie_id.branch_id = tie_fork.branch_id;
                const json call_msg = json{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                        json{{"id", "call-tie-1"}, {"type", "function"},
                                {"function", json{{"name", "read_file"}, {"arguments", member_call_args.dump()}}}}})}};
                const auto cap2 = reopened.capture_messages(tie_id, json::array({user_msg, call_msg}));
                CHECK(cap2.enabled && cap2.error.empty());
                CHECK(cap2.branch_id == tie_fork.branch_id);

                // Also verify an assistant_output saved with reasoning_content
                // and different key order matches when echoed back verbatim,
                // keeping capture_messages() on the choice-* branch.
                server_memory_archive::identity echo_id;
                echo_id.profile_id = "argus";
                echo_id.conversation_id = "mission-v2-echo-member-0";
                echo_id.branch_id = "branch-parent";
                const auto ecap1 = reopened.capture_messages(echo_id, json::array({user_msg}));
                CHECK(ecap1.enabled && ecap1.error.empty());
                server_memory_archive::branch_view eview;
                CHECK(reopened.snapshot_current_branch(echo_id, ecap1.branch_id, ecap1.source_ids, eview, error));
                server_memory_archive::capture_result efork;
                CHECK(reopened.fork_branch_view(echo_id, eview, "echo-outer-1", "0", efork, error));
                std::string asst_src;
                CHECK(reopened.append_event(echo_id, efork.branch_id, "assistant", "assistant_output", "completed",
                        json{{"role", "assistant"}, {"content", "Reading now."},
                                {"reasoning_content", "Let me read part1."},
                                {"tool_calls", json::array({json{{"type", "function"},
                                        {"function", json{{"name", "read_file"}, {"arguments", member_call_args.dump()}}},
                                        {"id", "call-echo-1"}}})}},
                        asst_src, error));
                echo_id.branch_id = efork.branch_id;
                const json echoed_asst = json::parse(
                        std::string(R"({"content":"Reading now.","reasoning_content":"Let me read part1.","role":"assistant","tool_calls":[{"function":{"arguments":)") +
                        json(member_call_args.dump()).dump() +
                        R"(,"name":"read_file"},"id":"call-echo-1","type":"function"}]})");
                const json tool_msg = json{{"role", "tool"}, {"name", "read_file"},
                        {"tool_call_id", "call-echo-1"}, {"content", receipt_result_bytes}};
                const auto ecap2 = reopened.capture_messages(echo_id, json::array({user_msg, echoed_asst, tool_msg}));
                CHECK(ecap2.enabled && ecap2.error.empty());
                CHECK(ecap2.branch_id == efork.branch_id);
            }

            // Mismatched args (start_line), result bytes, and conversation scope fail closed.
            const json bad_args_ev = make_v2_member_event({{"start_line", 2}}, receipt_result_bytes,
                    member_id.conversation_id, choice1);
            const json bad_res_ev = make_v2_member_event(json::object(), R"({"plain_text_response":"tampered"})",
                    member_id.conversation_id, choice1);
            const json bad_scope_ev = make_v2_member_event(json::object(), receipt_result_bytes,
                    "other-member-conv", choice1);
            size_t bad_idx = 0;
            for (const auto & bad_ev : {bad_args_ev, bad_res_ev, bad_scope_ev}) {
                const std::string cid = "call-member-bad-" + std::to_string(bad_idx++);
                std::string bad_rc_src, bad_call_src, bad_res_src;
                CHECK(reopened.append_auxiliary_event(member_id, choice1, "tool", "read_only_tool_replay_v2",
                        "success", "member-v2-bad-" + std::to_string(bad_idx), bad_ev, bad_rc_src, error));
                CHECK(reopened.append_event(member_id, choice1, "assistant", "message", "success",
                        json{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                                json{{"id", cid}, {"type", "function"},
                                        {"function", json{{"name", "read_file"}, {"arguments", member_call_args.dump()}}}}})}},
                        bad_call_src, error));
                const std::string bad_wrap = json{{"_llama_tool_result_v1", {
                        {"result_bytes", receipt_result_bytes}, {"receipt_source_id", bad_rc_src},
                        {"receipt_sha256", bad_ev.at("receipt").at("receipt_sha256")}}}}.dump();
                CHECK(reopened.append_event(member_id, choice1, "tool", "tool_result", "success",
                        json{{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", cid},
                                {"isError", false}, {"content", bad_wrap}},
                        bad_res_src, error));
                std::vector<state_v2::activity_entry> bad_activity;
                CHECK(state_v2::derive_activity_for_sources(reopened, member_id, choice1,
                        {bad_call_src, bad_res_src}, bad_activity, error));
                state_v2::head bad_head;
                error.clear();
                CHECK(!state_v2::publish_revision(reopened, member_id, choice1, member_head.source_id,
                        {digest("member-bad-" + bad_rc_src), 2}, {}, bad_head, error, false, bad_activity));
                CHECK(error.find("does not match the exact archived tool call") != std::string::npos);
            }
        }

        const std::string small_goal_preview = "Goal preview with exact Unicode 🙂 and a preserved ending.";
        std::string large_step_preview;
        for (size_t i = 0; i < 2000; ++i) large_step_preview += "🙂";
        const json tail_projection = state_v2::make_bounded_projection(activity_head, {}, 2048, 8);
        const json legacy_tail_source = {
            {"schema", 1}, {"goal", {{"text", small_goal_preview}, {"source_id", file_call_source}, {"role", "user"}}},
            {"current_step", {{"text", large_step_preview}, {"source_id", command_call_source}, {"role", "assistant"}}},
            {"decisions", json::array({json{{"text", repeated(12000, 'd')}}})},
            {"tool_activity_manifest", {{"command_attempts", json::array({json{{"command", repeated(9000, 'c')}}})}}},
            {"exact_state_v2", {{"head_source_id", activity_head.source_id},
                    {"revision_sha256", activity_head.revision_sha256},
                    {"frontier", {{"sha256", activity_head.transcript_frontier.sha256},
                            {"count", activity_head.transcript_frontier.count}}},
                    {"field_entry_counts", activity_head.field_entry_counts},
                    {"field_omission_counts", activity_head.field_omission_counts},
                    {"latest_entry_refs", json::array({{{"field", "current_step"},
                            {"entry_source_id", activity_head.latest_entry_source_ids.back()}}})},
                    {"activity_entry_count", activity_head.activity_entry_count},
                    {"activity_page_source_ids", activity_head.activity_page_source_ids},
                    {"projection", tail_projection}}}
        };
        for (const size_t budget : {size_t(6144), size_t(3072), size_t(1536), size_t(768)}) {
            const json tail_view = state_v2::runtime_tail_view(legacy_tail_source, activity_head.source_id, budget);
            CHECK(tail_view.dump(2).size() <= budget);
            CHECK(tail_view.at("durable_state_source_id") == activity_head.source_id);
            CHECK(tail_view.at("exact_state_v2").at("head_source_id") == activity_head.source_id);
            CHECK(tail_view.at("exact_state_v2").at("revision_sha256") == activity_head.revision_sha256);
            CHECK(tail_view.at("exact_state_v2").at("frontier").at("sha256") == activity_head.transcript_frontier.sha256);
            CHECK(tail_view.at("exact_state_v2").contains("projection"));
            CHECK(tail_view.contains("preview_status"));
            CHECK(tail_view.dump().find(repeated(100, 'd')) == std::string::npos);
            if (budget == 6144) {
                CHECK(tail_view.at("goal_preview").at("text") == small_goal_preview);
                CHECK(tail_view.at("current_step_preview").at("preview_truncated") == true);
                CHECK(tail_view.at("current_step_preview").at("text").get<std::string>().size() < large_step_preview.size());
            }
        }
        for (size_t repeat = 0; repeat < 3; ++repeat) {
            CHECK(state_v2::load_head(reopened, id, "main", activity_head.source_id, activity_reopened, error));
            CHECK(activity_reopened.source_id == activity_head.source_id &&
                    activity_reopened.latest_entry_source_ids.size() == 6 &&
                    activity_reopened.field_entry_counts.size() == 6 &&
                    activity_reopened.field_omission_counts.size() == 6 &&
                    activity_reopened.activity_page_source_ids.size() == 2);
        }
        const auto preserved_head_id = activity_reopened.source_id;
        error.clear();
        CHECK(!state_v2::load_head(reopened, id, "main", activity_refs.front().source_id,
                activity_reopened, error));
        CHECK(!error.empty() && activity_reopened.source_id == preserved_head_id &&
                activity_reopened.latest_entry_source_ids.size() == 6 &&
                activity_reopened.field_entry_counts.size() == 6 &&
                activity_reopened.activity_page_source_ids.size() == 2);
        error.clear();
        restored = activity_head;

        state_v2::head reset_head;
        CHECK(state_v2::publish_revision(reopened, id, "main", restored.source_id,
                {digest("fresh-lineage-frontier"), 1}, fresh_claims, reset_head, error, true));
        CHECK(reset_head.previous_source_id.empty() && reset_head.previous_revision_sha256.empty());
        CHECK(reset_head.field_entry_counts[static_cast<size_t>(state_v2::field::goal)] == 1);
        CHECK(reset_head.field_entry_counts[static_cast<size_t>(state_v2::field::decision)] == 0);
        std::vector<state_v2::entry_ref> reset_entries;
        CHECK(state_v2::read_revision_entries(reopened, id, "main", reset_head, 0, reset_entries, error));
        CHECK(reset_entries.size() == 1 && read_all(reopened, id, reset_entries.front()) == fresh_goal);
        CHECK(state_v2::read_recall_range(reopened, id, "main", reset_head.source_id,
                0, 4096, recalled, recall_handled, error));
        CHECK(recall_handled && recalled.text.find("\"schema\":2") != std::string::npos &&
                recalled.text.find("\"field_entry_counts\"") != std::string::npos);
        CHECK(state_v2::read_recall_range(reopened, id, "main", reset_entries.front().source_id,
                0, 11, recalled, recall_handled, error));
        CHECK(recall_handled && recalled.text == fresh_goal.substr(0, 11));
        CHECK(state_v2::read_recall_range(reopened, id, "main", reset_entries.front().chunk_source_ids.front(),
                0, 11, recalled, recall_handled, error));
        CHECK(recall_handled && recalled.text == fresh_goal.substr(0, 11));
        const std::string late_search_marker = "WORKING_STATE_V2_LATE_SEARCH_MARKER";
        const std::string late_search_text = repeated(14000, '\n') + late_search_marker + "-tail";
        const std::string late_search_hash = digest(late_search_text);
        const json searchable_chunk = {{"schema", 2}, {"value_sha256", late_search_hash},
                {"chunk_index", 0}, {"byte_offset", 0}, {"total_bytes", late_search_text.size()},
                {"chunk_sha256", late_search_hash}, {"text", late_search_text}};
        std::string searchable_chunk_id;
        CHECK(reopened.append_auxiliary_event(id, "main", "memory", "working_state_v2_chunk", "derived",
                "late-search-fixture", searchable_chunk, searchable_chunk_id, error));
        std::string retried_searchable_chunk_id;
        CHECK(reopened.append_auxiliary_event(id, "main", "memory", "working_state_v2_chunk", "derived",
                "late-search-fixture", searchable_chunk, retried_searchable_chunk_id, error));
        CHECK(retried_searchable_chunk_id == searchable_chunk_id);
        const auto search_hits = reopened.search(id, "main", late_search_marker, {}, 8, error);
        CHECK(error.empty());
        auto chunk_hit = std::find_if(search_hits.begin(), search_hits.end(), [&](const auto & hit) {
            return hit.source_id == searchable_chunk_id;
        });
        CHECK(chunk_hit != search_hits.end() && chunk_hit->byte_offset == 0);
        CHECK(state_v2::read_recall_range(reopened, id, "main", chunk_hit->source_id,
                chunk_hit->byte_offset, state_v2::MAX_VALUE_PAGE_BYTES, recalled, recall_handled, error));
        CHECK(recall_handled && recalled.text.find(late_search_marker) != std::string::npos);
        const std::string descriptor_marker = "V2_DESCRIPTOR_METADATA_NOT_SEARCHABLE";
        std::string descriptor_id;
        CHECK(reopened.append_auxiliary_event(id, "main", "memory", "working_state_v2_entry", "derived",
                "descriptor-search-fixture", json{{"schema", 2}, {"metadata", descriptor_marker}},
                descriptor_id, error));
        const auto descriptor_hits = reopened.search(id, "main", descriptor_marker, {}, 8, error);
        CHECK(error.empty());
        CHECK(std::none_of(descriptor_hits.begin(), descriptor_hits.end(), [&](const auto & hit) {
            return hit.source_id == descriptor_id;
        }));
        CHECK(!state_v2::read_recall_range(reopened, id, "other", reset_entries.front().source_id,
                0, 11, recalled, recall_handled, error));
        CHECK(recall_handled && !error.empty());
        error.clear();
        state_v2::head old_head_still_archived;
        CHECK(state_v2::load_head(reopened, id, "main", restored.source_id, old_head_still_archived, error));
        CHECK(old_head_still_archived.revision_sha256 == restored.revision_sha256);
        restored = reset_head;

        // Serialized numeric fields must reject negative and floating values.
        auto malformed_head = [](const json & frontier_count, const json & field_count) {
            json field_counts = json::array({0,0,0,0,0,0});
            json omission_counts = json::array({0,0,0,0,0,0});
            field_counts[0] = field_count;
            return json{{"schema", 2}, {"head", {
                    {"schema", 2}, {"revision_sha256", std::string(64, '0')},
                    {"previous_source_id", ""}, {"previous_revision_sha256", ""},
                    {"frontier", {{"sha256", digest("malformed-frontier")}, {"count", frontier_count}}},
                    {"delta_page_source_ids", json::array()},
                    {"latest_entry_source_ids", json::array({"","","","","",""})},
                    {"field_entry_counts", field_counts}, {"field_omission_counts", omission_counts}}},
                    {"revision_sha256", std::string(64, '0')}};
        };
        for (size_t malformed_index = 0; malformed_index < 2; ++malformed_index) {
            const server_memory_archive::identity malformed_id{"profile-v2", "malformed-v2-" + std::to_string(malformed_index), "main"};
            const json payload = malformed_index == 0
                    ? malformed_head(-1, 0) : malformed_head(0, 1.5);
            std::string malformed_event, malformed_error;
            CHECK(reopened.append_auxiliary_event(malformed_id, "main", "memory", "working_state_v2_head", "derived",
                    "malformed-head-" + std::to_string(malformed_index), payload, malformed_event, malformed_error));
            state_v2::head malformed_result;
            CHECK(!state_v2::load_latest_head(reopened, malformed_id, "main", malformed_result, malformed_error));
            CHECK(!malformed_error.empty());
            CHECK(!state_v2::read_recall_range(reopened, malformed_id, "main", malformed_event,
                    0, 128, recalled, recall_handled, malformed_error));
            CHECK(recall_handled && !malformed_error.empty());
        }
        const server_memory_archive::identity tampered_id{"profile-v2", "tampered-v2", "main"};
        std::string tampered_entry;
        std::string tampered_error;
        CHECK(reopened.append_auxiliary_event(tampered_id, "main", "memory", "working_state_v2_entry", "derived",
                "tampered-entry-fixture", json{{"schema", 2}}, tampered_entry, tampered_error));
        CHECK(!state_v2::read_recall_range(reopened, tampered_id, "main", tampered_entry,
                0, 128, recalled, recall_handled, tampered_error));
        CHECK(recall_handled && !tampered_error.empty());
        error.clear();

        state_v2::head wrong_branch;
        CHECK(!state_v2::load_head(reopened, id, "other", restored.source_id, wrong_branch, error));
        CHECK(!error.empty());
        error.clear();

        // A forged source slice is rejected before any new head can publish.
        std::string bad_source;
        CHECK(reopened.append_event(id, "main", "user", "message", "success",
                json{{"role", "user"}, {"content", "authoritative value"}}, bad_source, error));
        state_v2::head rejected;
        CHECK(!state_v2::publish_revision(reopened, id, "main", restored.source_id,
                {digest("bad-source-frontier"), 99},
                {{state_v2::field::key_value, "forged value", bad_source, true, 0}}, rejected, error));
        CHECK(!error.empty());
        error.clear();
        state_v2::head still_current;
        CHECK(state_v2::load_latest_head(reopened, id, "main", still_current, error));
        CHECK(still_current.source_id == restored.source_id);

        // Two concurrent writers that observed the same previous head cannot
        // both publish: the archive database transaction serializes the CAS.
        std::array<std::string, 2> source_ids;
        for (size_t i = 0; i < source_ids.size(); ++i) {
            CHECK(reopened.append_event(id, "main", "user", "message", "success",
                    json{{"role", "user"}, {"content", "race source " + std::to_string(i)}}, source_ids[i], error));
        }
        std::array<bool, 2> success{};
        std::array<std::string, 2> errors;
        std::array<state_v2::head, 2> heads;
        std::array<std::thread, 2> writers;
        for (size_t i = 0; i < writers.size(); ++i) {
            writers[i] = std::thread([&, i] {
                const std::string value = "race exact " + std::to_string(i);
                success[i] = state_v2::publish_revision(reopened, id, "main", restored.source_id,
                        {digest("race-frontier"), 100 + i},
                        {{state_v2::field::decision, value, source_ids[i], false, 0}}, heads[i], errors[i]);
            });
        }
        for (auto & writer : writers) writer.join();
        CHECK(static_cast<unsigned>(success[0]) + static_cast<unsigned>(success[1]) == 1);
        state_v2::head after_race;
        CHECK(state_v2::load_latest_head(reopened, id, "main", after_race, error));

        // Force a late quota failure after the original head exists. Orphaned
        // immutable chunks are harmless; publication must keep the old head.
        const auto quota_root = root / "quota";
        CHECK(fs::create_directory(quota_root));
        server_memory_archive::archive setup_archive(quota_root, 8 * 1024 * 1024, 0);
        const server_memory_archive::identity quota_id{"quota-profile", "quota-chat", "main"};
        std::string quota_source;
        CHECK(setup_archive.append_event(quota_id, "main", "user", "message", "success",
                json{{"role", "user"}, {"content", "small source"}}, quota_source, error));
        state_v2::head quota_head;
        CHECK(state_v2::publish_revision(setup_archive, quota_id, "main", "",
                {digest("quota-frontier-0"), 1},
                {{state_v2::field::goal, "initial", quota_source, false, 0}}, quota_head, error));
        uint64_t setup_bytes = 0;
        for (fs::recursive_directory_iterator it(quota_root), end; it != end; ++it) {
            if (it->is_regular_file()) setup_bytes += it->file_size();
        }
        CHECK(setup_bytes > 0);
        // Reopen the same archive with a deterministic allowance above its
        // measured setup footprint, so initialization is not the quota case.
        server_memory_archive::archive quota_archive(quota_root, setup_bytes + 512 * 1024, 0);
        std::string pseudo_random(1024 * 1024, '\0');
        uint32_t seed = 0x31415926u;
        for (auto & c : pseudo_random) { seed = seed * 1664525u + 1013904223u; c = static_cast<char>(32 + seed % 95); }
        state_v2::head quota_failed;
        CHECK(!state_v2::publish_revision(quota_archive, quota_id, "main", quota_head.source_id,
                {digest("quota-frontier-1"), 2},
                {{state_v2::field::key_value, pseudo_random, quota_source, false, 0}}, quota_failed, error));
        CHECK(!error.empty());
        state_v2::head quota_still_current;
        error.clear();
        CHECK(state_v2::load_latest_head(quota_archive, quota_id, "main", quota_still_current, error));
        CHECK(quota_still_current.source_id == quota_head.source_id);

        std::printf("working-state-v2: %u checks passed\n", checks);
        fs::remove_all(root);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "working-state-v2 failed after %u checks: %s\n", checks, e.what());
        if (owned) {
            try { fs::remove_all(root); } catch (...) {}
        }
        return 1;
    }
#endif
}
