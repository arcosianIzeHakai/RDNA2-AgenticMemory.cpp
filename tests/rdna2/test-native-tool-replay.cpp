#include "server-tools.h"
#include "server-memory-archive.h"
#include "server-tool-replay.h"

#include <chrono>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <cstdio>
#include <thread>

#if defined(_WIN32)
#include <cstdlib>
#endif

namespace fs = std::filesystem;
using server_memory_archive::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("check failed"); } } while (0)

struct owned_tree {
    fs::path path;
    bool owned = false;
    ~owned_tree() { if (owned) { std::error_code ec; fs::remove_all(path, ec); } }
};

struct env_restore {
    std::string key;
    std::string previous;
    bool had_previous = false;
    explicit env_restore(std::string name) : key(std::move(name)) {
        if (const char * value = std::getenv(key.c_str())) { previous = value; had_previous = true; }
    }
    void set(const std::string & value) {
#if defined(_WIN32)
        _putenv_s(key.c_str(), value.c_str());
#endif
    }
    void restore() {
#if defined(_WIN32)
        _putenv_s(key.c_str(), had_previous ? previous.c_str() : "");
#endif
    }
    ~env_restore() { restore(); }
};

static void write_bytes(const fs::path & path, const std::string & bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    CHECK(bool(out));
}

static std::string replay_result_bytes(const server_http_res_ptr & response) {
    CHECK(response != nullptr);
    const auto wire = json::parse(response->data);
    server_tool_replay::transcript_result_envelope envelope;
    std::string error;
    CHECK(server_tool_replay::parse_transcript_result_envelope(wire, envelope, error));
    CHECK(envelope.present);
    CHECK(!envelope.receipt_source_id.empty() && envelope.receipt_sha256.size() == 64);
    return envelope.result_bytes;
}

static server_http_res_ptr call_read_file(
        server_tools & tools,
        const std::string & body,
        const std::string & cwd,
        const std::string & profile,
        const std::string & conversation,
        const std::string & branch = {},
        const std::string & response_type = {}) {
    std::map<std::string, std::string> headers = {
        {"X-Tool-Cwd", cwd},
        {"X-Conversation-Id", conversation},
        {"X-Llama-Profile-Id", profile},
    };
    if (!branch.empty()) headers["X-Llama-Branch-Id"] = branch;
    if (!response_type.empty()) headers["X-Resp-Type"] = response_type;
    const std::function<bool()> never_stop = [] { return false; };
    server_http_req req{{}, std::move(headers), "/tools", {}, body, {}, never_stop};
    return tools.handle_post(req);
}

static server_http_res_ptr call_native_tool(
        server_tools & tools,
        const std::string & body,
        const std::string & cwd,
        const std::string & profile,
        const std::string & conversation,
        const std::string & branch = {}) {
    std::map<std::string, std::string> headers = {
        {"X-Tool-Cwd", cwd},
        {"X-Conversation-Id", conversation},
        {"X-Llama-Profile-Id", profile},
    };
    if (!branch.empty()) headers["X-Llama-Branch-Id"] = branch;
    const std::function<bool()> never_stop = [] { return false; };
    server_http_req req{{}, std::move(headers), "/tools", {}, body, {}, never_stop};
    return tools.handle_post(req);
}

int main() {
#if !defined(_WIN32)
    std::puts("Native tool replay integration fixture is Windows-only");
    return 77;
#else
    try {
    env_restore archive_env("LLAMA_MEMORY_ARCHIVE_DIR");
    env_restore reserve_env("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES");
    env_restore quota_env("LLAMA_MEMORY_ARCHIVE_QUOTA_BYTES");
    const char * env_temp = std::getenv("LLAMA_TEST_TEMP_DIR");
    const fs::path base = (env_temp && *env_temp)
            ? fs::absolute(fs::u8path(env_temp))
            : fs::temp_directory_path() / "llama-native-tool-replay-tests";
    fs::create_directories(base);
    const fs::path root = base /
            ("native-tool-replay-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    owned_tree tree{root, false};
    CHECK(root.parent_path() == base);
    CHECK(!fs::exists(root));
    CHECK(fs::create_directory(root));
    tree.owned = true;
    CHECK(fs::create_directory(root / "workspace"));
    const fs::path archive_root = root / "archive";
    const fs::path quota_archive_root = root / "quota-archive";
    archive_env.set(archive_root.u8string());
    _putenv_s("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");
    const fs::path workspace = root / "workspace";
    const fs::path source_file = workspace / "readme.txt";
    write_bytes(source_file, "first version\n");

    server_mcp mcp;
    server_tools tools;
    tools.setup({"read_file", "grep_search", "file_glob_search"}, mcp, "");
    const std::string body = "{ \"tool\": \"read_file\", \"params\": { \"path\": \"readme.txt\" } }";
    auto first = call_read_file(tools, body, workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(first && first->status == 200 && first->headers.at("x-llama-tool-replay") == "miss");
    const std::string first_wire = first->data;
    const std::string first_data = replay_result_bytes(first);
    CHECK(json::parse(first_data).at("plain_text_response").get<std::string>() == "first version\n");
    CHECK(!first->headers.at("x-llama-tool-replay-source").empty());

    auto hit = call_read_file(tools, body, workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(hit && hit->status == 200 && hit->headers.at("x-llama-tool-replay") == "hit");
    CHECK(hit->data == first_wire && replay_result_bytes(hit) == first_data &&
            hit->headers.at("x-llama-tool-replay-source") == first->headers.at("x-llama-tool-replay-source"));

    const std::string whitespace_variant = "{\"tool\":\"read_file\",\"params\":{\"path\":\"readme.txt\"}}";
    auto canonical_hit = call_read_file(tools, whitespace_variant, workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(canonical_hit && canonical_hit->headers.at("x-llama-tool-replay") == "hit");
    CHECK(canonical_hit->data == first_wire);

    const std::string absolute_path_body = "{\"tool\":\"read_file\",\"params\":{\"path\":" +
            json((workspace / "readme.txt").u8string()).dump() + "}}";
    auto canonical_path_hit = call_read_file(tools, absolute_path_body, workspace.u8string(),
            "profile-a", "chat-a", "branch-a");
    CHECK(canonical_path_hit && canonical_path_hit->headers.at("x-llama-tool-replay") == "hit");
    CHECK(canonical_path_hit->data == first_wire);

    // Identical concurrent read-only requests share one in-flight dispatch.
    // The waiter rechecks the durable archive receipt after acquiring the
    // turn, returning the same bytes as a replay hit instead of repeating
    // the tool operation.
    std::atomic<int> concurrent_ready{0};
    std::atomic<bool> concurrent_start{false};
    server_http_res_ptr concurrent_a, concurrent_b;
    auto await_concurrent_start = [&]() {
        concurrent_ready.fetch_add(1);
        while (!concurrent_start.load()) std::this_thread::yield();
    };
    std::thread request_a([&]() {
        await_concurrent_start();
        concurrent_a = call_read_file(tools, body, workspace.u8string(), "profile-a", "concurrent-chat", "branch-a");
    });
    std::thread request_b([&]() {
        await_concurrent_start();
        concurrent_b = call_read_file(tools, body, workspace.u8string(), "profile-a", "concurrent-chat", "branch-a");
    });
    while (concurrent_ready.load() != 2) std::this_thread::yield();
    concurrent_start.store(true);
    request_a.join();
    request_b.join();
    CHECK(concurrent_a && concurrent_b && concurrent_a->status == 200 && concurrent_b->status == 200);
    CHECK(concurrent_a->data == concurrent_b->data);
    CHECK((concurrent_a->headers.at("x-llama-tool-replay") == "miss" &&
            concurrent_b->headers.at("x-llama-tool-replay") == "hit") ||
          (concurrent_b->headers.at("x-llama-tool-replay") == "miss" &&
            concurrent_a->headers.at("x-llama-tool-replay") == "hit"));
    CHECK(!concurrent_a->headers.at("x-llama-tool-receipt").empty() &&
            !concurrent_b->headers.at("x-llama-tool-receipt").empty());

    write_bytes(source_file, "second version\n");
    auto changed = call_read_file(tools, body, workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(changed && changed->headers.at("x-llama-tool-replay") == "miss");
    CHECK(json::parse(replay_result_bytes(changed)).at("plain_text_response").get<std::string>() == "second version\n");

    // A new server_tools instance still reads the durable result record.
    server_tools restarted_tools;
    restarted_tools.setup({"read_file", "grep_search", "file_glob_search"}, mcp, "");
    auto restart_hit = call_read_file(restarted_tools, body, workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(restart_hit && restart_hit->headers.at("x-llama-tool-replay") == "hit");
    CHECK(restart_hit->data == changed->data);

    auto profile_miss = call_read_file(restarted_tools, body, workspace.u8string(), "profile-b", "chat-a", "branch-a");
    CHECK(profile_miss && profile_miss->headers.at("x-llama-tool-replay") == "miss");
    auto conversation_miss = call_read_file(restarted_tools, body, workspace.u8string(), "profile-a", "chat-b", "branch-a");
    CHECK(conversation_miss && conversation_miss->headers.at("x-llama-tool-replay") == "miss");
    auto branch_miss = call_read_file(restarted_tools, body, workspace.u8string(), "profile-a", "chat-a", "branch-b");
    CHECK(branch_miss && branch_miss->headers.at("x-llama-tool-replay") == "miss");

    // The effective working directory is part of the native request identity,
    // even when the relative path and file bytes are the same.
    const fs::path second_workspace = root / "workspace-two";
    CHECK(fs::create_directory(second_workspace));
    write_bytes(second_workspace / "readme.txt", "second version\n");
    auto other_cwd = call_read_file(restarted_tools, body, second_workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(other_cwd && other_cwd->status == 200 && other_cwd->headers.at("x-llama-tool-replay") == "miss");
    CHECK(replay_result_bytes(other_cwd) == replay_result_bytes(changed));
    auto other_cwd_hit = call_read_file(restarted_tools, body, second_workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(other_cwd_hit && other_cwd_hit->headers.at("x-llama-tool-replay") == "hit" && other_cwd_hit->data == other_cwd->data);

    // x-resp-type is out-of-band from the wire body, but changes read_file's
    // result and therefore must participate in the replay identity.
    auto base64_miss = call_read_file(restarted_tools, body, second_workspace.u8string(), "profile-a", "chat-a", "branch-a", "base64");
    CHECK(base64_miss && base64_miss->status == 200 && base64_miss->headers.at("x-llama-tool-replay") == "miss");
    const auto base64_result = json::parse(replay_result_bytes(base64_miss));
    CHECK(base64_result.contains("base64") && !base64_result.contains("plain_text_response") &&
            replay_result_bytes(base64_miss) != replay_result_bytes(other_cwd));
    auto base64_hit = call_read_file(restarted_tools, body, second_workspace.u8string(), "profile-a", "chat-a", "branch-a", "base64");
    CHECK(base64_hit && base64_hit->status == 200 && base64_hit->headers.at("x-llama-tool-replay") == "hit");
    CHECK(base64_hit->data == base64_miss->data);

    // read_file's line range and line-number formatting affect the result and
    // must participate in the replay identity. Explicit defaults normalize to
    // the same request as omitted options.
    const fs::path ranged_file = workspace / "ranged.txt";
    write_bytes(ranged_file, "alpha\nbeta\ngamma\n");
    const std::string ranged_default = R"({"tool":"read_file","params":{"path":"ranged.txt"}})";
    const std::string ranged_explicit_defaults = R"({"tool":"read_file","params":{"path":"ranged.txt","start_line":1,"end_line":-1,"append_loc":false}})";
    auto range_first = call_read_file(restarted_tools, ranged_default, workspace.u8string(), "profile-a", "range-chat", "branch-a");
    CHECK(range_first && range_first->status == 200 && range_first->headers.at("x-llama-tool-replay") == "miss");
    auto range_default_hit = call_read_file(restarted_tools, ranged_explicit_defaults, workspace.u8string(), "profile-a", "range-chat", "branch-a");
    CHECK(range_default_hit && range_default_hit->status == 200 && range_default_hit->headers.at("x-llama-tool-replay") == "hit" &&
            range_default_hit->data == range_first->data);
    const std::string ranged_second_line = R"({"tool":"read_file","params":{"path":"ranged.txt","start_line":2,"end_line":2}})";
    auto range_miss = call_read_file(restarted_tools, ranged_second_line, workspace.u8string(), "profile-a", "range-chat", "branch-a");
    CHECK(range_miss && range_miss->status == 200 && range_miss->headers.at("x-llama-tool-replay") == "miss");
    CHECK(json::parse(replay_result_bytes(range_miss)).at("plain_text_response").get<std::string>() == "beta\n");
    const std::string ranged_numbered = R"({"tool":"read_file","params":{"path":"ranged.txt","start_line":2,"end_line":2,"append_loc":true}})";
    auto numbered_miss = call_read_file(restarted_tools, ranged_numbered, workspace.u8string(), "profile-a", "range-chat", "branch-a");
    CHECK(numbered_miss && numbered_miss->status == 200 && numbered_miss->headers.at("x-llama-tool-replay") == "miss");
    CHECK(json::parse(replay_result_bytes(numbered_miss)).at("plain_text_response").get<std::string>() == "2\u2192beta\n");

    // A successful native read whose result cannot be journaled must fail
    // closed at the HTTP route and leave no result to replay after quota recovers.
    const std::string quota_body = "{\"tool\":\"read_file\",\"params\":{\"path\":\"readme.txt\"}}";
    // Keep the intentionally quota-starved profile in a separate archive root
    // so it cannot consume space needed by the remaining replay assertions.
    archive_env.set(quota_archive_root.u8string());
    quota_env.set("1");
    auto quota_failure = call_read_file(restarted_tools, quota_body, workspace.u8string(), "quota-profile", "quota-chat", "quota-branch");
    CHECK(quota_failure && quota_failure->status == 500);
    archive_env.set(archive_root.u8string());
    quota_env.set("20000000000");
    auto after_quota_recovery = call_read_file(restarted_tools, quota_body, workspace.u8string(), "quota-profile", "quota-chat", "quota-branch");
    CHECK(after_quota_recovery && after_quota_recovery->status == 200 &&
            after_quota_recovery->headers.at("x-llama-tool-replay") == "miss");
    CHECK(json::parse(replay_result_bytes(after_quota_recovery)).at("plain_text_response").get<std::string>() == "second version\n");
    auto after_quota_recovery_hit = call_read_file(restarted_tools, quota_body, workspace.u8string(), "quota-profile", "quota-chat", "quota-branch");
    CHECK(after_quota_recovery_hit && after_quota_recovery_hit->status == 200 &&
            after_quota_recovery_hit->headers.at("x-llama-tool-replay") == "hit");
    CHECK(after_quota_recovery_hit->data == after_quota_recovery->data);

    // grep_search is replayed only for a single regular file under the
    // registered workspace. The file hash and exact search arguments are part
    // of the request identity, so changing file bytes forces a fresh result.
    const fs::path search_file = workspace / "search.txt";
    write_bytes(search_file, "needle one\nother\n");
    const std::string grep_body = R"({"tool":"grep_search","params":{"path":"search.txt","pattern":"needle","return_line_numbers":true}})";
    auto grep_first = call_native_tool(restarted_tools, grep_body, workspace.u8string(), "profile-a", "grep-chat", "branch-a");
    CHECK(grep_first && grep_first->status == 200 && grep_first->headers.at("x-llama-tool-replay") == "miss");
    CHECK(json::parse(replay_result_bytes(grep_first)).at("plain_text_response").get<std::string>().find("needle one") != std::string::npos);
    auto grep_hit = call_native_tool(restarted_tools, grep_body, workspace.u8string(), "profile-a", "grep-chat", "branch-a");
    CHECK(grep_hit && grep_hit->status == 200 && grep_hit->headers.at("x-llama-tool-replay") == "hit" &&
            grep_hit->data == grep_first->data);
    const std::string grep_other_pattern = R"({"tool":"grep_search","params":{"path":"search.txt","pattern":"other","return_line_numbers":true}})";
    auto grep_other = call_native_tool(restarted_tools, grep_other_pattern, workspace.u8string(), "profile-a", "grep-chat", "branch-a");
    CHECK(grep_other && grep_other->status == 200 && grep_other->headers.at("x-llama-tool-replay") == "miss");
    CHECK(json::parse(replay_result_bytes(grep_other)).at("plain_text_response").get<std::string>().find("other") != std::string::npos);
    const std::string grep_other_explicit_defaults = R"({"tool":"grep_search","params":{"path":"search.txt","pattern":"other","include":"**","exclude":"","return_line_numbers":true,"literal":false,"ignore_case":false,"context_lines":0,"offset":0}})";
    auto grep_other_default_hit = call_native_tool(restarted_tools, grep_other_explicit_defaults, workspace.u8string(), "profile-a", "grep-chat", "branch-a");
    CHECK(grep_other_default_hit && grep_other_default_hit->status == 200 &&
            grep_other_default_hit->headers.at("x-llama-tool-replay") == "hit" && grep_other_default_hit->data == grep_other->data);
    const std::string grep_absolute_path = "{\"tool\":\"grep_search\",\"params\":{\"path\":" +
            json(search_file.u8string()).dump() + ",\"pattern\":\"other\"}}";
    auto grep_absolute = call_native_tool(restarted_tools, grep_absolute_path, workspace.u8string(), "profile-a", "grep-chat", "branch-a");
    CHECK(grep_absolute && grep_absolute->status == 200 && grep_absolute->headers.at("x-llama-tool-replay") == "miss");
    CHECK(json::parse(replay_result_bytes(grep_absolute)).at("plain_text_response").get<std::string>().find(search_file.u8string()) != std::string::npos);
    write_bytes(search_file, "needle changed\nother\n");
    auto grep_changed = call_native_tool(restarted_tools, grep_body, workspace.u8string(), "profile-a", "grep-chat", "branch-a");
    CHECK(grep_changed && grep_changed->status == 200 && grep_changed->headers.at("x-llama-tool-replay") == "miss" &&
            grep_changed->data != grep_first->data);

    // Recursive searches bind replay identity to all bounded tree paths and
    // contents. A new or modified file therefore invalidates the old result.
    const std::string grep_directory_body = R"({"tool":"grep_search","params":{"path":".","pattern":"needle"}})";
    auto grep_directory = call_native_tool(restarted_tools, grep_directory_body, workspace.u8string(), "profile-a", "grep-dir", "branch-a");
    CHECK(grep_directory && grep_directory->status == 200 && grep_directory->headers.at("x-llama-tool-replay") == "miss");
    auto grep_directory_hit = call_native_tool(restarted_tools, grep_directory_body, workspace.u8string(), "profile-a", "grep-dir", "branch-a");
    CHECK(grep_directory_hit && grep_directory_hit->status == 200 &&
            grep_directory_hit->headers.at("x-llama-tool-replay") == "hit" && grep_directory_hit->data == grep_directory->data);

    const std::string glob_body = R"({"tool":"file_glob_search","params":{"path":".","include":"*.txt"}})";
    auto glob_first = call_native_tool(restarted_tools, glob_body, workspace.u8string(), "profile-a", "glob-chat", "branch-a");
    CHECK(glob_first && glob_first->status == 200 && glob_first->headers.at("x-llama-tool-replay") == "miss");
    auto glob_hit = call_native_tool(restarted_tools, glob_body, workspace.u8string(), "profile-a", "glob-chat", "branch-a");
    CHECK(glob_hit && glob_hit->status == 200 && glob_hit->headers.at("x-llama-tool-replay") == "hit" && glob_hit->data == glob_first->data);
    write_bytes(workspace / "added.txt", "new tree entry\n");
    auto glob_changed = call_native_tool(restarted_tools, glob_body, workspace.u8string(), "profile-a", "glob-chat", "branch-a");
    CHECK(glob_changed && glob_changed->status == 200 && glob_changed->headers.at("x-llama-tool-replay") == "miss" && glob_changed->data != glob_first->data);

    // Native read_file reports this as an error JSON response. The replay
    // dispatcher fails closed after journaling its non-replayable result and
    // does not attach a replay receipt to the HTTP error.
    const fs::path oversized = workspace / "oversized.txt";
    write_bytes(oversized, std::string(20 * 1024, 'x'));
    const std::string error_body = "{\"tool\":\"read_file\",\"params\":{\"path\":\"oversized.txt\"}}";
    auto read_error = call_read_file(restarted_tools, error_body, workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(read_error && read_error->status == 500 && !read_error->headers.count("x-llama-tool-replay"));
    CHECK(json::parse(read_error->data).is_object());
    auto read_error_again = call_read_file(restarted_tools, error_body, workspace.u8string(), "profile-a", "chat-a", "branch-a");
    CHECK(read_error_again && read_error_again->status == 500 && !read_error_again->headers.count("x-llama-tool-replay"));

    std::printf("PASS: %u native /tools replay checks\n", checks);
    return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
#endif
}
