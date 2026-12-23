#include "../../tools/server/server-archive-corpus-index.h"
#include "llama-storage-stream.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace server_memory_archive;
using namespace server_archive_corpus_index;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("archive corpus projection check failed"); } } while (0)

struct retained_root {
    fs::path path;
    ~retained_root() {
        std::fprintf(stderr, "archive corpus-projection fixture retained at %s\n", path.string().c_str());
    }
};

static fs::path make_root() {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-corpus-projection") /
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
}

static std::vector<llama_token> encode(std::string_view text) {
    std::vector<llama_token> tokens;
    tokens.reserve(text.size());
    for (unsigned char byte : text) tokens.push_back(static_cast<llama_token>(byte) + 1);
    return tokens;
}

static bounded_tokenizer tokenizer() {
    return [](std::string_view text, size_t maximum, llama_tokens & tokens, std::string & error) {
        tokens.clear();
        if (text.size() > maximum) {
            error = "projection fixture tokenizer bound exceeded";
            return false;
        }
        tokens.reserve(text.size());
        for (unsigned char byte : text) tokens.push_back(static_cast<llama_token>(byte) + 1);
        error.clear();
        return true;
    };
}

static draft_scope test_scope() {
    return {std::string(64, '1'), std::string(64, '2'), std::string(64, '3')};
}

static bool lookup(server_disk_suffix_index::index & index, std::string_view text,
        server_disk_suffix_index::match & match, std::string & error) {
    return index.draft(encode(text), 16, match, error);
}

static void expect_full_match(server_disk_suffix_index::index & index, std::string_view text,
        const std::string & source_id) {
    std::string error;
    server_disk_suffix_index::match match;
    CHECK(lookup(index, text, match, error));
    CHECK(error.empty() && match.source_key == source_id &&
            match.matched_tokens == encode(text).size() && match.matched_tokens > 0);
}

static void expect_no_full_match(server_disk_suffix_index::index & index, std::string_view text) {
    std::string error;
    server_disk_suffix_index::match match;
    const bool found = lookup(index, text, match, error);
    CHECK(error.empty());
    CHECK(!found || match.matched_tokens < encode(text).size());
}

static void test_current_projection_coverage() {
    const fs::path root = make_root();
    fs::create_directories(root);
    retained_root keep{root};

    archive store(root / "archive", 64 * 1024 * 1024, 0);
    const identity id{"projection-profile", "projection-chat", "main", false};
    std::string structured_id, tool_id, object_args_id, mixed_id, error;
    const std::string long_content = "CHUNK_SPLIT_START" + std::string(5000, 'x') + "CHUNK_SPLIT_END";

    // Structured content exercises text, numeric and boolean data values,
    // while protocol IDs and media/base64 fields must remain excluded.
    const json structured = {
        {"role", "ROOT_ROLE_SECRET_SENTINEL"},
        {"content", json::array({
            json{{"type", "text"}, {"text", "VISIBLE-STRUCTURED-MARKER FOLLOWING-STRUCTURED-TEXT"}},
            json{{"type", "text"}, {"text", long_content}},
            json{{"type", "number"}, {"value", 987654321}, {"enabled", true}},
            json{{"type", "image"}, {"id", "IGNORED_CONTENT_ID_SENTINEL"},
                    {"image_url", "data:image/png;base64,MEDIA_SECRET_SENTINEL"},
                    {"base64", "BASE64_SECRET_SENTINEL"}}
        })}
    };
    CHECK(store.append_auxiliary_event(id, "main", "user", "message", "success", "structured-numeric",
            structured, structured_id, error));
    CHECK(error.empty() && !structured_id.empty());

    // A common assistant tool-call shape has null content and stores the
    // executable script only in tool_calls[].function.arguments.
    const json tool_call = {
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({json{
            {"id", "CALL_ID_SECRET_SENTINEL"},
            {"type", "function"},
            {"function", json{
                {"name", "NULLCONTENT_HANDLER_ALPHA"},
                {"arguments", R"({"script":"RUN_THIS_SCRIPT_SENTINEL","path":"D:/projection.txt"})"}
            }}
        }})}
    };
    CHECK(store.append_auxiliary_event(id, "main", "assistant", "message", "completed", "null-content-tool-call",
            tool_call, tool_id, error));
    CHECK(error.empty() && !tool_id.empty());

    // These names are ordinary function-argument parameters despite also
    // being common protocol keys elsewhere in a tool-call envelope.
    const json object_tool_call = {
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls", json::array({json{
            {"id", "OBJECT_CALL_ID_SECRET_OMEGA"},
            {"type", "function"},
            {"function", json{
                {"name", "OBJECTARGS_HANDLER_GAMMA"},
                {"arguments", json{
                    {"status", "STATUS_PARAMETER_ALPHA"},
                    {"id", "ID_PARAMETER_BETA"},
                    {"name", "NAME_PARAMETER_DELTA"},
                    {"type", 42424242},
                    {"image_url", "data:image/png;base64,OBJECT_MEDIA_SECRET"},
                    {"base64", "OBJECT_BASE64_SECRET"}
                }}
            }}
        }})}
    };
    CHECK(store.append_auxiliary_event(id, "main", "assistant", "message", "completed", "object-arguments-tool-call",
            object_tool_call, object_args_id, error));
    CHECK(error.empty() && !object_args_id.empty());

    const json mixed = {
        {"role", "assistant"},
        {"content", "MIXED_ASSISTANT_CONTENT_SENTINEL"},
        {"tool_calls", json::array({json{
            {"id", "MIXED_CALL_ID_SECRET_SENTINEL"},
            {"type", "function"},
            {"function", json{{"name", "MIXED_HANDLER_BETA"},
                    {"arguments", R"({"script":"MIXED_SCRIPT_SENTINEL"})"}}}
        }})}
    };
    CHECK(store.append_auxiliary_event(id, "main", "assistant", "message", "completed", "mixed-content-tool-call",
            mixed, mixed_id, error));
    CHECK(error.empty() && !mixed_id.empty());

    llama_storage::stream_options options;
    options.cache_root = root.u8string();
    options.maximum_logical_bytes = 32 * 1024 * 1024;
    const fs::path staging = root / "index.tmp";
    const fs::path published = root / "index.verified";
    auto writer = llama_storage::stream_writer::create(staging.u8string(), options);

    limits bounds;
    bounds.page_entries = 8;
    bounds.max_text_chunk_bytes = 4096;
    bounds.max_tokens_per_chunk = 4096;
    bounds.resident_budget_bytes = 4 * 1024 * 1024;
    bounds.disk_budget_bytes = 32 * 1024 * 1024;
    const auto built = server_archive_corpus_index::build(store, id, "main", test_scope(), 256,
            root / "builder-scratch", *writer, tokenizer(), {}, bounds);
    CHECK(built.ok && built.error.empty());
    CHECK(built.counts.scanned_sources == 4 && built.counts.indexed_sources == 4);
    CHECK(built.descriptor.source_count == 4);
    // Structured scalar values and both mixed/null-content tool-call envelopes
    // are represented by the opt-in semantic projection.
    CHECK(built.descriptor.token_count > 0);
    const auto trusted = writer->finish();
    writer->publish_as(published.u8string());
    writer.reset();

    auto reader = llama_storage::stream_reader::open(published.u8string(), trusted, options);
    CHECK(reader && reader->logical_size() == trusted.logical_bytes);
    std::shared_ptr<llama_storage::verified_reader> verified(std::move(reader));
    auto index = server_disk_suffix_index::index::open(std::move(verified), built.scope_sha256, 256,
            bounds.resident_budget_bytes, error);
    CHECK(index && error.empty());
    CHECK(index->source_count() == 4);

    expect_full_match(*index, "VISIBLE-STRUCTURED-MARKER", structured_id);
    expect_full_match(*index, "CHUNK_SPLIT_START", structured_id);
    expect_full_match(*index, "987654321", structured_id);
    expect_full_match(*index, "true", structured_id);
    expect_full_match(*index, "RUN_THIS_SCRIPT_SENTINEL", tool_id);
    expect_full_match(*index, "NULLCONTENT_HANDLER_ALPHA", tool_id);
    expect_full_match(*index, "OBJECTARGS_HANDLER_GAMMA", object_args_id);
    expect_full_match(*index, "STATUS_PARAMETER_ALPHA", object_args_id);
    expect_full_match(*index, "ID_PARAMETER_BETA", object_args_id);
    expect_full_match(*index, "NAME_PARAMETER_DELTA", object_args_id);
    expect_full_match(*index, "42424242", object_args_id);
    expect_full_match(*index, "MIXED_HANDLER_BETA", mixed_id);
    expect_full_match(*index, "MIXED_SCRIPT_SENTINEL", mixed_id);
    expect_full_match(*index, "MIXED_ASSISTANT_CONTENT_SENTINEL", mixed_id);

    // These are absent as whole semantic strings. A shorter suffix may still
    // be present in another value, so require that the complete query never
    // matches rather than requiring an empty proposal for every suffix.
    expect_no_full_match(*index, "MIXED_CALL_ID_SECRET_SENTINEL");
    expect_no_full_match(*index, "OBJECT_CALL_ID_SECRET_OMEGA");
    expect_no_full_match(*index, "OBJECT_MEDIA_SECRET");
    expect_no_full_match(*index, "OBJECT_BASE64_SECRET");
    expect_no_full_match(*index, "IGNORED_CONTENT_ID_SENTINEL");
    expect_no_full_match(*index, "MEDIA_SECRET_SENTINEL");
    expect_no_full_match(*index, "BASE64_SECRET_SENTINEL");
    expect_no_full_match(*index, "ROOT_ROLE_SECRET_SENTINEL");
}

int main() {
    try {
        test_current_projection_coverage();
        std::fprintf(stderr, "archive corpus-projection checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive corpus-projection failed: %s\n", e.what());
        return 1;
    }
}
