#include "server-archive-drafts.h"
#include "hash/hash.h"
#include "ngram-cache.h"
#include "speculative.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using server_memory_archive::json;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("check failed"); } } while (0)

static server_archive_drafts::tokenize_text_fn word_tokenizer() {
    const std::map<std::string, llama_token> ids = {
        {"alpha", 10}, {"beta", 11}, {"gamma", 12}, {"delta", 13}, {"epsilon", 14},
        {"zeta", 15}, {"eta", 16}, {"theta", 17}, {"result", 18}, {"failed", 19},
    };
    return [ids](const std::string & text, std::vector<llama_token> & tokens, std::string & error) {
        std::istringstream input(text);
        std::string word;
        while (input >> word) {
            const auto it = ids.find(word);
            if (it == ids.end()) { error = "unknown fixture token"; return false; }
            tokens.push_back(it->second);
        }
        return true;
    };
}

int main() {
    const fs::path cwd = fs::absolute(fs::current_path());
    if (cwd.root_name() != L"D:") {
        std::fputs("Archive draft fixture must run on D:\n", stderr);
        return 1;
    }
    const fs::path root = cwd / ("archive-drafts-fixture-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    bool owned = false;
    try {
        CHECK(!fs::exists(root));
        CHECK(fs::create_directory(root));
        owned = true;
        server_memory_archive::archive archive(root, 16 * 1024 * 1024, 0);
        const server_memory_archive::identity id{"draft-profile", "draft-chat", "main"};
        const json messages = json::array({
            {{"role", "user"}, {"content", "Please continue the archived result."}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "alpha beta gamma delta"}},
            {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "alpha beta gamma delta epsilon zeta"}},
            {{"role", "tool"}, {"tool_call_id", "c3"}, {"isError", true}, {"content", "alpha beta gamma delta eta"}},
            {{"role", "assistant"}, {"content", "alpha beta gamma delta theta"}},
        });
        const auto captured = archive.capture_messages(id, messages);
        CHECK(captured.error.empty());
        CHECK(captured.source_ids.size() == messages.size());

        server_archive_drafts::scope cache_scope{
            "qwen-kimi-q8", "tokenizer-sha-1", hash_sha256_hex("frozen-prefix", 13)
        };
        const std::vector<llama_token> prompt = {11, 12, 13};
        const std::vector<std::string> sources = {captured.source_ids[0], captured.source_ids[1],
                captured.source_ids[2], captured.source_ids[3], captured.source_ids[4]};
        const auto first = server_archive_drafts::lookup(
                archive, id, "main", cache_scope, sources, prompt, word_tokenizer());
        std::fprintf(stderr, "archive draft first lookup: status=%s verified_sources=%zu sequences=%zu "
                "cache_hits=%zu tokenized_bytes=%zu matched_suffix_tokens=%zu candidate_tokens=%zu\n",
                first.status.c_str(), first.verified_sources, first.verified_source_sequences.size(),
                first.cache_hits, first.tokenized_bytes, first.matched_suffix_tokens, first.candidate_tokens.size());
        CHECK(first.status == "draft_candidate_ready");
        CHECK(first.matched_suffix_tokens == 3);
        CHECK(first.source_id == captured.source_ids[2]);
        CHECK(first.candidate_tokens == std::vector<llama_token>({14, 15}));
        CHECK(first.ngram_seed_tokens == std::vector<llama_token>({11, 12, 13, 14, 15}));
        CHECK(first.verified_sources == 2);
        CHECK(first.verified_source_sequences.size() == 2);
        CHECK(first.tokenized_bytes > 0);
        CHECK(!server_archive_drafts::common_ngram_scope_key(id, "main", cache_scope).empty());

        common_ngram_cache archived_source;
        auto seed = first.ngram_seed_tokens;
        common_ngram_cache_update(archived_source, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                seed, static_cast<int>(seed.size()), false);
        std::vector<llama_token> ngram_input = {11, 12, 13};
        std::vector<llama_token> ngram_draft = {13};
        common_ngram_cache empty_context, empty_dynamic, empty_static;
        common_ngram_cache_draft(ngram_input, ngram_draft, 8, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                empty_context, empty_dynamic, empty_static, &archived_source);
        CHECK(ngram_draft == std::vector<llama_token>({13, 14, 15}));

        // The archive pool remains useful when this generation's current
        // prompt has no matching suffix. Sources stay independently bounded.
        const auto unmatched = server_archive_drafts::lookup(
                archive, id, "main", cache_scope, sources, {90, 91, 92}, word_tokenizer());
        CHECK(unmatched.status == "draft_pool_ready_no_suffix_match");
        CHECK(unmatched.candidate_tokens.empty());
        CHECK(unmatched.verified_source_sequences.size() == 2);
        CHECK(unmatched.verified_source_ids.size() == 2);

        common_params_speculative spec_params;
        spec_params.types = {COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
        common_speculative_ptr spec(common_speculative_init(spec_params, 1));
        CHECK(spec != nullptr);
        llama_tokens spec_prompt = {11, 12};
        common_speculative_begin(spec.get(), 0, spec_prompt);
        const auto scope_key_a = server_archive_drafts::common_ngram_scope_key(id, "main", cache_scope);
        CHECK(common_speculative_ngram_cache_set_archive_source(
                spec.get(), 0, scope_key_a, {11, 12, 13, 14, 15}));
        llama_tokens spec_result;
        auto & draft_params = common_speculative_get_draft_params(spec.get(), 0);
        draft_params.drafting = true;
        draft_params.n_max = 8;
        draft_params.pos0 = 3;
        draft_params.id_last = 13;
        draft_params.prompt = &spec_prompt;
        draft_params.result = &spec_result;
        common_speculative_draft(spec.get());
        CHECK(spec_result == llama_tokens({14, 15}));

        // Updating the archive cache once per source must not synthesize an
        // n-gram spanning the end of one tool result and the start of another.
        const std::vector<llama_tokens> split_sources = {
            {10, 11, 12, 13},
            {14, 15, 16, 17},
        };
        CHECK(common_speculative_ngram_cache_set_archive_sources(
                spec.get(), 0, scope_key_a, split_sources));
        llama_tokens boundary_prompt = {10, 11, 12};
        spec_result.clear();
        draft_params.drafting = true;
        draft_params.n_max = 8;
        draft_params.pos0 = 3;
        draft_params.id_last = 13;
        draft_params.prompt = &boundary_prompt;
        draft_params.result = &spec_result;
        common_speculative_draft(spec.get());
        CHECK(spec_result.empty());

        // A genuinely continuous individual source can draft the same token;
        // this proves the preceding empty result was caused by the boundary.
        CHECK(common_speculative_ngram_cache_set_archive_sources(
                spec.get(), 0, scope_key_a, {{10, 11, 12, 13, 14, 15, 16, 17}}));
        spec_result.clear();
        draft_params.drafting = true;
        draft_params.n_max = 8;
        draft_params.pos0 = 3;
        draft_params.id_last = 13;
        draft_params.prompt = &boundary_prompt;
        draft_params.result = &spec_result;
        common_speculative_draft(spec.get());
        CHECK(!spec_result.empty() && spec_result[0] == 14);

        // Setting a different archive scope replaces the per-sequence source.
        CHECK(common_speculative_ngram_cache_set_archive_source(
                spec.get(), 0, "different-scope-key", {11, 12, 13, 16}));
        spec_result.clear();
        draft_params.drafting = true;
        draft_params.n_max = 8;
        draft_params.pos0 = 3;
        draft_params.id_last = 13;
        draft_params.prompt = &spec_prompt;
        draft_params.result = &spec_result;
        common_speculative_draft(spec.get());
        CHECK(spec_result == llama_tokens({16}));

        // A new generation begin clears the external archive source.
        spec_result.clear();
        common_speculative_begin(spec.get(), 0, spec_prompt);
        draft_params.drafting = true;
        draft_params.n_max = 8;
        draft_params.pos0 = 3;
        draft_params.id_last = 13;
        draft_params.prompt = &spec_prompt;
        draft_params.result = &spec_result;
        common_speculative_draft(spec.get());
        CHECK(spec_result.empty());
        common_speculative_ngram_cache_clear_archive_source(spec.get(), 0);

        const auto cached = server_archive_drafts::lookup(
                archive, id, "main", cache_scope, sources, prompt, word_tokenizer());
        CHECK(cached.status == "draft_candidate_ready");
        CHECK(cached.cache_hits >= 2);
        CHECK(cached.tokenized_bytes == 0);
        CHECK(cached.candidate_tokens == first.candidate_tokens);

        auto changed_scope = cache_scope;
        changed_scope.model_identity = "another-model";
        CHECK(server_archive_drafts::common_ngram_scope_key(id, "main", changed_scope) !=
                server_archive_drafts::common_ngram_scope_key(id, "main", cache_scope));
        CHECK(server_archive_drafts::lookup(archive, id, "main", changed_scope, sources, prompt,
                word_tokenizer()).cache_hits == 0);

        // A cache record with the right dedupe key but a foreign conversation/
        // branch scope must not be accepted as tokenized source data.
        auto poison_scope = cache_scope;
        poison_scope.model_identity = "poison-model";
        const std::string poison_canonical = json({
                {"profile_id", id.profile_id}, {"conversation_id", id.conversation_id},
                {"branch_id", "main"}, {"model_identity", poison_scope.model_identity},
                {"tokenizer_identity", poison_scope.tokenizer_identity},
                {"frozen_prefix_sha256", poison_scope.frozen_prefix_sha256},
                {"source_id", captured.source_ids[2]},
        }).dump();
        const std::string poison_key = hash_sha256_hex(poison_canonical.data(), poison_canonical.size());
        const json wrong_scope_payload = {
            {"schema", "archive_tool_token_draft_v1"}, {"profile_id", id.profile_id},
            {"conversation_id", "foreign-chat"}, {"branch_id", "foreign-branch"},
            {"source_id", captured.source_ids[2]}, {"model_identity", poison_scope.model_identity},
            {"tokenizer_identity", poison_scope.tokenizer_identity},
            {"frozen_prefix_sha256", poison_scope.frozen_prefix_sha256},
            {"source_text_bytes", 32}, {"tokens", json::array({11, 12, 13, 14})},
        };
        std::string poison_source, poison_error;
        CHECK(archive.append_auxiliary_event(id, "main", "runtime", "archive_tool_token_draft_v1",
                "verified", poison_key, wrong_scope_payload, poison_source, poison_error));
        CHECK(!poison_source.empty());
        const auto poison_result = server_archive_drafts::lookup(archive, id, "main", poison_scope,
                {captured.source_ids[2]}, prompt, word_tokenizer());
        CHECK(poison_result.verified_source_sequences.empty());
        CHECK(poison_result.candidate_tokens.empty());
        CHECK(poison_result.status == "no_usable_verified_tool_outputs");

        // A small source quota rejects before tokenization and leaves the archive
        // output unavailable as a draft; no partial token sequence is cached.
        server_archive_drafts::limits small;
        small.max_source_text_bytes = 8;
        const auto rejected = server_archive_drafts::lookup(archive, id, "main", cache_scope,
                {captured.source_ids[2]}, prompt, word_tokenizer(), small);
        CHECK(rejected.status == "no_usable_verified_tool_outputs");
        CHECK(rejected.candidate_tokens.empty());

        // Bounded archive reads reject a large raw record before assigning to
        // the caller's sentinel object.
        const server_memory_archive::identity large_id{"draft-profile", "large-chat", "main"};
        const json large_tool = {{"role", "tool"}, {"tool_call_id", "large"},
                {"content", std::string(256 * 1024, 'x')}};
        const auto large_capture = archive.capture_messages(large_id, json::array({large_tool}));
        CHECK(large_capture.error.empty() && large_capture.source_ids.size() == 1);
        json sentinel = {{"preserved", "on bounded read failure"}};
        const json sentinel_before = sentinel;
        std::string read_error;
        CHECK(!archive.get_json_bounded(large_id, "main", large_capture.source_ids[0], 64 * 1024,
                sentinel, read_error));
        CHECK(!read_error.empty());
        CHECK(sentinel == sentinel_before);

        // A full source-end match must not hide a shorter valid repeated
        // suffix. The archived original remains exact; only proposals change.
        const server_memory_archive::identity repeat_id{"draft-profile", "repeated-chat", "main"};
        const auto repeated = archive.capture_messages(repeat_id, json::array({
                {{"role", "tool"}, {"tool_call_id", "repeat"}, {"content", "alpha alpha"}}}));
        CHECK(repeated.error.empty() && repeated.source_ids.size() == 1);
        server_archive_drafts::limits repeated_bounds;
        repeated_bounds.min_suffix_match_tokens = 1;
        const auto repeated_result = server_archive_drafts::lookup(archive, repeat_id, "main", cache_scope,
                repeated.source_ids, {10, 10}, word_tokenizer(), repeated_bounds);
        CHECK(repeated_result.status == "draft_candidate_ready");
        CHECK(repeated_result.matched_suffix_tokens == 1);
        CHECK(repeated_result.candidate_tokens == llama_tokens({10}));

        std::printf("archive draft source checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "archive draft test: %s\n", e.what());
        if (owned) { std::error_code ignored; fs::remove_all(root, ignored); }
        return 1;
    }
}
