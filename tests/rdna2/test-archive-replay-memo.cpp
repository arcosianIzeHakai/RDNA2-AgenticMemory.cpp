#include "../../tools/server/server-replay-memo.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using namespace server_memory_archive;
using namespace server_replay_memo;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); throw std::runtime_error(#x); } } while (0)

static fs::path test_root() {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.archive-replay-memo") /
        ("case-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

static common_speculative_replay_scope make_scope(archive & db, const identity & id,
        const std::string & request, uint64_t epoch = 1) {
    common_params_sampling sampling;
    common_speculative_replay_scope s;
    std::string error;
    const llama_tokens prefix{11, 12, 13, 14};
    CHECK(server_replay_memo::make_scope(db,id,request,epoch,std::string(64,'1'),std::string(64,'2'),
            256,17,prefix,{},sampling,s,error));
    CHECK(error.empty());
    return s;
}

static std::string append_source(archive & db, const identity & id, const char * role,
        const char * kind, const char * status, const char * text) {
    std::string source_id, error;
    CHECK(db.append_event(id, id.branch_id, role, kind, status,
            json{{"role", role}, {"content", text}}, source_id, error));
    CHECK(error.empty() && !source_id.empty());
    return source_id;
}

static limits admitted() { return {1024 * 1024}; }

static void test_restart_and_explicit_previous_branch_completion() {
    const fs::path root = test_root();
    fs::create_directories(root);
    const identity origin{"replay-profile", "replay-chat", "generation-1", false};
    archive db(root / "archive", 64 * 1024 * 1024, 0);
    const std::string source_id = append_source(db, origin, "assistant", "assistant_output", "unknown", "ordinary final answer");
    const auto source_scope = make_scope(db, origin, "request-old", 1);
    branch_view view;
    std::string error;
    CHECK(db.snapshot_current_branch(origin, origin.branch_id, {source_id}, view, error));
    capture_result forked;
    CHECK(db.fork_branch_view(origin, view, "replay-memo-edit", "choice-a", forked, error));
    identity edited = origin;
    edited.branch_id = forked.branch_id;

    const llama_tokens proposal{1, 2, 3, 4, 5, 6};
    result saved;
    CHECK(capture_status::stored == capture(db, origin, common_speculative_replay_kind::completion_replay,
            source_scope, source_id, proposal, admitted(), saved, error));
    CHECK(error.empty() && saved.token_count == proposal.size() && saved.origin_source_id == source_id);
    CHECK(saved.origin_payload_sha256.size() == 64 && !saved.memo_source_id.empty());

    std::string edit_id;
    CHECK(db.append_event(edited, edited.branch_id, "user", "message", "success",
            json{{"role", "user"}, {"content", "an edit"}}, edit_id, error));
    CHECK(error.empty());
    auto current_scope = make_scope(db, edited, "request-new", 2);
    current_scope.transcript_revision = 18;
    current_scope.prefix_position = 99;
    current_scope.prefix_sha256 = std::string(64, 'a');
    current_scope.relevant_state_sha256 = std::string(64, 'b');

    // A fresh archive object simulates process restart. The trusted native
    // caller explicitly selects generation-1 as the source for its edited fork.
    archive reopened(root / "archive", 64 * 1024 * 1024, 0);
    common_speculative_replay_cache cache(4, 64);
    result restored;
    CHECK(restore_status::restored == restore(reopened, edited, origin,
            common_speculative_replay_kind::completion_replay, current_scope,
            admitted(), cache, restored, error));
    CHECK(error.empty() && restored.origin_source_id == source_id && restored.token_count == proposal.size());
    CHECK(restored.bound_scope.branch_id == edited.branch_id);
    CHECK(restored.bound_scope.transcript_revision == current_scope.transcript_revision);
    CHECK(restored.bound_scope.prefix_position == current_scope.prefix_position);
    CHECK(restored.bound_scope.prefix_sha256 == current_scope.prefix_sha256);
    CHECK(restored.bound_scope.request_id == current_scope.request_id);
    CHECK(restored.bound_scope.relevant_state_sha256 == source_scope.relevant_state_sha256);
    llama_tokens taken;
    common_speculative_replay_origin provenance;
    CHECK(cache.take(restored.bound_scope, 8, taken, provenance));
    CHECK(taken == proposal && provenance.source_id == source_id);
    CHECK(provenance.source_payload_sha256 == saved.origin_payload_sha256);

    // Same prior generation cannot be selected across conversations.
    identity wrong_chat = edited;
    wrong_chat.conversation_id = "other-chat";
    auto wrong_scope = current_scope;
    wrong_scope.conversation_id = wrong_chat.conversation_id;
    common_speculative_replay_cache wrong_cache(2, 16);
    CHECK(restore_status::invalid_memo == restore(reopened, wrong_chat, origin,
            common_speculative_replay_kind::completion_replay, wrong_scope,
            admitted(), wrong_cache, restored, error));
    CHECK(wrong_cache.entry_count() == 0);
}

static void test_decision_semantic_state_and_nonfinal_rejection() {
    const fs::path root = test_root();
    fs::create_directories(root);
    const identity id{"decision-profile", "decision-chat", "main", false};
    archive db(root / "archive", 64 * 1024 * 1024, 0);
    const std::string source_id = append_source(db, id, "assistant", "assistant_output", "completed", "final tool-call decision");
    const auto source_scope = make_scope(db, id, "request-a", 3);
    const llama_tokens proposal{8, 9, 10};
    result saved;
    std::string error;
    CHECK(capture_status::stored == capture(db, id, common_speculative_replay_kind::decision_memo,
            source_scope, source_id, proposal, admitted(), saved, error));

    // Native capture stores the complete configured output proposal; n_max=8
    // is a later per-batch draft limit, not a source-vector cap.
    llama_tokens full_completion;
    full_completion.reserve(32768);
    for (size_t i = 0; i < 32768; ++i) full_completion.push_back(llama_token(1 + (i % 200)));
    size_t required = 0;
    CHECK(workspace_required(source_scope, full_completion.size(), required));
    result full_saved;
    CHECK(capture_status::stored == capture(db, id, common_speculative_replay_kind::completion_replay,
            source_scope, source_id, full_completion, limits{required}, full_saved, error));
    CHECK(full_saved.token_count == full_completion.size() && error.empty());
    result underfunded;
    CHECK(capture_status::skipped == capture(db, id, common_speculative_replay_kind::completion_replay,
            source_scope, source_id, full_completion, limits{required - 1}, underfunded, error));
    CHECK(underfunded.memo_source_id.empty());

    auto exact = source_scope;
    exact.request_id = "request-b";
    exact.request_epoch = 9;
    exact.transcript_revision += 4;
    exact.prefix_position += 12;
    exact.prefix_sha256 = std::string(64, 'a');
    exact.sampler_state_sha256 = std::string(64, 'b');
    exact.grammar_state_sha256 = std::string(64, 'c');
    common_speculative_replay_cache cache(4, 32);
    result restored;
    CHECK(restore_status::restored == restore(db, id, id,
            common_speculative_replay_kind::decision_memo, exact,
            admitted(), cache, restored, error));
    llama_tokens taken;
    common_speculative_replay_origin provenance;
    CHECK(restored.bound_scope.request_id == exact.request_id);
    CHECK(cache.take(restored.bound_scope, 4, taken, provenance) && taken == proposal);

    auto changed = exact;
    changed.sampler_sha256 = std::string(64, 'd');
    common_speculative_replay_cache changed_cache(4, 32);
    CHECK(restore_status::miss == restore(db, id, id,
            common_speculative_replay_kind::decision_memo, changed,
            admitted(), changed_cache, restored, error));
    CHECK(changed_cache.entry_count() == 0);

    limits tiny{1};
    CHECK(capture_status::skipped == capture(db, id, common_speculative_replay_kind::completion_replay,
            source_scope, source_id, proposal, tiny, restored, error));
    CHECK(restored.memo_source_id.empty());
    CHECK(restore_status::skipped == restore(db, id, id,
            common_speculative_replay_kind::completion_replay, source_scope,
            tiny, changed_cache, restored, error));

    const std::string partial_id = append_source(db, id, "assistant", "assistant_output", "partial", "partial text");
    const std::string stopped_id = append_source(db, id, "assistant", "runtime_model_output_v1", "stopped", "stopped text");
    const std::string tool_id = append_source(db, id, "tool", "message", "success", "tool result");
    const llama_tokens valid{1, 2, 3};
    CHECK(capture_status::skipped == capture(db, id, common_speculative_replay_kind::completion_replay,
            source_scope, partial_id, valid, admitted(), restored, error));
    CHECK(capture_status::skipped == capture(db, id, common_speculative_replay_kind::completion_replay,
            source_scope, stopped_id, valid, admitted(), restored, error));
    CHECK(capture_status::skipped == capture(db, id, common_speculative_replay_kind::completion_replay,
            source_scope, tool_id, valid, admitted(), restored, error));
    const llama_tokens bad_tokens{1, 256};
    CHECK(capture_status::invalid_input == capture(db, id, common_speculative_replay_kind::completion_replay,
            source_scope, source_id, bad_tokens, admitted(), restored, error));
}

int main() {
    try {
        test_restart_and_explicit_previous_branch_completion();
        test_decision_semantic_state_and_nonfinal_rejection();
        std::fprintf(stderr, "PASS archive replay memo checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL archive replay memo: %s\n", e.what());
        return 1;
    }
}
