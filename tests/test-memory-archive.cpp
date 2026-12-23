#include "server-memory-archive.h"
#include "../tools/server/server-context-budget.h"

#include "hash/hash.h"
#include "sqlite3.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using server_memory_archive::json;

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

static fs::path blob_for_source(const fs::path & root, const std::string & source_id) {
    for (const auto & entry : fs::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file() || entry.path().filename() != "archive.sqlite") continue;
        sqlite3 * db = nullptr;
        if (sqlite3_open_v2(entry.path().string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
            if (db) sqlite3_close(db);
            continue;
        }
        sqlite3_stmt * query = nullptr;
        const bool prepared = sqlite3_prepare_v2(db,
                "SELECT b.relative_path FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 WHERE e.source_id=?1",
                -1, &query, nullptr) == SQLITE_OK;
        if (prepared) {
            sqlite3_bind_text(query, 1, source_id.data(), static_cast<int>(source_id.size()), SQLITE_TRANSIENT);
            if (sqlite3_step(query) == SQLITE_ROW) {
                const auto * value = sqlite3_column_text(query, 0);
                if (value) {
                    const auto path = entry.path().parent_path() / fs::u8path(reinterpret_cast<const char *>(value));
                    sqlite3_finalize(query);
                    sqlite3_close(db);
                    return path;
                }
            }
        }
        if (query) sqlite3_finalize(query);
        sqlite3_close(db);
    }
    return {};
}

static bool has_column(sqlite3 * db, const char * table, const char * wanted) {
    const std::string sql = std::string("PRAGMA table_info(") + table + ")";
    sqlite3_stmt * stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) return false;
    bool found = false;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        const auto * name = sqlite3_column_text(stmt, 1);
        if (name && std::string(reinterpret_cast<const char *>(name)) == wanted) { found = true; break; }
    }
    sqlite3_finalize(stmt);
    return found;
}

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::current_path() / ("memory-archive-test-" + std::to_string(nonce));
    const server_memory_archive::identity chat_a {"profile-a", "chat-a", "main"};
    const server_memory_archive::identity chat_b {"profile-a", "chat-b", "main"};
    std::string original_source;
    std::string assistant_source;
    std::string edited_branch;
    std::string worker_attempt_source;
    std::string branch_attempt_source;

    try {
        {
            const json content = json::array({
                {{"type", "text"}, {"text", "Record VR9-209681"}},
                {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AAAA"}}}},
                {{"type", "input_audio"}, {"input_audio", {{"data", "AAAA"}}}, {"text", "ignored"}},
                {{"type", "input_text"}, {"text", "Then search for image_url examples."}},
            });
            require(server_memory_archive::extract_message_query_text(content, 256) ==
                    "Record VR9-209681\nThen search for image_url examples.\n",
                    "retrieval query included media transport fields or omitted user text");
            require(server_memory_archive::extract_message_query_text(content, 8) == "Record V",
                    "retrieval query text exceeded its byte budget");
            require(server_memory_archive::extract_message_query_text(json("plain query"), 128) == "plain query\n",
                    "plain user retrieval query changed");
        }
        using server_context_budget::compaction_trigger;
        require(server_context_budget::requested_output_tokens(json{{"max_tokens",512}},32768)==512,
                "compaction ignored OpenAI max_tokens");
        require(server_context_budget::requested_output_tokens(json{{"max_completion_tokens",256},{"max_tokens",512}},32768)==256,
                "completion alias precedence differs from generation schema");
        require(server_context_budget::requested_output_tokens(json{{"n_predict",128},{"max_completion_tokens",256}},32768)==128,
                "explicit n_predict did not override aliases");
        require(server_context_budget::requested_output_tokens(json::object(),32768)==32768,
                "default completion budget changed");
        require(server_context_budget::trigger_for_prompt(67232, 100000, 32768) == compaction_trigger::none,
                "output-reserve compaction fired at the exact remaining-token allowance");
        require(server_context_budget::trigger_for_prompt(67233, 100000, 32768) == compaction_trigger::output_reserve,
                "compaction did not fire when remaining tokens fell below 32768");
        require(server_context_budget::trigger_for_prompt(424999, 500000, 32768) == compaction_trigger::none,
                "85% context compaction fired below its boundary");
        require(server_context_budget::trigger_for_prompt(425000, 500000, 32768) == compaction_trigger::context_85_percent,
                "85% context compaction did not fire at its boundary");
        require(server_context_budget::trigger_for_prompt(67233, 100000, 1024) == compaction_trigger::output_reserve,
                "a smaller request output value incorrectly reduced the fixed 32768-token reserve");
        require(server_context_budget::trigger_for_prompt(100001, 100000, 32768) == compaction_trigger::context_overflow,
                "an oversized initial prompt was not classified as context overflow");

        {
            const auto short_projection = server_memory_archive::make_prompt_projection(
                    "evt-short", "Task summary.", "Retrieved evidence: FACT-1042.", 8 * 1024);
            require(short_projection.find("evt-short") != std::string::npos, "short projection omitted its source ID");
            require(short_projection.find("Task summary.") != std::string::npos, "short projection changed the task text");
            require(short_projection.find("Task summary.", short_projection.find("Task summary.") + 1) == std::string::npos,
                    "short projection duplicated task text");
            require(short_projection.find("FACT-1042") != std::string::npos, "short projection omitted retrieved evidence");

            const auto long_projection = server_memory_archive::make_prompt_projection(
                    "evt-long", "AB\xf0\x9f\x99\x82" "CDEFGH", "Evidence: EXACT-TAIL-771.", 3);
            require(long_projection.find("evt-long") != std::string::npos, "long projection omitted its source ID");
            require(long_projection.find("AB\xf0\x9f\x99\x82") != std::string::npos,
                    "long projection split a UTF-8 character at the opening edge");
            require(long_projection.find("FGH") != std::string::npos, "long projection omitted its closing task text");
            require(long_projection.find("CDE") == std::string::npos, "long projection retained the omitted middle text");
            require(long_projection.find("EXACT-TAIL-771") != std::string::npos, "long projection omitted source-linked evidence");

            const std::string chunk_source = "alpha line\n" "beta \xf0\x9f\x99\x82 paragraph\n" "omega tail";
            const auto chunks = server_memory_archive::split_text_chunks(chunk_source, 9);
            require(chunks.size() > 1, "long document was not split into bounded chunks");
            std::string rebuilt;
            uint64_t expected_offset = 0;
            for (const auto & chunk : chunks) {
                require(chunk.byte_offset == expected_offset, "document chunks have a byte-range gap or overlap");
                rebuilt += chunk.text;
                expected_offset += chunk.text.size();
            }
            require(rebuilt == chunk_source && expected_offset == chunk_source.size(),
                    "document chunks did not preserve the complete source in order");

            const std::string fields_query = "Extract the exact document_id, amount, caveat, and source_path for DOC-A and DOC-B.";
            const std::string fields_source =
                    "Document marker: DOC-A. Record ID ORBIT-A-901.\n"
                    "Amount: 18473.62\n"
                    "Caveat: excludes pending orders\n"
                    "Source path: D:\\archive\\2026\\finance\\a.csv\n"
                    "Document marker: DOC-B. Record ID ORBIT-B-225.\n"
                    "Amount: 3090.17\n"
                    "Caveat: only rows marked verified\n"
                    "Source path: D:\\archive\\2026\\finance\\b.csv\n";
            const auto exact_fields = server_memory_archive::extract_requested_labeled_fields(fields_query, fields_source, 4096);
            for (const auto * expected : {"DOC-A", "ORBIT-A-901", "18473.62", "excludes pending orders",
                    "D:\\archive\\2026\\finance\\a.csv", "DOC-B", "ORBIT-B-225", "3090.17",
                    "only rows marked verified", "D:\\archive\\2026\\finance\\b.csv"}) {
                require(exact_fields.find(expected) != std::string::npos,
                        "requested labeled field extraction omitted exact source evidence");
            }
        }
        {
            const std::map<std::string, std::string> headers = {{"X-Conversation-Id", "chat-stable::qwen-q8"}};
            const json request = {{"metadata", {{"conversation_id", "chat-stable"}, {"provider_profile_id", "provider-a"}}}};
            const auto identity = server_memory_archive::archive::identity_from_request(headers, request);
            require(identity.conversation_id == "chat-stable", "model-scoped stream ID replaced the stable chat identity");
            require(identity.profile_id == "provider-a", "provider profile identity was not preserved");
            const auto body_identity = server_memory_archive::archive::identity_from_request({}, {
                {"profile_id", "generic-provider"}, {"conversation_id", "generic-chat"}, {"branch_id", "generic-branch"}
            });
            require(body_identity.profile_id == "generic-provider" && body_identity.conversation_id == "generic-chat" &&
                    body_identity.branch_id == "generic-branch", "generic OpenAI metadata identity fields were not accepted");
            const auto anonymous = server_memory_archive::archive::identity_from_request({}, {
                {"messages", json::array({{{"role", "user"}, {"content", "same first prompt"}}})}
            });
            require(anonymous && anonymous.transcript_scoped &&
                    anonymous.conversation_id == "anonymous-transcript-lineage-v1",
                    "an identityless OpenAI chat did not receive a transcript-lineage identity");
            const std::map<std::string, std::string> stable_header = {
                {"X-Conversation-Id", "chat-stable::qwen-q8"},
                {"X-Llama-Profile-Id", "msty-local"},
                {"X-Llama-Conversation-Id", "chat-stable"},
                {"X-Llama-Branch-Id", "split-17"},
            };
            const auto header_identity = server_memory_archive::archive::identity_from_request(stable_header, {});
            require(header_identity.profile_id == "msty-local" && header_identity.conversation_id == "chat-stable" &&
                    header_identity.branch_id == "split-17", "explicit Msty profile/chat/split headers were not preserved");

            const auto saved_identity = server_memory_archive::archive::identity_from_request({}, {
                {"_llama_memory_archive", {{"profile_id", "provider-b"}, {"conversation_id", "chat-b"}, {"branch_id", "branch-active"}}}
            });
            require(saved_identity.profile_id == "provider-b" && saved_identity.conversation_id == "chat-b" &&
                    saved_identity.branch_id == "branch-active", "saved archive identity was not accepted for exact retrieval");
        }
        {
            server_memory_archive::archive archive(root, 32 * 1024 * 1024, 0);
            {
                const server_memory_archive::identity anonymous_chat {
                    "anonymous-profile", "anonymous-transcript-lineage-v1", "main", true
                };
                const json opening = json::array({
                    {{"role", "system"}, {"content", "Shared system prefix"}},
                    {{"role", "user"}, {"content", "Shared opening prompt"}},
                });
                const auto first = archive.capture_messages(anonymous_chat, opening);
                require(first.enabled && first.error.empty() && first.branch_id == "main" && first.source_ids.size() == 2,
                        "identityless first transcript was not captured");
                std::string error;
                std::string first_answer;
                require(archive.append_event(anonymous_chat, first.branch_id, "assistant", "assistant_output", "unknown",
                        {{"role", "assistant"}, {"content", "PRIVATE_ANSWER_FROM_CHAT_A"}}, first_answer, error),
                        "identityless first answer was not archived");

                // A new chat containing only the same opening transcript must
                // fork at that exact prefix and must not inherit later answer
                // or auxiliary records from the older branch.
                const auto second = archive.capture_messages(anonymous_chat, opening);
                require(second.enabled && second.error.empty() && second.is_prefix_only &&
                        second.branch_id != first.branch_id && second.source_ids.size() == opening.size(),
                        "ambiguous identityless shorter prefix did not fork safely");
                error.clear();
                const auto leaked = archive.search(anonymous_chat, second.branch_id,
                        "PRIVATE_ANSWER_FROM_CHAT_A", {}, 8, error);
                require(error.empty() && leaked.empty(), "identityless prefix branch exposed a later answer from another chat");
                json payload;
                error.clear();
                require(!archive.get_json(anonymous_chat, second.branch_id, first_answer, payload, error),
                        "identityless source lookup crossed a branch boundary");

                std::string second_answer;
                error.clear();
                require(archive.append_event(anonymous_chat, second.branch_id, "assistant", "assistant_output", "unknown",
                        {{"role", "assistant"}, {"content", "PRIVATE_ANSWER_FROM_CHAT_B"}}, second_answer, error),
                        "identityless second answer was not archived");
                json continuation = opening;
                continuation.push_back({{"role", "assistant"}, {"content", "PRIVATE_ANSWER_FROM_CHAT_B"}});
                continuation.push_back({{"role", "user"}, {"content", "Continue chat B"}});
                const auto continued = archive.capture_messages(anonymous_chat, continuation);
                require(continued.enabled && continued.error.empty() && continued.branch_id == second.branch_id,
                        "identityless exact transcript continuation did not return to its branch");
                error.clear();
                const auto chat_a_only = archive.search(anonymous_chat, continued.branch_id,
                        "PRIVATE_ANSWER_FROM_CHAT_A", {}, 8, error);
                require(error.empty() && chat_a_only.empty(), "identityless continuation retrieved another branch's answer");
                error.clear();
                const auto chat_b_only = archive.search(anonymous_chat, continued.branch_id,
                        "PRIVATE_ANSWER_FROM_CHAT_B", {}, 8, error);
                require(error.empty() && !chat_b_only.empty(), "identityless continuation lost its own exact transcript history");

                // Cross-model template isolation on an anonymous transcript lineage:
                // isolating onto a new root branch must keep the raw transcript, drop
                // auxiliary records (e.g. another model's pinned manifest), be idempotent,
                // and refuse non-anonymous identities or mismatched transcripts.
                const std::string model_a_manifest_key = "chat-prefix-manifest-v4:model-a";
                std::string manifest_id;
                error.clear();
                require(archive.append_auxiliary_event(anonymous_chat, first.branch_id, "runtime",
                        "chat_prefix_manifest_v4", "pinned", model_a_manifest_key,
                        {{"schema", 4}, {"model", "model-a"}}, manifest_id, error),
                        "model-a pinned manifest was not archived");
                const std::string isolated_branch = "anon-tpl-0123456789abcdef01234567";
                const auto iso_first = archive.capture_messages_on_isolated_branch(
                        anonymous_chat, first.branch_id, isolated_branch, opening);
                require(iso_first.enabled && iso_first.error.empty() && iso_first.branch_id == isolated_branch &&
                        iso_first.source_ids == first.source_ids,
                        "anonymous template isolation failed to copy raw transcript prefix");
                json leaked_manifest;
                std::string leaked_manifest_id;
                error.clear();
                require(!archive.get_latest_auxiliary_event(anonymous_chat, isolated_branch,
                        "chat_prefix_manifest_v4", leaked_manifest, leaked_manifest_id, error) && error.empty(),
                        "anonymous template isolation leaked another model's pinned manifest");
                error.clear();
                const auto iso_leaked_answer = archive.search(anonymous_chat, isolated_branch,
                        "PRIVATE_ANSWER_FROM_CHAT_A", {}, 8, error);
                require(error.empty() && iso_leaked_answer.empty(),
                        "anonymous template isolation leaked a later answer from the source branch");
                const auto iso_repeat = archive.capture_messages_on_isolated_branch(
                        anonymous_chat, first.branch_id, isolated_branch, opening);
                require(iso_repeat.enabled && iso_repeat.error.empty() && iso_repeat.branch_id == isolated_branch &&
                        iso_repeat.source_ids == first.source_ids,
                        "anonymous template isolation was not idempotent on repeat");
                json still_model_a;
                std::string still_model_a_id;
                error.clear();
                require(archive.get_latest_auxiliary_event(anonymous_chat, first.branch_id,
                        "chat_prefix_manifest_v4", still_model_a, still_model_a_id, error) &&
                        still_model_a.value("model", std::string()) == "model-a",
                        "anonymous template isolation altered the original branch manifest");
                const server_memory_archive::identity explicit_chat {
                    "anonymous-profile", "explicit-chat-no-iso", "main", false
                };
                const auto explicit_iso = archive.capture_messages_on_isolated_branch(
                        explicit_chat, "main", isolated_branch, opening);
                require(!explicit_iso.enabled && !explicit_iso.error.empty(),
                        "isolated branch capture must reject non-anonymous conversations");
                const json mismatched = json::array({
                    {{"role", "system"}, {"content", "Shared system prefix"}},
                    {{"role", "user"}, {"content", "DIFFERENT prompt"}},
                });
                const auto bad_iso = archive.capture_messages_on_isolated_branch(
                        anonymous_chat, first.branch_id, isolated_branch, mismatched);
                require(!bad_iso.enabled && !bad_iso.error.empty(),
                        "isolated branch capture must reject mismatched transcript on existing target");
            }
            const server_memory_archive::identity edit_boundary_chat {"profile-a", "chat-edit-boundary", "main"};
            const json original_edit = json::array({
                {{"role", "system"}, {"content", "Stable setup prefix"}},
                {{"role", "user"}, {"content", "ROOT_OLD_IDENTIFIER=ALPHA-1193"}},
            });
            const auto original_edit_capture = archive.capture_messages(edit_boundary_chat, original_edit);
            require(original_edit_capture.enabled && original_edit_capture.error.empty() && original_edit_capture.branch_id == "main",
                    "edit-boundary baseline capture failed");
            std::string old_state_source, edit_boundary_error;
            require(archive.append_auxiliary_event(edit_boundary_chat, "main", "memory", "working_state", "derived",
                    "old-branch-state", {{"state", "ROOT_OLD_IDENTIFIER=ALPHA-1193"}}, old_state_source, edit_boundary_error) &&
                    edit_boundary_error.empty(), "edit-boundary prior state could not be archived");
            const json edited_prompt = json::array({
                {{"role", "system"}, {"content", "Stable setup prefix"}},
                {{"role", "user"}, {"content", "ROOT_EDIT_IDENTIFIER=BETA-7751"}},
            });
            const auto edited_capture = archive.capture_messages(edit_boundary_chat, edited_prompt);
            require(edited_capture.enabled && edited_capture.error.empty() && edited_capture.branch_id != "main",
                    "edited transcript did not fork from the original branch");
            const auto old_branch_fact = archive.search(edit_boundary_chat, "main", "ROOT_OLD_IDENTIFIER", {}, 8, edit_boundary_error);
            require(edit_boundary_error.empty() && !old_branch_fact.empty(), "original branch lost its archived source");
            edit_boundary_error.clear();
            const auto leaked_edit_fact = archive.search(edit_boundary_chat, edited_capture.branch_id, "ROOT_OLD_IDENTIFIER", {}, 8, edit_boundary_error);
            require(edit_boundary_error.empty() && leaked_edit_fact.empty(), "edited branch inherited the replaced message or its derived state");
            edit_boundary_error.clear();
            const auto new_branch_fact = archive.search(edit_boundary_chat, edited_capture.branch_id, "ROOT_EDIT_IDENTIFIER", {}, 8, edit_boundary_error);
            require(edit_boundary_error.empty() && !new_branch_fact.empty(), "edited branch did not retain its new source");

            const json messages = json::array({
                {{"role", "user"}, {"content", "The invoice reference is INV-8712 and the caveat is net of tax."}},
                {{"role", "assistant"}, {"content", "I will verify the invoice before calculating."}},
            });
            const auto captured = archive.capture_messages(chat_a, messages);
            require(captured.enabled && captured.error.empty(), "initial conversation capture failed");
            require(captured.branch_id == "main" && captured.source_ids.size() == 2, "initial source mapping is incomplete");
            original_source = captured.source_ids.front();

            std::string error;
            const auto hits = archive.search(chat_a, captured.branch_id, "INV-8712 net tax", {}, 8, error);
            if (!error.empty()) throw std::runtime_error("archive search error: " + error);
            require(!hits.empty(), "archive search did not find the planted evidence");
            json payload;
            require(archive.get_json(chat_a, captured.branch_id, original_source, payload, error), "exact source retrieval failed");
            require(payload.at("content").get<std::string>().find("INV-8712") != std::string::npos, "exact source payload changed");
            const auto citation_receipt=archive.verify_citations(chat_a,captured.branch_id,
                    {original_source,original_source,"evt-"+std::string(64,'0'),"evt-INVALID"});
            require(citation_receipt.at("complete")==true && citation_receipt.at("citation_count")==3 &&
                    citation_receipt.at("verified_count")==1 && citation_receipt.at("unverified_count")==2,
                    "citation verifier did not deduplicate and account for every input ID");
            require(citation_receipt.at("citations")[0].at("status")=="verified" &&
                    citation_receipt.at("citations")[0].at("sha256").get<std::string>().size()==64 &&
                    !citation_receipt.at("citations")[0].contains("content"),
                    "citation verifier receipt omitted verified hash or exposed source content");
            require(citation_receipt.at("citations")[1].at("reason")=="not_found_or_out_of_scope" &&
                    citation_receipt.at("citations")[2].at("reason")=="invalid_source_id",
                    "citation verifier did not classify missing and malformed source IDs");
            const auto cross_profile_receipt=archive.verify_citations(chat_b,captured.branch_id,{original_source});
            require(cross_profile_receipt.at("verified_count")==0 &&
                    cross_profile_receipt.at("citations")[0].at("reason")=="not_found_or_out_of_scope",
                    "citation verifier accepted a source outside the requested conversation");
            const server_memory_archive::identity other_profile_chat {"profile-other","chat-other","main"};
            const auto other_profile_receipt=archive.verify_citations(other_profile_chat,captured.branch_id,{original_source});
            require(other_profile_receipt.at("verified_count")==0 &&
                    other_profile_receipt.at("citations")[0].at("reason")=="not_found_or_out_of_scope",
                    "citation verifier accepted a source outside the requested profile");
            const auto wrong_branch_receipt=archive.verify_citations(chat_a,"branch-not-present",{original_source});
            require(wrong_branch_receipt.at("verified_count")==0 &&
                    wrong_branch_receipt.at("citations")[0].at("reason")=="not_found_or_out_of_scope",
                    "citation verifier accepted a source outside the requested branch");

            const json worker_attempt={
                {"schema","document_worker_attempt_v1"},{"phase","summarize"},
                {"input_tokens",1200},{"output_tokens",96},{"latency_ms",4312},
                {"raw_response","Evidence result preserves exact source marker DOC-ATTEMPT-7182."},
                {"reasoning","The source says the caveat remains provisional."}
            };
            error.clear();
            require(archive.append_auxiliary_event(chat_a,captured.branch_id,"runtime","document_worker_attempt_v1","completed",
                    "doc-attempt-v1",worker_attempt,worker_attempt_source,error) && error.empty(),
                    "synthetic document worker attempt could not be archived");
            json worker_attempt_read;
            std::string worker_attempt_id,worker_attempt_error;
            require(archive.get_auxiliary_event(chat_a,captured.branch_id,"document_worker_attempt_v1","doc-attempt-v1",
                    worker_attempt_read,worker_attempt_id,worker_attempt_error) && worker_attempt_id==worker_attempt_source &&
                    worker_attempt_read.at("raw_response")==worker_attempt.at("raw_response") &&
                    worker_attempt_read.at("reasoning")==worker_attempt.at("reasoning"),
                    "document worker attempt did not preserve raw response and reasoning");
            const auto auxiliary_citation_receipt=archive.verify_citations(chat_a,captured.branch_id,{worker_attempt_source});
            require(auxiliary_citation_receipt.at("verified_count")==1 &&
                    auxiliary_citation_receipt.at("citations")[0].at("source_id")==worker_attempt_source,
                    "citation verifier did not validate an auxiliary source ID");

            const server_memory_archive::identity range_chat {"profile-a", "chat-ranges", "main"};
            const json range_message = {{"role", "user"}, {"content", std::string("A") + "\xf0\x9f\x99\x82" + "BCDE"}};
            const std::string ranged_text = server_memory_archive::extract_text(range_message.at("content"));
            const auto range_capture = archive.capture_messages(range_chat, json::array({range_message}));
            require(range_capture.enabled && range_capture.error.empty() && range_capture.source_ids.size() == 1,
                    "range source capture failed");
            std::string rebuilt;
            uint64_t range_offset = 0;
            for (size_t i = 0; i < 16; ++i) {
                server_memory_archive::text_range range;
                error.clear();
                require(archive.get_text_range(range_chat, range_capture.branch_id, range_capture.source_ids.front(),
                        range_offset, 2, range, error), "UTF-8 text range retrieval failed");
                require(error.empty() && range.byte_offset == range_offset, "text range offset was not exact");
                require(!range.text.empty() || range.next_offset == range.total_bytes, "text range made no progress");
                rebuilt += range.text;
                if (range.next_offset == range.total_bytes) break;
                require(range.next_offset > range_offset, "text range continuation did not advance");
                range_offset = range.next_offset;
            }
            require(rebuilt == ranged_text, "UTF-8 text ranges did not reconstruct the original source exactly");

            const server_memory_archive::identity long_chat {"profile-a", "chat-long", "main"};
            const std::string long_text = "document-start " + std::string(2 * 1024 * 1024, 'x') + " UNIQUE-TAILFACT-39173 caveat remains exact.";
            const auto long_capture = archive.capture_messages(long_chat, json::array({
                {{"role", "user"}, {"content", long_text}},
            }));
            require(long_capture.enabled && long_capture.error.empty() && long_capture.source_ids.size() == 1,
                    "large source capture failed");
            error.clear();
            const auto long_hits = archive.search(long_chat, long_capture.branch_id, "TAILFACT-39173", {}, 4, error);
            require(error.empty() && !long_hits.empty(), "search did not index the end of a large source");
            require(long_hits.front().role == "user", "large active user source was not searchable by role");
            require(long_hits.front().byte_offset > 1024 * 1024, "large-source search did not report the matching byte range");
            error.clear();
            require(archive.get_json(long_chat, long_capture.branch_id, long_capture.source_ids.front(), payload, error),
                    "large source exact retrieval failed");
            require(payload.at("content").get<std::string>() == long_text, "large source was not retained exactly");

            const json chunk_note = {
                {"source_id", long_capture.source_ids.front()},
                {"byte_start", 1024 * 1024},
                {"byte_end", 1024 * 1024 + 32768},
                {"note", "Source-linked working note AUX-NOTE-883104 preserves the exact range and caveat."},
            };
            std::string note_source;
            error.clear();
            require(archive.append_auxiliary_event(long_chat, long_capture.branch_id, "memory", "document_chunk_note", "derived",
                    long_capture.source_ids.front() + ":1048576:1081344:v1", chunk_note, note_source, error),
                    "source-linked auxiliary note append failed");
            require(error.empty() && !note_source.empty(), "auxiliary note append returned an error or empty ID");
            std::string duplicate_note_source;
            error.clear();
            require(archive.append_auxiliary_event(long_chat, long_capture.branch_id, "memory", "document_chunk_note", "derived",
                    long_capture.source_ids.front() + ":1048576:1081344:v1", chunk_note, duplicate_note_source, error),
                    "idempotent auxiliary note append failed");
            require(note_source == duplicate_note_source, "auxiliary note deduplication changed its source ID");
            error.clear();
            const auto note_hits = archive.search(long_chat, long_capture.branch_id, "AUX-NOTE-883104", {}, 4, error);
            require(error.empty() && note_hits.size() == 1 && note_hits.front().source_id == note_source &&
                    note_hits.front().kind == "document_chunk_note", "source-linked note was not searchable exactly once");
            error.clear();
            require(archive.get_json(long_chat, long_capture.branch_id, note_source, payload, error),
                    "source-linked note exact retrieval failed");
            require(payload.at("source_id") == long_capture.source_ids.front() && payload.at("byte_start") == 1024 * 1024,
                    "source-linked note lost its original source/range provenance");
            const auto unchanged_transcript = archive.capture_messages(long_chat, json::array({
                {{"role", "user"}, {"content", long_text}},
            }));
            require(unchanged_transcript.enabled && unchanged_transcript.error.empty() &&
                    unchanged_transcript.branch_id == long_capture.branch_id && unchanged_transcript.source_ids.size() == 1,
                    "auxiliary note polluted or forked the canonical transcript sequence");

            const auto other = archive.capture_messages(chat_b, json::array({
                {{"role", "user"}, {"content", "Separate conversation: project code BLUE-229."}},
            }));
            require(other.enabled && other.error.empty(), "second conversation capture failed");
            error.clear();
            require(!archive.get_json(chat_b, other.branch_id, original_source, payload, error), "source ID crossed conversation boundary");

            require(archive.append_event(chat_a, captured.branch_id, "assistant", "assistant_output", "unknown",
                    {{"role", "assistant"}, {"content", "The invoice caveat is net of tax."}}, assistant_source, error),
                    "assistant result append failed");

            // A stopped stream can retry its durable archive commit after an
            // ambiguous write result. The stable operation key must make that
            // retry transcript-visible exactly once, and reject key reuse with
            // a different payload.
            const server_memory_archive::identity stopped_chat {"profile-a", "chat-stopped-output", "main"};
            const auto stopped_start = archive.capture_messages(stopped_chat, json::array({
                {{"role", "user"}, {"content", "Begin a response that may be stopped."}},
            }));
            require(stopped_start.enabled && stopped_start.error.empty() && stopped_start.source_ids.size() == 1,
                    "stopped-response baseline capture failed");
            const json stopped_partial = {
                {"role", "assistant"},
                {"content", "Partial text preserves exact marker STOPPED-FACT-90517."},
                {"reasoning_content", "Partial reasoning records caveat: provisional value."},
                {"tool_calls", json::array({{{"index", 0}, {"id", "call-stop-1"}, {"type", "function"},
                        {"function", {{"name", "read_text_file"}, {"arguments", "{\"path\":\"D:\\\\notes\\\\source.txt\"}"}}}}})},
            };
            std::string stopped_source, retry_source, stopped_error;
            require(archive.append_event_once(stopped_chat, stopped_start.branch_id, "assistant", "assistant_output", "partial",
                    "partial-assistant-output-v1:123456789", stopped_partial, stopped_source, stopped_error) &&
                    stopped_error.empty() && !stopped_source.empty(), "partial stopped output did not durably append");
            require(archive.append_event_once(stopped_chat, stopped_start.branch_id, "assistant", "assistant_output", "partial",
                    "partial-assistant-output-v1:123456789", stopped_partial, retry_source, stopped_error) &&
                    stopped_error.empty() && retry_source == stopped_source,
                    "retry of stopped output did not resolve to the original durable event");
            std::string conflict_source;
            require(!archive.append_event_once(stopped_chat, stopped_start.branch_id, "assistant", "assistant_output", "partial",
                    "partial-assistant-output-v1:123456789", {{"role", "assistant"}, {"content", "conflicting retry"}},
                    conflict_source, stopped_error) && !stopped_error.empty(),
                    "stopped-output idempotency key accepted conflicting content");
            stopped_error.clear();
            const auto stopped_hits = archive.search(stopped_chat, stopped_start.branch_id, "STOPPED FACT 90517", {}, 4, stopped_error);
            bool found_stopped_source = false;
            for (const auto & hit : stopped_hits) found_stopped_source = found_stopped_source || hit.source_id == stopped_source;
            if (!stopped_error.empty() || !found_stopped_source) {
                throw std::runtime_error("partial stopped output search mismatch: hits=" + std::to_string(stopped_hits.size()) +
                        " error=" + stopped_error);
            }
            stopped_error.clear();
            require(archive.get_json(stopped_chat, stopped_start.branch_id, stopped_source, payload, stopped_error) &&
                    payload == stopped_partial, "partial stopped output or its tool call was not preserved exactly");
            const auto stopped_transcript = archive.capture_messages(stopped_chat, json::array({
                {{"role", "user"}, {"content", "Begin a response that may be stopped."}},
                stopped_partial,
            }));
            require(stopped_transcript.enabled && stopped_transcript.error.empty() &&
                    stopped_transcript.branch_id == stopped_start.branch_id && stopped_transcript.source_ids.size() == 2 &&
                    stopped_transcript.source_ids.back() == stopped_source,
                    "archived partial output was not part of the canonical transcript branch");

            // Normal follow-up turn omitting reasoning_content stays on the active branch
            const server_memory_archive::identity echo_chat {"profile-a", "chat-echo-match", "main"};
            const json echo_turn1 = json::array({
                {{"role", "user"}, {"content", "Explain step one with full reasoning."}},
            });
            const auto echo_c1 = archive.capture_messages(echo_chat, echo_turn1);
            require(echo_c1.enabled && echo_c1.error.empty() && echo_c1.branch_id == "main", "echo baseline capture failed");
            std::string echo_a1;
            error.clear();
            require(archive.append_event(echo_chat, "main", "assistant", "assistant_output", "unknown",
                    {{"role", "assistant"}, {"content", "Step one answer."}, {"reasoning_content", "Detailed internal reasoning."}},
                    echo_a1, error), "echo assistant_output append failed");
            const json echo_turn2 = json::array({
                {{"role", "user"}, {"content", "Explain step one with full reasoning."}},
                {{"role", "assistant"}, {"content", json::array({{{"type", "text"}, {"text", "Step one answer."}}})}},
                {{"role", "user"}, {"content", "Now summarize please, could you please check all the notes and tell me the exact word TOKEN-LONGQ-4419?"}},
            });
            const auto echo_c2 = archive.capture_messages(echo_chat, echo_turn2);
            require(echo_c2.enabled && echo_c2.error.empty() && echo_c2.branch_id == "main" && echo_c2.source_ids.size() == 3,
                    "Responses text-part assistant echo spuriously forked a branch");

            const server_memory_archive::identity response_user_chat {"profile-a", "chat-responses-user-shape", "main"};
            const auto response_user_saved = archive.capture_messages(response_user_chat, json::array({
                {{"role", "system"}, {"content", "Stable setup."}},
                {{"role", "user"}, {"content", "The exact user text survives Responses conversion."}},
            }));
            require(response_user_saved.enabled && response_user_saved.error.empty() && response_user_saved.branch_id == "main" &&
                    response_user_saved.source_ids.size() == 2, "string user transcript baseline failed");
            const json response_user_continuation = json::array({
                {{"role", "system"}, {"content", "Stable setup."}},
                {{"role", "user"}, {"content", json::array({{{"type", "text"}, {"text", "The exact user text survives Responses conversion."}}})}},
                {{"role", "assistant"}, {"content", "Continue on the same transcript lineage."}},
            });
            const auto response_user_shape = archive.capture_messages(response_user_chat, response_user_continuation);
            require(response_user_shape.enabled && response_user_shape.error.empty() && response_user_shape.branch_id == "main" &&
                    response_user_shape.source_ids.size() == 3 &&
                    response_user_shape.source_ids[0] == response_user_saved.source_ids[0] &&
                    response_user_shape.source_ids[1] == response_user_saved.source_ids[1],
                    "lossless Responses user text-array conversion changed lineage or source identities");
            const auto response_user_strict = archive.capture_messages_on_branch(response_user_chat, "main", response_user_continuation);
            require(response_user_strict.enabled && response_user_strict.error.empty() &&
                    response_user_strict.source_ids == response_user_shape.source_ids,
                    "strict branch capture rejected a lossless Responses user text-array transcript");

            const server_memory_archive::identity response_mismatch_chat {"profile-a", "chat-responses-content-mismatch", "main"};
            const auto response_mismatch_saved = archive.capture_messages(response_mismatch_chat, json::array({
                {{"role", "user"}, {"content", "Original content."}},
            }));
            require(response_mismatch_saved.enabled && response_mismatch_saved.error.empty(), "content-mismatch baseline failed");
            const auto response_mismatch = archive.capture_messages(response_mismatch_chat, json::array({
                {{"role", "user"}, {"content", json::array({{{"type", "text"}, {"text", "Changed content."}}})}},
            }));
            require(response_mismatch.enabled && response_mismatch.error.empty() &&
                    response_mismatch.branch_id != response_mismatch_saved.branch_id && response_mismatch.source_ids.size() == 1 &&
                    response_mismatch.source_ids.front() != response_mismatch_saved.source_ids.front(),
                    "different text content was incorrectly treated as a Responses shape-only match");
            error.clear();
            const auto long_q_hits = archive.search(echo_chat, "main",
                    "please could you check all the detailed notes and every step and tell me what exact value was recorded near TOKEN-LONGQ-4419",
                    {echo_c1.source_ids.front(), echo_a1}, 4, error);
            require(error.empty() && !long_q_hits.empty(), "long query with excluded_source_ids and stop-words missed end identifier");

            // Auxiliary state visible at the exact common-prefix boundary must
            // follow a transcript fork that shares that prefix.
            const server_memory_archive::identity boundary_chat {"profile-a", "chat-aux-boundary", "main"};
            const json boundary_prefix = json::array({
                {{"role", "system"}, {"content", "Stable setup."}},
                {{"role", "user"}, {"content", "The long source is archived."}},
            });
            const auto boundary_capture = archive.capture_messages(boundary_chat, boundary_prefix);
            require(boundary_capture.enabled && boundary_capture.error.empty() && boundary_capture.branch_id == "main",
                    "auxiliary-boundary baseline capture failed");
            const std::string boundary_key = "projection-visible-after-prefix-v1";
            std::string boundary_source;
            error.clear();
            require(archive.append_auxiliary_event(boundary_chat, "main", "memory", "prompt_projection_v1", "derived",
                    boundary_key, {{"projection", "EXACT-BOUNDARY-PROJECTION-3814"}}, boundary_source, error),
                    "auxiliary event at the common-prefix boundary could not be saved");
            std::string prior_answer;
            error.clear();
            require(archive.append_event(boundary_chat, "main", "assistant", "assistant_output", "unknown",
                    {{"role", "assistant"}, {"content", "Original answer."}}, prior_answer, error),
                    "boundary branch assistant event could not be saved");
            json edited_continuation = boundary_prefix;
            edited_continuation.push_back({{"role", "assistant"}, {"content", "Regenerated answer."}});
            const auto boundary_fork = archive.capture_messages(boundary_chat, edited_continuation);
            require(boundary_fork.enabled && boundary_fork.error.empty() && boundary_fork.branch_id != "main" &&
                    boundary_fork.source_ids.size() == edited_continuation.size(),
                    "edited continuation did not fork at the expected shared prefix");
            json inherited_projection;
            std::string inherited_source;
            error.clear();
            require(archive.get_auxiliary_event(boundary_chat, boundary_fork.branch_id, "prompt_projection_v1",
                    boundary_key, inherited_projection, inherited_source, error) && error.empty(),
                    "child branch dropped the projection visible exactly at its common-prefix boundary");
            require(inherited_projection.at("projection") == "EXACT-BOUNDARY-PROJECTION-3814",
                    "child branch changed the inherited prompt projection");

            // Compaction lifecycle state is append-only: status polling should
            // return the terminal event after an earlier prepared receipt.
            const std::string lifecycle_key = "compaction-receipt-test-v1";
            std::string lifecycle_source;
            error.clear();
            require(archive.append_auxiliary_event(boundary_chat, "main", "runtime", "compaction_lifecycle_v1", "prepared",
                    lifecycle_key + ":prepared", {{"status", "prepared"}, {"tokens_before", 900}}, lifecycle_source, error),
                    "prepared compaction receipt could not be stored");
            error.clear();
            require(archive.append_auxiliary_event(boundary_chat, "main", "runtime", "compaction_lifecycle_v1", "completed",
                    lifecycle_key + ":completed", {{"status", "completed"}, {"tokens_before", 900}, {"tokens_after", 420}}, lifecycle_source, error),
                    "completed compaction receipt could not be stored");
            json latest_lifecycle;
            error.clear();
            require(archive.get_latest_auxiliary_event(boundary_chat, "main", "compaction_lifecycle_v1",
                    latest_lifecycle, lifecycle_source, error) && error.empty() &&
                    latest_lifecycle.at("status") == "completed" && latest_lifecycle.at("tokens_after") == 420,
                    "compaction status lookup did not return the latest durable receipt");
            json correlated_lifecycle;
            error.clear();
            require(archive.get_auxiliary_event(boundary_chat, "main", "compaction_lifecycle_v1",
                    lifecycle_key + ":completed", correlated_lifecycle, lifecycle_source, error) && error.empty() &&
                    correlated_lifecycle.at("status") == "completed",
                    "operation-correlated compaction status lookup failed");

            const json unsorted_tools = json::array({
                {{"type", "function"}, {"function", {{"name", "write_file"}, {"parameters", {{"type", "object"}}}}}},
                {{"type", "function"}, {"function", {{"name", "read_file"}, {"parameters", {{"type", "object"}}}}}},
            });
            const auto canonical_tools = server_memory_archive::canonical_tool_manifest(unsorted_tools);
            require(canonical_tools.size() == 2 && canonical_tools[0].at("function").at("name") == "read_file" &&
                    canonical_tools[1].at("function").at("name") == "write_file" &&
                    server_memory_archive::canonical_tool_manifest(canonical_tools) == canonical_tools,
                    "tool manifest order was not canonical and stable");
            bool rejected_duplicate_tool_name = false;
            try {
                server_memory_archive::canonical_tool_manifest(json::array({
                    {{"type", "function"}, {"function", {{"name", "duplicate"}}}},
                    {{"type", "function"}, {"function", {{"name", "duplicate"}}}},
                }));
            } catch (const std::invalid_argument &) { rejected_duplicate_tool_name = true; }
            require(rejected_duplicate_tool_name, "duplicate tool names were accepted into a pinned manifest");

            const auto runtime_tools = server_memory_archive::with_runtime_retrieval_tools(json::array());
            require(runtime_tools.size() == 2 &&
                    runtime_tools[0].at("function").at("name") == "archive_get" &&
                    runtime_tools[1].at("function").at("name") == "archive_search" &&
                    server_memory_archive::with_runtime_retrieval_tools(runtime_tools) == runtime_tools,
                    "runtime archive retrieval schemas were not injected in a canonical, idempotent order");
            bool rejected_runtime_tool_shadow = false;
            auto shadowed_runtime_tools = server_memory_archive::runtime_retrieval_tools();
            shadowed_runtime_tools[0]["function"]["description"] = "read an unrelated source";
            try {
                server_memory_archive::with_runtime_retrieval_tools(shadowed_runtime_tools);
            } catch (const std::invalid_argument &) { rejected_runtime_tool_shadow = true; }
            require(rejected_runtime_tool_shadow,
                    "runtime archive retrieval schema accepted a conflicting reserved-name definition");

            // Working state is a deterministic, source-linked projection of
            // original messages. It preserves exact constraints, identifiers,
            // tool arguments and later revisions without rewriting prior facts.
            const json state_messages = json::array({
                {{"role", "user"}, {"content", "Goal: reconcile Q8 checkpoints.\nConstraint: Never rewrite the setup prefix.\nOpen item: Does FACT-9251 survive restart?\nDecision: retain exact Q8 settings.\nOutput value=45100 and path D:\\reports\\final.csv; call WorkspaceIndexer and use core_memory_replace, version SHA=abcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcd"}},
                {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                    {{"id", "call-771"}, {"type", "function"}, {"function", {{"name", "read_file"}, {"arguments", "{\\\"path\\\":\\\"D:\\\\reports\\\\final.csv\\\"}"}}}}
                })}},
                {{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", "call-771"},
                        {"content", "HTTP 400: Invalid type for parameter 'limit', expected int, got string. trace=ERR-8421"}},
            });
            const std::vector<std::string> state_sources = {"source-user-1", "source-call-1", "source-tool-1"};
            const auto working_state = server_memory_archive::build_working_state(
                    state_messages, state_sources, json::object(), "frontier-a", state_sources.size());
            require(working_state.at("schema") == 1 && working_state.at("goal").at("source_id") == "source-user-1",
                    "working state did not retain a source-linked current goal");
            require(!working_state.at("constraints").empty() &&
                    working_state.at("constraints").back().at("text") == "Constraint: Never rewrite the setup prefix.",
                    "working state did not preserve the exact user constraint");
            require(!working_state.at("open_items").empty() &&
                    working_state.at("open_items").back().at("text").get<std::string>().find("FACT-9251") != std::string::npos,
                    "working state did not preserve an open item and its exact identifier");
            bool found_exact_path = false;
            bool found_exact_error = false;
            bool found_snake_case = false;
            bool found_camel_case = false;
            bool found_alpha_sha256 = false;
            for (const auto & value : working_state.at("identifier_ledger")) {
                found_exact_path |= value.at("text") == "D:\\reports\\final.csv" && value.at("source_id") == "source-user-1";
                found_exact_error |= value.at("text") == "ERR-8421" && value.at("source_id") == "source-tool-1";
                found_snake_case |= value.at("text") == "core_memory_replace" && value.at("source_id") == "source-user-1";
                found_camel_case |= value.at("text") == "WorkspaceIndexer" && value.at("source_id") == "source-user-1";
                found_alpha_sha256 |= value.at("text") == "abcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcd" &&
                        value.at("source_id") == "source-user-1";
            }
            require(found_exact_path && found_exact_error, "working-state identifier ledger lost an exact path or error ID");
            require(found_snake_case && found_camel_case && found_alpha_sha256,
                    "working-state identifier ledger dropped code identifiers or a digit-free SHA-256 token");
            require(working_state.at("tool_activity").size() == 2 &&
                    working_state.at("tool_activity")[0].at("call").at("function").at("arguments") ==
                            "{\\\"path\\\":\\\"D:\\\\reports\\\\final.csv\\\"}",
                    "working state changed generated tool arguments or dropped the tool result link");
            const json new_state_message = json::array({
                {{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", "call-772"},
                        {"content", "Recovered with value=45100; checksum=SHA256-7718"}},
            });
            const auto revised_working_state = server_memory_archive::build_working_state(
                    new_state_message, {"source-tool-2"}, working_state, "frontier-b", 4);
            require(revised_working_state.at("constraints") == working_state.at("constraints") &&
                    revised_working_state.at("goal") == working_state.at("goal"),
                    "working-state revision discarded unchanged source-linked constraints or goal");
            require(revised_working_state.at("tool_activity").size() == working_state.at("tool_activity").size() + 1 &&
                    revised_working_state.at("tool_activity")[0] == working_state.at("tool_activity")[0] &&
                    revised_working_state.at("tool_activity")[1] == working_state.at("tool_activity")[1],
                    "working-state revision discarded earlier source-linked tool activity");
            require(revised_working_state.at("revision_sha256") != working_state.at("revision_sha256"),
                    "working-state revision hash did not change with a new archived event");

            const auto frozen_summary_message = server_memory_archive::make_frozen_summary_message(
                    "archive-layer-source-99", working_state);
            std::string parsed_layer_source;
            require(server_memory_archive::parse_frozen_summary_message(frozen_summary_message, parsed_layer_source) &&
                    parsed_layer_source == "archive-layer-source-99" &&
                    frozen_summary_message == server_memory_archive::make_frozen_summary_message(
                            "archive-layer-source-99", working_state),
                    "frozen summary prompt block was not stable or its durable source ID could not be recovered");
            require(!server_memory_archive::parse_frozen_summary_message(state_messages[0], parsed_layer_source),
                    "ordinary transcript text was misidentified as a frozen summary layer");

            const std::string long_argument_payload(4096, 'x');
            const json object_argument_messages = json::array({
                {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                    {{"id", "call-object-args"}, {"type", "function"},
                            {"function", {{"name", "write_file"}, {"arguments", {{"path", "D:\\archive\\object.json"}, {"data", long_argument_payload}}}}}}
                })}}
            });
            const auto object_argument_state = server_memory_archive::build_working_state(
                    object_argument_messages, {"source-object-args"}, json::object(), "object-frontier", 1);
            const auto & compact_object_call = object_argument_state.at("tool_activity").at(0).at("call");
            require(compact_object_call.contains("function") &&
                    compact_object_call.at("function").contains("arguments_sha256") &&
                    compact_object_call.at("function").at("arguments_sha256") !=
                            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                    "large object-valued tool arguments were hashed as an empty string");

            const json activity_messages = json::array({
                {{"role", "assistant"}, {"tool_calls", json::array({
                    {{"id", "call-write-manifest"}, {"type", "function"},
                            {"function", {{"name", "write_file"}, {"arguments", "{\"path\":\"D:\\\\work\\\\exact path.txt\",\"content\":\"report\"}"}}}}
                })}},
                {{"role", "tool"}, {"name", "write_file"}, {"tool_call_id", "call-write-manifest"}, {"content", "written"}},
                {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                    {{"id", "call-command-manifest"}, {"type", "function"},
                            {"function", {{"name", "execute_command"}, {"arguments", "{\"command\":\"Get-Item 'D:\\\\work\\\\exact path.txt'\"}"}}}}
                })}},
                {{"role", "tool"}, {"name", "execute_command"}, {"tool_call_id", "call-command-manifest"}, {"content", "command completed"}},
                {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                    {{"id", "call-search-manifest"}, {"type", "function"},
                            {"function", {{"name", "repo_search"}, {"arguments", "{\"query\":\"invoice FACT-7719\",\"limit\":5}"}}}}
                })}},
                {{"role", "tool"}, {"name", "repo_search"}, {"tool_call_id", "call-search-manifest"}, {"content", "invoice FACT-7719 found in report.csv"}},
            });
            const auto activity_state = server_memory_archive::build_working_state(activity_messages,
                    {"source-write-call", "source-write-result", "source-command-call", "source-command-result",
                            "source-search-call", "source-search-result"},
                    json::object(), "activity-frontier", activity_messages.size());
            const auto & activity_manifest = activity_state.at("tool_activity_manifest");
            require(activity_manifest.at("executions").size() == 3 &&
                    activity_manifest.at("executions")[0].at("result_source_id") == "source-write-result" &&
                    activity_manifest.at("executions")[0].at("call_source_id") == "source-write-call" &&
                    activity_manifest.at("executions")[2].at("result_source_id") == "source-search-result" &&
                    activity_manifest.at("executions")[2].at("call_source_id") == "source-search-call",
                    "tool activity manifest did not deterministically link calls to results and source IDs");
            require(activity_manifest.at("file_operation_attempts").size() == 1 &&
                    activity_manifest.at("file_operation_attempts")[0].at("requested_path") == "D:\\work\\exact path.txt",
                    "file-operation attempt manifest lost the exact requested path");
            require(activity_manifest.at("command_attempts").size() == 1 &&
                    activity_manifest.at("command_attempts")[0].at("command") == "Get-Item 'D:\\work\\exact path.txt'",
                    "command-attempt manifest lost the exact executed command");
            require(activity_manifest.at("search_attempts").size() == 1 &&
                    activity_manifest.at("search_attempts")[0].at("query") == "invoice FACT-7719" &&
                    activity_manifest.at("search_attempts")[0].at("call_source_id") == "source-search-call" &&
                    json::parse(activity_manifest.at("executions")[2].at("arguments").get<std::string>()).at("query") ==
                            "invoice FACT-7719" &&
                    json::parse(activity_manifest.at("executions")[2].at("arguments").get<std::string>()).at("limit") == 5,
                    "search-attempt manifest lost the exact query or canonical argument record");
            const auto continued_activity_state = server_memory_archive::build_working_state(
                    json::array({{{"role", "assistant"}, {"content", "I have the tool result."}}}),
                    {"source-after-tools"}, activity_state, "activity-frontier-2", activity_messages.size() + 1);
            require(continued_activity_state.at("tool_activity_manifest").at("executions").size() == 3,
                    "working-state revision discarded earlier journal-derived tool executions");

            const server_memory_archive::identity durable_state_chat {"profile-a", "chat-working-state", "main"};
            const json durable_state_messages = json::array({
                {{"role", "user"}, {"content", "Goal: verify archive retrieval.\nConstraint: Never lose checksum SHA256-9182.\nOpen item: Does source FACT-6711 survive restart?\nPath: D:\\work\\facts.csv"}},
                {{"role", "assistant"}, {"content", "Decision: retain the original.\n"}},
                {{"role", "tool"}, {"name", "read_file"}, {"tool_call_id", "call-state-1"}, {"content", "Loaded FACT-6711 from D:\\work\\facts.csv"}},
            });
            const auto durable_capture = archive.capture_messages(durable_state_chat, durable_state_messages);
            require(durable_capture.enabled && durable_capture.error.empty(), "working-state source transcript was not archived");
            const auto durable_state = server_memory_archive::build_working_state(durable_state_messages,
                    durable_capture.source_ids, json::object(), "durable-frontier", durable_capture.source_ids.size());
            const std::string durable_revision = durable_state.at("revision_sha256").get<std::string>();
            const json durable_event = {{"schema", 1}, {"state", durable_state},
                    {"frontier", durable_state.at("frontier")}, {"revision_sha256", durable_revision}};
            std::string durable_state_source;
            error.clear();
            require(archive.append_auxiliary_event(durable_state_chat, "main", "memory", "working_state", "derived",
                    "working-state-v1:" + durable_revision, durable_event, durable_state_source, error) && error.empty(),
                    "working state could not be durably committed");
            std::string duplicate_state_source;
            error.clear();
            require(archive.append_auxiliary_event(durable_state_chat, "main", "memory", "working_state", "derived",
                    "working-state-v1:" + durable_revision, durable_event, duplicate_state_source, error) &&
                    error.empty() && duplicate_state_source == durable_state_source,
                    "identical working-state retry was not idempotent");
            auto check_claim_source = [&](const json & value, const char * field) {
                for (const auto & claim : value.at(field)) {
                    json original;
                    std::string source_error;
                    require(archive.get_json(durable_state_chat, "main", claim.at("source_id").get<std::string>(), original, source_error) && source_error.empty(),
                            "working-state claim source ID did not resolve to archived content");
                }
            };
            check_claim_source(durable_state, "decisions");
            check_claim_source(durable_state, "constraints");
            check_claim_source(durable_state, "open_items");
            check_claim_source(durable_state, "key_values");
            check_claim_source(durable_state, "identifier_ledger");
            for (const auto & activity : durable_state.at("tool_activity")) {
                const std::string id = activity.contains("source_id")
                        ? activity.at("source_id").get<std::string>() : activity.at("result_source_id").get<std::string>();
                json original;
                std::string source_error;
                require(archive.get_json(durable_state_chat, "main", id, original, source_error) && source_error.empty(),
                        "tool activity did not retain a valid archive source ID");
            }
            json durable_state_after_restart;
            std::string durable_state_event_id;
            error.clear();
            server_memory_archive::archive state_restarted(root, 32 * 1024 * 1024, 0);
            require(state_restarted.get_latest_auxiliary_event(durable_state_chat, "main", "working_state",
                    durable_state_after_restart, durable_state_event_id, error) && error.empty() &&
                    durable_state_after_restart.at("state").at("revision_sha256") == durable_revision,
                    "latest structured working state did not survive archive reopen");
            json durable_state_source_after_restart;
            error.clear();
            require(state_restarted.get_json(durable_state_chat, "main", durable_capture.source_ids[0],
                    durable_state_source_after_restart, error) && error.empty(),
                    "working-state source did not survive archive reopen");
            json edited_state_branch = durable_state_messages;
            edited_state_branch[2]["content"] = "Edited tool result: FACT-EDIT-3814";
            const auto edited_state_capture = archive.capture_messages(durable_state_chat, edited_state_branch);
            require(edited_state_capture.enabled && edited_state_capture.error.empty() &&
                    edited_state_capture.branch_id != "main", "working-state edit did not create an isolated branch");
            json leaked_state;
            std::string leaked_state_id, branch_state_error;
            require(!archive.get_latest_auxiliary_event(durable_state_chat, edited_state_capture.branch_id, "working_state",
                    leaked_state, leaked_state_id, branch_state_error) && branch_state_error.empty(),
                    "edited branch inherited working state from its discarded future");

            // BM25 ranking must prioritize exact early matches over later incidental noise.
            const server_memory_archive::identity rank_chat {"profile-a", "chat-bm25-rank", "main"};
            const auto r_old = archive.capture_messages(rank_chat, json::array({
                {{"role", "user"}, {"content", "Recorded early artifact code CHECKPOINT-RANK-8812 path D:\\logs\\alpha.csv rebate 12.5%."}},
            }));
            require(r_old.enabled && r_old.error.empty(), "rank baseline capture failed");
            json grow = json::array({{{"role", "user"}, {"content", "Recorded early artifact code CHECKPOINT-RANK-8812 path D:\\logs\\alpha.csv rebate 12.5%."}}});
            for (int k = 1; k <= 5; ++k) {
                grow.push_back({{"role", "user"}, {"content", "Recorded later noise batch item " + std::to_string(k)}});
            }
            const auto r_grow = archive.capture_messages(rank_chat, grow);
            require(r_grow.enabled && r_grow.error.empty(), "rank growth capture failed");
            error.clear();
            const auto rank_hits = archive.search(rank_chat, "main",
                    "What exact artifact code CHECKPOINT-RANK-8812 path and rebate caveat were recorded?",
                    {}, 2, error);
            require(error.empty() && !rank_hits.empty() && rank_hits.front().source_id == r_old.source_ids.front(),
                    "archive search ranked recent noise above exact early BM25 match");

            // Exact source identifiers must not be crowded out by assistant
            // outputs that repeat a retrieval request verbatim.
            const server_memory_archive::identity exact_search_chat {"profile-a", "chat-exact-search", "main"};
            const auto exact_search_opening = archive.capture_messages(exact_search_chat, json::array({
                {{"role", "user"}, {"content", "Use the archive for exact records when asked."}},
            }));
            require(exact_search_opening.enabled && exact_search_opening.error.empty(),
                    "exact-search test opening capture failed");
            for (int i = 0; i < 6; ++i) {
                std::string repeated_output_id, repeated_output_error;
                require(archive.append_event(exact_search_chat, exact_search_opening.branch_id,
                        "assistant", "assistant_output", "unknown",
                        {{"role", "assistant"}, {"content", "I need to retrieve TRACE_FACT_007 using archive_search and archive_get."}},
                        repeated_output_id, repeated_output_error),
                        "exact-search repeated assistant output could not be archived");
            }
            std::string exact_tool_source, exact_tool_error;
            const std::string exact_tool_text =
                    "TRACE_FACT_007: numeric_value=810137; exact_path=D:\\phase4-fixture\\evidence\\record-007.csv; "
                    "caveat: measurement 007 excludes retry rows; do not add retry rows";
            require(archive.append_event(exact_search_chat, exact_search_opening.branch_id,
                    "tool", "message", "unknown",
                    {{"role", "tool"}, {"content", exact_tool_text}}, exact_tool_source, exact_tool_error),
                    "exact-search tool evidence could not be archived");
            error.clear();
            const auto exact_search_hits = archive.search(exact_search_chat, exact_search_opening.branch_id,
                    "TRACE_FACT_007", {}, 1, error);
            require(error.empty() && exact_search_hits.size() == 1 &&
                    exact_search_hits.front().source_id == exact_tool_source && exact_search_hits.front().role == "tool",
                    "exact archive search ranked repeated assistant narration ahead of the matching tool result");

            const json edited = json::array({
                messages[0],
                {{"role", "assistant"}, {"content", "Correction: invoice INV-8712 is gross of tax."}},
            });
            const auto fork = archive.capture_messages(chat_a, edited);
            require(fork.enabled && fork.error.empty(), "edited branch capture failed");
            require(fork.branch_id != captured.branch_id, "edited history overwrote the original branch");
            edited_branch = fork.branch_id;
            const json branch_worker_attempt={{"schema","document_worker_attempt_v1"},
                    {"raw_response","Branch-specific evidence result BRANCH-ATTEMPT-9914."},
                    {"reasoning","This attempt belongs only to the corrected branch."}};
            std::string branch_attempt_error;
            require(archive.append_auxiliary_event(chat_a,edited_branch,"runtime","document_worker_attempt_v1","completed",
                    "doc-attempt-branch-v1",branch_worker_attempt,branch_attempt_source,branch_attempt_error) &&
                    branch_attempt_error.empty(),"branch-specific document worker attempt could not be archived");
            json branch_attempt_read;
            std::string branch_attempt_id,branch_attempt_read_error;
            require(!archive.get_auxiliary_event(chat_a,"main","document_worker_attempt_v1","doc-attempt-branch-v1",
                    branch_attempt_read,branch_attempt_id,branch_attempt_read_error),
                    "branch-specific worker attempt leaked into the original branch");
            branch_attempt_read_error.clear();
            require(archive.get_auxiliary_event(chat_a,edited_branch,"document_worker_attempt_v1","doc-attempt-branch-v1",
                    branch_attempt_read,branch_attempt_id,branch_attempt_read_error) && branch_attempt_id==branch_attempt_source &&
                    branch_attempt_read.at("raw_response")==branch_worker_attempt.at("raw_response"),
                    "branch-specific worker attempt was not retrievable on its branch");
            error.clear();
            require(archive.active_branch(chat_a, error) == edited_branch && error.empty(), "active edited branch was not selected for archive retrieval");
            require(fork.source_ids.size() == 2, "edited branch source mapping is incomplete");
            error.clear();
            require(archive.get_json(chat_a, captured.branch_id, original_source, payload, error), "original branch was not preserved");
            require(archive.get_json(chat_a, edited_branch, fork.source_ids.back(), payload, error), "edited branch exact source retrieval failed");
            require(payload.at("content").get<std::string>().find("gross of tax") != std::string::npos, "edited branch returned stale content");

            server_memory_archive::identity choice_chat {"profile-a", "chat-choice-checkpoint", "main"};
            const json choice_prompt = json::array({{{"role", "user"}, {"content", "Cache this exact input."}}});
            const auto choice_parent = archive.capture_messages(choice_chat, choice_prompt);
            server_memory_archive::branch_view choice_view;
            error.clear();
            require(choice_parent.error.empty() && archive.snapshot_current_branch(choice_chat,
                    choice_parent.branch_id, choice_parent.source_ids, choice_view, error),
                    "checkpoint choice parent view failed");
            server_memory_archive::capture_result durable, interrupted, regenerated;
            require(archive.fork_branch_view(choice_chat, choice_view, "durable-response", "0", durable, error) &&
                    archive.fork_branch_view(choice_chat, choice_view, "interrupted-response", "0", interrupted, error) &&
                    archive.fork_branch_view(choice_chat, choice_view, "regenerated-response", "0", regenerated, error),
                    "checkpoint choice forks failed");
            const auto active_choice = archive.capture_messages_on_branch(choice_chat, interrupted.branch_id, choice_prompt);
            require(active_choice.error.empty(), "could not make the interrupted choice active");
            std::vector<std::string> consulted;
            choice_chat.branch_id = regenerated.branch_id;
            require(archive.find_choice_with_checkpoint(choice_chat, [&](const std::string & branch) {
                consulted.push_back(branch);
                return branch == durable.branch_id;
            }) == durable.branch_id && consulted == std::vector<std::string>{interrupted.branch_id, durable.branch_id},
                    "regeneration could not find the durable sibling behind an interrupted choice");
            server_memory_archive::branch_view interrupted_view;
            server_memory_archive::capture_result nested;
            require(archive.snapshot_current_branch(choice_chat, interrupted.branch_id, interrupted.source_ids,
                    interrupted_view, error) && archive.fork_branch_view(choice_chat, interrupted_view,
                    "regenerated-from-interrupted-input", "0", nested, error), "input-only choice fork failed");
            choice_chat.branch_id = nested.branch_id;
            require(archive.find_choice_with_checkpoint(choice_chat, [&](const std::string & branch) {
                return branch == durable.branch_id;
            }) == durable.branch_id, "a nested input-only choice lost its durable peer");
            choice_chat.branch_id = choice_parent.branch_id;
            require(archive.find_choice_with_checkpoint(choice_chat, [](const std::string &) { return true; }).empty(),
                    "a non-choice branch was allowed to borrow a checkpoint");

            const server_memory_archive::identity compacted_chat {"profile-a", "chat-compacted", "main"};
            const auto before_compaction = archive.capture_messages(compacted_chat, json::array({
                {{"role", "system"}, {"content", "Pinned setup stays unchanged."}},
                {{"role", "user"}, {"content", "The exact source marker is ARCHIVE-TOKEN-725419."}},
            }));
            require(before_compaction.enabled && before_compaction.error.empty(), "pre-compaction branch capture failed");
            const auto after_compaction = archive.capture_messages(compacted_chat, json::array({
                {{"role", "system"}, {"content", "Pinned setup stays unchanged."}},
                {{"role", "user"}, {"content", "This conversation was compacted. Earlier complete turns are summarized; original sources remain available."}},
                {{"role", "user"}, {"content", "What exact source marker was recorded?"}},
            }));
            require(after_compaction.enabled && after_compaction.error.empty() && after_compaction.branch_id != before_compaction.branch_id,
                    "compaction projection did not create a distinct prompt branch");
            error.clear();
            const auto compacted_hits = archive.search(compacted_chat, after_compaction.branch_id, "ARCHIVE-TOKEN-725419", {}, 4, error);
            require(error.empty() && !compacted_hits.empty(), "compaction projection lost access to its archived source evidence");
            error.clear();
            require(archive.get_json(compacted_chat, after_compaction.branch_id, before_compaction.source_ids.back(), payload, error),
                    "compacted branch could not retrieve the original pre-compaction source");
            require(payload.at("content").get<std::string>().find("ARCHIVE-TOKEN-725419") != std::string::npos,
                    "compacted branch returned incorrect original evidence");

            const server_memory_archive::identity edit_chat {"profile-a", "chat-compaction-edit", "main"};
            const json original_history = json::array({
                {{"role", "system"}, {"content", "Pinned setup."}},
                {{"role", "user"}, {"content", "Old evidence contains ARCHIVE-OLD-1182."}},
                {{"role", "assistant"}, {"content", "The archived old value is ARCHIVE-OLD-1182."}},
                {{"role", "user"}, {"content", "Recent task marker RECENT-MARKER-9331."}},
                {{"role", "assistant"}, {"content", "Future answer contains FUTURE-ONLY-4728."}},
            });
            const auto original_branch = archive.capture_messages(edit_chat, original_history);
            require(original_branch.enabled && original_branch.error.empty(), "branch-edit baseline capture failed");
            const json compacted_history = json::array({
                original_history[0],
                {{"role", "user"}, {"content", "This conversation was compacted. Summary keeps the working goal; exact evidence remains in the archive."}},
                original_history[3],
                original_history[4],
            });
            const auto compacted_branch = archive.capture_messages(edit_chat, compacted_history);
            require(compacted_branch.enabled && compacted_branch.error.empty() &&
                    compacted_branch.branch_id != original_branch.branch_id, "compaction did not create an archive branch");
            error.clear();
            const auto old_evidence = archive.search(edit_chat, compacted_branch.branch_id, "ARCHIVE-OLD-1182", {}, 8, error);
            require(error.empty() && !old_evidence.empty(), "compaction dropped evidence folded behind its summary");
            error.clear();
            const auto future_evidence = archive.search(edit_chat, compacted_branch.branch_id, "FUTURE-ONLY-4728", {}, 8, error);
            require(error.empty() && !future_evidence.empty(), "compacted branch could not search a retained recent turn");

            const json edited_after_compaction = json::array({
                compacted_history[0],
                compacted_history[1],
                {{"role", "user"}, {"content", "The recent task was edited; use marker EDITED-RECENT-8294."}},
            });
            const auto edited_after_compaction_branch = archive.capture_messages(edit_chat, edited_after_compaction);
            require(edited_after_compaction_branch.enabled && edited_after_compaction_branch.error.empty() &&
                    edited_after_compaction_branch.branch_id != compacted_branch.branch_id,
                    "editing a retained turn did not fork the compacted archive branch");
            error.clear();
            const auto old_after_edit = archive.search(edit_chat, edited_after_compaction_branch.branch_id, "ARCHIVE-OLD-1182", {}, 8, error);
            require(error.empty() && !old_after_edit.empty(), "editing after compaction lost older archived evidence");
            error.clear();
            const auto future_after_edit = archive.search(edit_chat, edited_after_compaction_branch.branch_id, "FUTURE-ONLY-4728", {}, 8, error);
            require(error.empty() && future_after_edit.empty(), "edited compacted branch leaked a message from its discarded future");
        }

        server_memory_archive::archive layer_archive(root, 8 * 1024 * 1024, 0);
        json frozen_original_user, frozen_original_assistant;
        std::string frozen_source_error;
        require(layer_archive.get_json(chat_a, "main", original_source, frozen_original_user, frozen_source_error) &&
                layer_archive.get_json(chat_a, "main", assistant_source, frozen_original_assistant, frozen_source_error),
                "cannot build frozen-layer test state from archived original messages");
        const json frozen_originals = json::array({frozen_original_user, frozen_original_assistant});
        const std::vector<std::string> frozen_original_ids = {original_source, assistant_source};
        {
            json bounded_payload;
            std::string bounded_error;
            server_memory_archive::archive_json_read_status read_status =
                    server_memory_archive::archive_json_read_status::failed;
            require(!layer_archive.get_json_bounded(chat_a, "main", original_source, 1,
                    bounded_payload, bounded_error, &read_status) &&
                    read_status == server_memory_archive::archive_json_read_status::size_limit,
                    "bounded archive read did not report its typed size-limit provenance");
            bounded_error.clear();
            require(!layer_archive.get_json_bounded(chat_a, "main", "evt-source-not-present",
                    1024 * 1024, bounded_payload, bounded_error, &read_status) &&
                    read_status == server_memory_archive::archive_json_read_status::failed,
                    "missing archive source was misclassified as a recoverable size limit");

            const auto restored = layer_archive.verify_exact_sources_for_compaction_fallback(
                    chat_a, "main", frozen_original_ids);
            require(restored.status == server_memory_archive::exact_source_verification_status::verified &&
                    restored.error.empty() && restored.verified_count == frozen_original_ids.size(),
                    "compaction fallback did not verify the complete ordered archived source set");
            for (size_t i = 0; i < frozen_original_ids.size(); ++i) {
                json exact_original;
                std::string exact_error;
                require(layer_archive.get_json(chat_a, "main", frozen_original_ids[i], exact_original, exact_error) &&
                        exact_original == frozen_originals[i],
                        "verified compaction fallback source did not remain exactly retrievable");
            }

            const auto partial = layer_archive.verify_exact_sources_for_compaction_fallback(
                    chat_a, "main", {original_source, "evt-source-not-present"});
            require(partial.status == server_memory_archive::exact_source_verification_status::failed &&
                    !partial.error.empty() && partial.verified_count == 0,
                    "compaction fallback accepted a source set with an archive lookup failure");
        }
        const json frozen_layer_working_state = server_memory_archive::build_working_state(
                frozen_originals, frozen_original_ids, json::object(), "frozen-layer-test-frontier", frozen_original_ids.size());
        json frozen_layer_payload = {
            {"schema", 1}, {"source_ids", frozen_original_ids},
            {"working_state", frozen_layer_working_state}, {"derived_from_archived_originals", true}
        };
        std::string frozen_layer_source, frozen_layer_error;
        require(layer_archive.append_auxiliary_event(chat_a, "main", "memory", "frozen_summary_layer_v1", "frozen",
                "frozen-summary-layer-test-v1", frozen_layer_payload, frozen_layer_source, frozen_layer_error) &&
                frozen_layer_error.empty() && !frozen_layer_source.empty(),
                "frozen summary layer was not committed as an append-only archive event");

        // A new archive object represents a server process restart. Journal and
        // exact retrieval must survive it without relying on in-memory state.
        {
            server_memory_archive::archive restarted(root, 8 * 1024 * 1024, 0);
            std::string error;
            json payload;
            require(restarted.get_json(chat_a, "main", original_source, payload, error), "source did not survive archive reopen");
            require(restarted.get_json(chat_a, "main", assistant_source, payload, error), "assistant output did not survive archive reopen");
            require(restarted.get_json(chat_a, "main", frozen_layer_source, payload, error) &&
                    payload.at("source_ids").size() == 2 &&
                    payload.at("working_state").at("revision_sha256") == frozen_layer_working_state.at("revision_sha256"),
                    "frozen summary layer or its source links did not survive archive reopen");
            json worker_attempt_read;
            std::string worker_attempt_id,worker_attempt_error;
            require(restarted.get_auxiliary_event(chat_a,"main","document_worker_attempt_v1","doc-attempt-v1",
                    worker_attempt_read,worker_attempt_id,worker_attempt_error) && worker_attempt_id==worker_attempt_source &&
                    worker_attempt_read.at("raw_response").get<std::string>().find("DOC-ATTEMPT-7182")!=std::string::npos &&
                    worker_attempt_read.at("reasoning").get<std::string>().find("provisional")!=std::string::npos,
                    "document worker attempt did not survive archive reopen with raw reasoning");
            json branch_attempt_read;
            std::string branch_attempt_id,branch_attempt_read_error;
            require(restarted.get_auxiliary_event(chat_a,edited_branch,"document_worker_attempt_v1","doc-attempt-branch-v1",
                    branch_attempt_read,branch_attempt_id,branch_attempt_read_error) &&
                    branch_attempt_id==branch_attempt_source &&
                    branch_attempt_read.at("raw_response").get<std::string>().find("BRANCH-ATTEMPT-9914")!=std::string::npos,
                    "branch-specific worker attempt did not survive archive reopen");
            require(restarted.get_json(chat_a, edited_branch, "", payload, error) == false, "empty source ID unexpectedly resolved");
        }

        // Quota refusal must preserve prior committed records and must not
        // partially publish an event into the branch.
        {
            const auto quota_root = root / "quota-case";
            server_memory_archive::archive small(quota_root, 1024 * 1024, 0);
            const server_memory_archive::identity quota_chat {"profile-q", "chat-q", "main"};
            const auto first = small.capture_messages(quota_chat, json::array({
                {{"role", "user"}, {"content", "Committed before quota refusal: FACT-6619."}},
            }));
            require(first.enabled && first.error.empty() && first.source_ids.size() == 1, "quota baseline event failed");
            std::string quota_attempt_source,quota_attempt_error;
            const json oversized_attempt={{"schema","document_worker_attempt_v1"},{"raw_response",std::string(2*1024*1024,'r')},
                    {"reasoning",std::string(2*1024*1024,'q')}};
            require(!small.append_auxiliary_event(quota_chat,"main","runtime","document_worker_attempt_v1","completed",
                    "oversized-doc-attempt",oversized_attempt,quota_attempt_source,quota_attempt_error) &&
                    quota_attempt_error.find("quota reached")!=std::string::npos,
                    "document worker attempt bypassed hard archive quota refusal");
            std::string last_error;
            bool refused = false;
            for (int i = 0; i < 16 && !refused; ++i) {
                std::string source;
                std::string error;
                const json event = {{"role", "tool"}, {"content", "quota payload " + std::to_string(i) + " " + std::string(256 * 1024, 'x')}};
                refused = !small.append_event(quota_chat, first.branch_id, "tool", "message", "success", event, source, error);
                last_error = error;
            }
            require(refused && last_error.find("quota reached") != std::string::npos, "hard profile quota was not enforced");

            const json over_quota = json::array({
                {{"role", "user"}, {"content", "Committed before quota refusal: FACT-6619."}},
                {{"role", "tool"}, {"tool_call_id", "call-large"}, {"content", std::string(512 * 1024, 'z')}},
            });
            const auto rejected = small.capture_messages(quota_chat, over_quota);
            require(rejected.enabled && !rejected.error.empty(), "archive accepted a prompt it could not durably store");
            require(rejected.error.find("quota reached") != std::string::npos, "failed capture did not report quota exhaustion");
            std::string error;
            json payload;
            require(small.get_json(quota_chat, first.branch_id, first.source_ids.front(), payload, error), "quota refusal damaged prior committed evidence");
            require(payload.at("content").get<std::string>().find("FACT-6619") != std::string::npos, "prior evidence changed after quota refusal");
        }

        // Opening an archive created by the initial schema adds the explicit
        // event-payload version and active-branch ordering columns in place.
        {
            const auto migration_root = root / "migration-case";
            const std::string profile = hash_sha256_hex("profile-m", strlen("profile-m"));
            const auto profile_dir = migration_root / profile;
            fs::create_directories(profile_dir);
            sqlite3 * legacy = nullptr;
            require(sqlite3_open((profile_dir / "archive.sqlite").string().c_str(), &legacy) == SQLITE_OK, "legacy archive fixture could not be created");
            const char * legacy_sql =
                "CREATE TABLE branches(conversation_id TEXT NOT NULL,branch_id TEXT NOT NULL,parent_branch_id TEXT,fork_seq INTEGER NOT NULL DEFAULT 0,created_ms INTEGER NOT NULL,PRIMARY KEY(conversation_id,branch_id));"
                "CREATE TABLE events(source_id TEXT PRIMARY KEY,payload_sha256 TEXT NOT NULL,blob_sha256 TEXT NOT NULL,role TEXT NOT NULL,kind TEXT NOT NULL,status TEXT NOT NULL,text TEXT NOT NULL,created_ms INTEGER NOT NULL);";
            require(sqlite3_exec(legacy, legacy_sql, nullptr, nullptr, nullptr) == SQLITE_OK, "legacy archive schema fixture failed");
            sqlite3_close(legacy);
            server_memory_archive::archive migrated(migration_root, 8 * 1024 * 1024, 0);
            const server_memory_archive::identity migration_chat {"profile-m", "chat-m", "main"};
            const auto captured = migrated.capture_messages(migration_chat, json::array({{{"role", "user"}, {"content", "schema migration"}}}));
            require(captured.enabled && captured.error.empty(), "legacy archive schema migration failed");
            require(sqlite3_open_v2((profile_dir / "archive.sqlite").string().c_str(), &legacy, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK, "migrated archive could not be reopened");
            require(has_column(legacy, "events", "payload_schema_version"), "event payload version column was not migrated");
            require(has_column(legacy, "branches", "last_active_ms"), "active branch timestamp column was not migrated");
            sqlite3_close(legacy);
        }

        // Tamper with one content-addressed blob and require retrieval to fail
        // closed instead of returning corrupted evidence.
        {
            const fs::path blob = blob_for_source(root, original_source);
            require(!blob.empty(), "no content-addressed archive blob was written");
            {
                std::fstream file(blob, std::ios::binary | std::ios::in | std::ios::out);
                require(static_cast<bool>(file), "archive blob could not be opened for corruption test");
                char byte = 0;
                file.read(&byte, 1);
                require(static_cast<bool>(file), "archive blob is empty");
                byte ^= 0x5a;
                file.seekp(0);
                file.write(&byte, 1);
            }
            server_memory_archive::archive verify(root, 8 * 1024 * 1024, 0);
            std::string error;
            json payload;
            require(!verify.get_json(chat_a, "main", original_source, payload, error), "tampered blob was returned as valid evidence");
            require(error.find("SHA-256 mismatch") != std::string::npos || error.find("decompression") != std::string::npos,
                    "archive corruption did not report integrity failure");
            const auto fallback_restore = verify.verify_exact_sources_for_compaction_fallback(
                    chat_a, "main", {original_source});
            require(fallback_restore.status == server_memory_archive::exact_source_verification_status::failed &&
                    !fallback_restore.error.empty() && fallback_restore.verified_count == 0,
                    "compaction fallback continued after an archived-source integrity failure");
            const auto tampered_receipt=verify.verify_citations(chat_a,"main",{original_source});
            require(tampered_receipt.at("verified_count")==0 && tampered_receipt.at("unverified_count")==1 &&
                    tampered_receipt.at("citations")[0].at("reason")=="integrity_error" &&
                    !tampered_receipt.at("citations")[0].contains("sha256"),
                    "citation verifier did not fail closed on a tampered payload");
        }

        // Canonical schema key normalization must hash identical schemas equally
        // while preserving tool order must keep reordered definitions distinct.
        {
            json fn_a_obj1 = json::object();
            fn_a_obj1["description"] = "Read a file";
            fn_a_obj1["name"] = "read_file";
            fn_a_obj1["parameters"] = json::object();
            fn_a_obj1["parameters"]["type"] = "object";
            fn_a_obj1["parameters"]["additionalProperties"] = false;
            json fn_a_obj2 = json::object();
            fn_a_obj2["name"] = "read_file";
            fn_a_obj2["parameters"] = json::object();
            fn_a_obj2["parameters"]["additionalProperties"] = false;
            fn_a_obj2["parameters"]["type"] = "object";
            fn_a_obj2["description"] = "Read a file";

            const json list_a = json::array({
                {{"type", "function"}, {"function", fn_a_obj1}},
                {{"type", "function"}, {"function", {{"name", "write_file"}}}},
            });
            const json list_b_same_order_diff_keys = json::array({
                {{"function", fn_a_obj2}, {"type", "function"}},
                {{"type", "function"}, {"function", {{"name", "write_file"}}}},
            });
            const json list_c_reordered = json::array({
                {{"type", "function"}, {"function", {{"name", "write_file"}}}},
                {{"type", "function"}, {"function", fn_a_obj2}},
            });
            const auto norm_a = server_memory_archive::canonical_tool_manifest_preserve_order(list_a);
            const auto norm_b = server_memory_archive::canonical_tool_manifest_preserve_order(list_b_same_order_diff_keys);
            const auto norm_c = server_memory_archive::canonical_tool_manifest_preserve_order(list_c_reordered);
            require(norm_a.dump() == norm_b.dump(), "canonical key normalization failed for identical schema with reordered JSON keys");
            require(norm_a.dump() != norm_c.dump(), "reordered tool definitions falsely hashed equal when preserving order");
        }

        fs::remove_all(root);
        std::cout << "memory archive tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::error_code ec;
        fs::remove_all(root, ec);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
