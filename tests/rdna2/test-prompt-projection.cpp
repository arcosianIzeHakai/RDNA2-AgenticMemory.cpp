#include "server-prompt-projection.h"
#include "common/chat.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = server_prompt_projection::json;
using server_prompt_projection::load_status;

static unsigned checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
    throw std::runtime_error("prompt projection assertion failed"); } } while (0)

static std::string source_id(const char * prefix, char digit) {
    return std::string(prefix) + std::string(64, digit);
}

static json message(std::string content) {
    return json{{"role", "user"}, {"content", std::move(content)}};
}

static bool valid_utf8(const std::string & text) {
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t extra = 0;
        if (c < 0x80) extra = 0;
        else if ((c & 0xE0) == 0xC0) extra = 1;
        else if ((c & 0xF0) == 0xE0) extra = 2;
        else if ((c & 0xF8) == 0xF0) extra = 3;
        else return false;
        if (i + extra >= text.size()) return false;
        for (size_t j = 1; j <= extra; ++j) {
            if ((static_cast<unsigned char>(text[i + j]) & 0xC0) != 0x80) return false;
        }
        i += extra + 1;
    }
    return true;
}

static json projection(const std::vector<std::string> & raw_ids,
        const std::vector<std::string> & projected_ids, const json & messages) {
    return json{{"schema", 2}, {"raw_source_ids", raw_ids},
            {"source_ids", projected_ids}, {"messages", messages}};
}

int main() {
    try {
        const std::string raw_a = source_id("evt-", 'a');
        const std::string raw_b = source_id("evt-", 'b');
        const std::string projected = source_id("aux-", 'c');
        std::string publication_error;
        CHECK(server_prompt_projection::validate_source_ids({raw_a, projected}, publication_error));
        CHECK(publication_error.empty());
        CHECK(!server_prompt_projection::validate_source_ids({raw_a, ""}, publication_error));
        CHECK(!publication_error.empty());
        CHECK(!server_prompt_projection::validate_source_ids({"aux-" + std::string(64, 'z')}, publication_error));
        const std::string prefix_hash(64, 'd');
        const std::string tool_hash(64, 'e');
        const json old_message = json{{"role", "system"}, {"content", "compacted prefix"}};
        const std::string unusual = "\tquotes: \"x\"; slash \\; unicode \xE2\x98\x83; tail  ";
        const json new_message = json{{"role", "user"}, {"content", unusual},
                {"metadata", json{{"nested", json::array({1, true, "raw\\value"})}}}};
        json saved = projection({raw_a}, {projected}, json::array({old_message}));
        saved["prefix_sha256"] = prefix_hash;
        saved["tool_manifest_sha256"] = tool_hash;
        saved["compaction_receipt"] = json{{"schema", "compaction_receipt_v1"}, {"complete", true}};

        auto stitched = server_prompt_projection::load(saved, {raw_a, raw_b},
                json::array({message("original A"), new_message}), prefix_hash, tool_hash);
        CHECK(stitched.status == load_status::reused);
        CHECK(stitched.error.empty());
        CHECK(stitched.appended == 1);
        CHECK(stitched.source_ids == std::vector<std::string>({projected, raw_b}));
        CHECK(stitched.messages.size() == 2);
        CHECK(stitched.messages.at(0) == old_message);
        CHECK(stitched.messages.at(1) == new_message);
        CHECK(stitched.messages.at(1).at("content").get<std::string>() == unusual);
        CHECK(stitched.compaction_receipt.is_null());

        auto exact = server_prompt_projection::load(saved, {raw_a},
                json::array({message("original A")}), prefix_hash, tool_hash);
        CHECK(exact.status == load_status::reused);
        CHECK(exact.appended == 0);
        CHECK(exact.compaction_receipt == saved.at("compaction_receipt"));

        json legacy = projection({raw_a}, {projected}, json::array({old_message}));
        legacy["schema"] = 1;
        auto legacy_result = server_prompt_projection::load(legacy, {raw_a},
                json::array({message("original A")}));
        CHECK(legacy_result.status == load_status::reused);
        CHECK(legacy_result.appended == 0);
        CHECK(legacy_result.compaction_receipt.is_null());

        auto mismatch = server_prompt_projection::load(saved, {raw_b},
                json::array({message("rewritten history")}), prefix_hash, tool_hash);
        CHECK(mismatch.status == load_status::transcript_mismatch);
        CHECK(mismatch.first_mismatch == 0);
        CHECK(mismatch.messages.empty());
        CHECK(mismatch.source_ids.empty());

        json longer = projection({raw_a, raw_b}, {projected}, json::array({old_message}));
        longer["prefix_sha256"] = prefix_hash;
        longer["tool_manifest_sha256"] = tool_hash;
        auto saved_longer = server_prompt_projection::load(longer, {raw_a},
                json::array({message("original A")}), prefix_hash, tool_hash);
        CHECK(saved_longer.status == load_status::transcript_mismatch);
        CHECK(saved_longer.first_mismatch == 1);

        auto invalid = [&](const json & candidate, const std::vector<std::string> & ids, const json & raw) {
            const auto result = server_prompt_projection::load(candidate, ids, raw, prefix_hash, tool_hash);
            CHECK(result.status == load_status::invalid);
            CHECK(!result.error.empty());
        };

        invalid(json::array(), {raw_a}, json::array({message("A")}));
        json bad_schema = saved;
        bad_schema["schema"] = 2.0;
        invalid(bad_schema, {raw_a}, json::array({message("A")}));
        bad_schema = saved;
        bad_schema["schema"] = 3;
        invalid(bad_schema, {raw_a}, json::array({message("A")}));
        json bad_alignment = saved;
        bad_alignment["source_ids"] = json::array();
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment["messages"] = "not an array";
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment["messages"] = json::array({"not a message object"});
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment["raw_source_ids"] = json::array({""});
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment["source_ids"] = json::array({"evt-not-a-hash"});
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment["prefix_sha256"] = "not-a-hash";
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment.erase("prefix_sha256");
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment.erase("tool_manifest_sha256");
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));
        CHECK(server_prompt_projection::load(saved, {raw_a}, json::array({message("A")}),
                std::string(64, 'f'), tool_hash).status == load_status::invalid);
        CHECK(server_prompt_projection::load(saved, {raw_a}, json::array({message("A")}),
                prefix_hash, std::string(64, 'f')).status == load_status::invalid);
        invalid(saved, {raw_a}, json::array({message("A"), message("extra")}));
        invalid(saved, {"bad-source-id"}, json::array({message("A")}));
        bad_alignment = saved;
        bad_alignment["compaction_receipt"] = json::array();
        invalid(bad_alignment, {raw_a}, json::array({message("A")}));

        common_chat_msg aggregate;
        aggregate.role = "assistant";
        aggregate.content = "hidden text<visible text>";
        aggregate.reasoning_content = "hidden reasoning<visible reasoning>";
        aggregate.tool_calls.push_back({"archive_search", "{\"q\":1}", "call_secret"});
        json tail;
        std::string tail_error;
        CHECK(server_prompt_projection::visible_suffix(aggregate,
                std::string("hidden text").size(), std::string("hidden reasoning").size(), tail, tail_error));
        CHECK(tail_error.empty());
        CHECK(tail.is_object());
        CHECK(tail.at("role") == "assistant");
        CHECK(tail.at("content").get<std::string>() == "<visible text>");
        CHECK(tail.at("reasoning_content").get<std::string>() == "<visible reasoning>");
        CHECK(!tail.contains("tool_calls"));
        CHECK(server_prompt_projection::visible_suffix(aggregate,
                aggregate.content.size(), aggregate.reasoning_content.size(), tail, tail_error));
        CHECK(tail.is_null());
        CHECK(!server_prompt_projection::visible_suffix(aggregate,
                aggregate.content.size() + 1, 0, tail, tail_error));
        CHECK(tail.is_null());
        CHECK(!tail_error.empty());
        CHECK(!server_prompt_projection::visible_suffix(aggregate,
                0, aggregate.reasoning_content.size() + 1, tail, tail_error));
        CHECK(tail.is_null());
        CHECK(!tail_error.empty());

        aggregate.content.clear();
        aggregate.reasoning_content.clear();
        aggregate.content_parts = {{"text", "previous-", ""}, {"text", "exact-visible", ""}};
        CHECK(server_prompt_projection::visible_suffix(aggregate, std::string("previous-").size(), 0, tail, tail_error));
        CHECK(tail.at("content") == "exact-visible");
        CHECK(!tail.contains("tool_calls"));
        aggregate.content_parts[1].type = "image";
        CHECK(!server_prompt_projection::visible_suffix(aggregate, 0, 0, tail, tail_error));
        CHECK(tail.is_null());
        const std::string prior_note = "Working state: retained summary \xE2\x98\x83";
        json with_note = message("prior user request\n\n" + prior_note);
        CHECK(server_prompt_projection::remove_working_tail(with_note, prior_note));
        CHECK(with_note.at("content") == "prior user request");

        json array_note = json{{"role", "user"}, {"content", json::array({
                json{{"type", "image_url"}, {"image_url", json{{"url", "data:image/png;base64,AA=="}}}},
                json{{"type", "text"}, {"text", "array request\n\n" + prior_note}}})}};
        CHECK(server_prompt_projection::remove_working_tail(array_note, prior_note));
        CHECK(array_note.at("content").at(0).at("type") == "image_url");
        CHECK(array_note.at("content").at(1).at("text") == "array request");

        json followed_note=message("user request\n\n"+prior_note+"\n\nlate retrieval evidence");
        CHECK(server_prompt_projection::remove_working_tail(followed_note,prior_note));
        CHECK(followed_note.at("content")=="user request\n\nlate retrieval evidence");
        json followed_parts={{"role","user"},{"content",json::array({
            json{{"type","text"},{"text","user request"}},
            json{{"type","text"},{"text","\n\n"+prior_note}},
            json{{"type","text"},{"text","\n\nlate retrieval evidence"}},
            json{{"type","image_url"},{"image_url",json{{"url","data:image/png;base64,AA=="}}}}})}};
        CHECK(server_prompt_projection::remove_working_tail(followed_parts,prior_note));
        CHECK(followed_parts.at("content").size()==3);
        CHECK(followed_parts.at("content").at(0).at("text")=="user request");
        CHECK(followed_parts.at("content").at(1).at("text")=="\n\nlate retrieval evidence");
        CHECK(followed_parts.at("content").at(2).at("type")=="image_url");
        json bare_owned_note=message(prior_note);
        CHECK(server_prompt_projection::remove_trusted_attachment(bare_owned_note,prior_note)==
                server_prompt_projection::attachment_removal::removed);
        CHECK(bare_owned_note.at("content")=="");
        json absent_owned_note=message("client text preserved");
        const json absent_original=absent_owned_note;
        CHECK(server_prompt_projection::remove_trusted_attachment(absent_owned_note,prior_note)==
                server_prompt_projection::attachment_removal::absent);
        CHECK(absent_owned_note==absent_original);
        json ambiguous_owned_note=message("client "+prior_note+" text");
        const json ambiguous_owned_original=ambiguous_owned_note;
        CHECK(server_prompt_projection::remove_trusted_attachment(ambiguous_owned_note,prior_note)==
                server_prompt_projection::attachment_removal::ambiguous);
        CHECK(ambiguous_owned_note==ambiguous_owned_original);
        json ambiguous_note=message("user request\n\n"+prior_note+"\n\n"+prior_note);
        const auto ambiguous_original=ambiguous_note;
        CHECK(!server_prompt_projection::remove_working_tail(ambiguous_note,prior_note));
        CHECK(ambiguous_note==ambiguous_original);

        json mismatch_note = message("user text\n\nother trusted note");
        const json mismatch_original = mismatch_note;
        CHECK(!server_prompt_projection::remove_working_tail(mismatch_note, prior_note));
        CHECK(mismatch_note == mismatch_original);
        json malformed_note = json{{"role", "user"}, {"content", json::array({
                json{{"type", "text"}, {"text", "kept"}}, json{{"type", "image"}}})}};
        const json malformed_original = malformed_note;
        CHECK(!server_prompt_projection::remove_working_tail(malformed_note, prior_note));
        CHECK(malformed_note == malformed_original);

        // The durable working-tail note is bounded at the producer to the same
        // limit the projection consumer enforces. A truncated note keeps an
        // explicit marker naming the archive that holds its exact text and
        // still round-trips through exact removal.
        CHECK(server_prompt_projection::MAX_WORKING_TAIL_NOTE_BYTES == 8192);
        std::string long_note =
                "Runtime-maintained working state (exact archive-backed values available on demand):\n"
                "[[llama-runtime-working-state:v1:" + std::string(64, 'b') + "]]\n"
                "{\"schema\":1,\"exact_state_v2\":{\"projection\":{}}}\n"
                "[RAMPART tail selection: 12 blocks, 900/1200 tokens, priority assigned by the runtime]";
        while (long_note.size() < 19397) {
            long_note += "\n- [critical] working_state_item item-" + std::to_string(long_note.size()) +
                    ": constraint text \xE2\x98\x83 " + std::string(80, 'x');
        }
        const std::string archive_ref = "memory archive auxiliary event working_tail_note_v1 key working-tail-note-v1:" +
                std::string(64, 'a');
        const auto bounded_note = server_prompt_projection::bound_working_tail_note(long_note, archive_ref);
        CHECK(bounded_note.truncated);
        CHECK(!bounded_note.note.empty());
        CHECK(bounded_note.note.size() <= server_prompt_projection::MAX_WORKING_TAIL_NOTE_BYTES);
        CHECK(bounded_note.full_bytes == long_note.size());
        CHECK(bounded_note.omitted == long_note.size() - bounded_note.kept);
        CHECK(long_note.compare(0, bounded_note.kept, bounded_note.note, 0, bounded_note.kept) == 0);
        CHECK(bounded_note.note.find(archive_ref) != std::string::npos);
        CHECK(bounded_note.note.find("truncated") != std::string::npos);
        json truncated_tail = message("prior user request\n\n" + bounded_note.note);
        CHECK(server_prompt_projection::remove_working_tail(truncated_tail, bounded_note.note));
        CHECK(truncated_tail.at("content") == "prior user request");

        const std::string short_note = "short working tail \xE2\x98\x83";
        const auto unchanged_note = server_prompt_projection::bound_working_tail_note(short_note, archive_ref);
        CHECK(!unchanged_note.truncated);
        CHECK(unchanged_note.note == short_note);

        // A cut never splits a multi-byte sequence even when every boundary is
        // mid-character.
        std::string multibyte_note;
        while (multibyte_note.size() < 9000) multibyte_note += "\xE2\x98\x83";
        const auto multibyte_bounded = server_prompt_projection::bound_working_tail_note(multibyte_note, archive_ref);
        CHECK(multibyte_bounded.truncated);
        CHECK(multibyte_bounded.note.size() <= server_prompt_projection::MAX_WORKING_TAIL_NOTE_BYTES);
        CHECK(multibyte_bounded.kept % 3 == 0);
        CHECK(valid_utf8(multibyte_bounded.note.substr(0, multibyte_bounded.kept)));
        CHECK(valid_utf8(bounded_note.note.substr(0, bounded_note.kept)));

        json bounded_attachment = {{"schema", 1}, {"source_id", source_id("aux-", 'd')},
                {"note", bounded_note.note}};
        std::string attachment_error;
        CHECK(server_prompt_projection::valid_working_tail_attachment(bounded_attachment, attachment_error));
        CHECK(attachment_error.empty());
        json oversized_attachment = bounded_attachment;
        oversized_attachment["note"] = long_note;
        CHECK(!server_prompt_projection::valid_working_tail_attachment(oversized_attachment, attachment_error));
        CHECK(!attachment_error.empty());

        // Projection reuse (the second request in the conversation) accepts the
        // producer's bounded attachment instead of rejecting the conversation.
        json saved_with_tail = saved;
        saved_with_tail["working_tail_attachment"] = bounded_attachment;
        auto reused_with_tail = server_prompt_projection::load(saved_with_tail, {raw_a},
                json::array({message("original A")}), prefix_hash, tool_hash);
        CHECK(reused_with_tail.status == load_status::reused);
        CHECK(server_prompt_projection::valid_working_tail_attachment(
                saved_with_tail.at("working_tail_attachment"), attachment_error));
        std::printf("prompt projection checks: %u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
