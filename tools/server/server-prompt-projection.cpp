#include "server-prompt-projection.h"

#include <algorithm>
#include <utility>

#include "common/chat.h"

namespace server_prompt_projection {
namespace {

constexpr size_t MAX_SOURCE_IDS = 65536;
constexpr size_t MAX_SOURCE_ID_BYTES = 128;
constexpr size_t MAX_TOTAL_SOURCE_ID_BYTES = 8u * 1024u * 1024u;

bool valid_sha256(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

bool valid_source_id(const std::string & value) {
    if (value.size() != 68 || (value.compare(0, 4, "evt-") != 0 && value.compare(0, 4, "aux-") != 0)) {
        return false;
    }
    return std::all_of(value.begin() + 4, value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

bool valid_source_id_array(const json & ids, size_t & total_bytes, std::string & error, const char * field) {
    if (!ids.is_array() || ids.size() > MAX_SOURCE_IDS) {
        error = std::string(field) + " must be a bounded source ID array";
        return false;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!ids.at(i).is_string()) {
            error = std::string(field) + " contains a non-string source ID";
            return false;
        }
        const std::string id = ids.at(i).get<std::string>();
        if (id.empty() || id.size() > MAX_SOURCE_ID_BYTES || !valid_source_id(id)) {
            error = std::string(field) + " contains an empty or invalid source ID";
            return false;
        }
        if (id.size() > MAX_TOTAL_SOURCE_ID_BYTES - total_bytes) {
            error = "projection source ID metadata exceeds its bound";
            return false;
        }
        total_bytes += id.size();
    }
    return true;
}

bool optional_hash_matches(const json & saved, const char * field,
        const std::string & expected, std::string & error) {
    if (!saved.contains(field)) return true;
    if (!saved.at(field).is_string()) {
        error = std::string("projection ") + field + " is not a string";
        return false;
    }
    const std::string value = saved.at(field).get<std::string>();
    if (!valid_sha256(value)) {
        error = std::string("projection ") + field + " is not a canonical SHA-256";
        return false;
    }
    if (!expected.empty() && value != expected) {
        error = std::string("projection ") + field + " does not match the pinned request";
        return false;
    }
    return true;
}

bool schema_is_supported(const json & value) {
    // dump() distinguishes integer versions from floats and avoids narrowing
    // large JSON integers through get<int>(). Schema 1 is the deployed legacy
    // shape; schema 2 adds pinned hashes.
    if (!value.is_number_integer()) return false;
    const std::string version = value.dump();
    return version == "1" || version == "2";
}

load_result invalid(std::string error) {
    load_result result;
    result.status = load_status::invalid;
    result.error = std::move(error);
    return result;
}

} // namespace

bool validate_source_ids(const std::vector<std::string> & ids, std::string & error) {
    error.clear();
    size_t total_bytes = 0;
    return valid_source_id_array(json(ids), total_bytes, error, "projection source_ids");
}

namespace {

// Longest prefix of at most `max_bytes` that ends on a UTF-8 boundary.
std::string utf8_prefix(const std::string & text, size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    return text.substr(0, cut);
}

} // namespace

bounded_note bound_working_tail_note(const std::string & note, const std::string & reference) {
    bounded_note result;
    result.full_bytes = note.size();
    if (note.size() <= MAX_WORKING_TAIL_NOTE_BYTES) {
        result.note = note;
        result.kept = note.size();
        return result;
    }
    // The reference is untrusted input from the caller's perspective: cap it so
    // the marker itself can never consume the whole bound.
    std::string ref = reference.empty() ? std::string("the memory archive") : reference;
    if (ref.size() > 512) ref = utf8_prefix(ref, 512);
    size_t keep = MAX_WORKING_TAIL_NOTE_BYTES;
    for (;;) {
        const std::string prefix = utf8_prefix(note, keep);
        const size_t omitted = note.size() - prefix.size();
        const std::string marker = "\n[... working-tail note truncated to the durable " +
                std::to_string(MAX_WORKING_TAIL_NOTE_BYTES) + "-byte bound: " +
                std::to_string(omitted) + " of " + std::to_string(note.size()) +
                " bytes omitted; exact text retained at " + ref + "]";
        if (prefix.size() + marker.size() <= MAX_WORKING_TAIL_NOTE_BYTES) {
            result.note = prefix + marker;
            result.truncated = true;
            result.kept = prefix.size();
            result.omitted = omitted;
            return result;
        }
        const size_t excess = prefix.size() + marker.size() - MAX_WORKING_TAIL_NOTE_BYTES;
        if (prefix.size() <= excess) {
            // The capped marker alone must fit; this is the degenerate floor.
            result.note = utf8_prefix(marker, MAX_WORKING_TAIL_NOTE_BYTES);
            result.truncated = true;
            result.kept = 0;
            result.omitted = note.size();
            return result;
        }
        keep = prefix.size() - excess;
    }
}

bool valid_working_tail_attachment(const json & attachment, std::string & error) {
    error.clear();
    if (!attachment.is_object()) {
        error = "attachment is not an object";
        return false;
    }
    if (!attachment.contains("schema") || !attachment.at("schema").is_number_integer() ||
            attachment.at("schema").get<int64_t>() != 1) {
        error = "attachment schema is not 1";
        return false;
    }
    if (!attachment.contains("note") || !attachment.at("note").is_string()) {
        error = "attachment note is missing or is not a string";
        return false;
    }
    const size_t note_bytes = attachment.at("note").get<std::string>().size();
    if (note_bytes > MAX_WORKING_TAIL_NOTE_BYTES) {
        error = "attachment note is " + std::to_string(note_bytes) + " bytes, above the " +
                std::to_string(MAX_WORKING_TAIL_NOTE_BYTES) + "-byte durable bound";
        return false;
    }
    if (!attachment.contains("source_id") || !attachment.at("source_id").is_string() ||
            attachment.at("source_id").get<std::string>().size() > MAX_WORKING_TAIL_SOURCE_ID_BYTES) {
        error = "attachment source_id is missing, is not a string, or exceeds its bound";
        return false;
    }
    return true;
}

load_result load(const json & saved_projection,
        const std::vector<std::string> & captured_raw_source_ids,
        const json & raw_messages,
        const std::string & expected_prefix_sha256,
        const std::string & expected_tool_manifest_sha256) {
    if (!saved_projection.is_object() || !saved_projection.contains("schema") ||
            !schema_is_supported(saved_projection.at("schema"))) {
        return invalid("projection schema is missing or unsupported");
    }
    if (!saved_projection.contains("raw_source_ids") || !saved_projection.contains("source_ids") ||
            !saved_projection.contains("messages")) {
        return invalid("projection is missing required aligned arrays");
    }
    if (!raw_messages.is_array() || raw_messages.size() != captured_raw_source_ids.size() ||
            raw_messages.size() > MAX_SOURCE_IDS) {
        return invalid("current raw messages and source IDs are not a bounded aligned transcript");
    }
    if (captured_raw_source_ids.empty()) {
        return invalid("current raw transcript has no source IDs");
    }
    if ((!expected_prefix_sha256.empty() && !valid_sha256(expected_prefix_sha256)) ||
            (!expected_tool_manifest_sha256.empty() && !valid_sha256(expected_tool_manifest_sha256))) {
        return invalid("pinned request hash is not a canonical SHA-256");
    }

    std::string error;
    size_t total_bytes = 0;
    for (const auto & id : captured_raw_source_ids) {
        if (id.empty() || id.size() > MAX_SOURCE_ID_BYTES || !valid_source_id(id)) {
            return invalid("current raw transcript contains an empty or invalid source ID");
        }
        if (id.size() > MAX_TOTAL_SOURCE_ID_BYTES - total_bytes) {
            return invalid("current raw source ID metadata exceeds its bound");
        }
        total_bytes += id.size();
    }

    const json & raw_ids = saved_projection.at("raw_source_ids");
    const json & projected_ids = saved_projection.at("source_ids");
    const json & projected_messages = saved_projection.at("messages");
    total_bytes = 0;
    if (!valid_source_id_array(raw_ids, total_bytes, error, "raw_source_ids")) {
        return invalid(std::move(error));
    }
    total_bytes = 0;
    if (!valid_source_id_array(projected_ids, total_bytes, error, "source_ids")) {
        return invalid(std::move(error));
    }
    if (raw_ids.empty()) return invalid("projection raw_source_ids is empty");
    if (!projected_messages.is_array() || projected_messages.size() != projected_ids.size()) {
        return invalid("projection source_ids and messages are not aligned arrays");
    }
    for (size_t i = 0; i < projected_messages.size(); ++i) {
        if (!projected_messages.at(i).is_object()) {
            return invalid("projection messages contains a non-object message");
        }
    }
    for (size_t i = 0; i < raw_messages.size(); ++i) {
        if (!raw_messages.at(i).is_object()) {
            return invalid("current raw transcript contains a non-object message");
        }
    }
    if (saved_projection.contains("compaction_receipt") &&
            !saved_projection.at("compaction_receipt").is_object()) {
        return invalid("projection compaction_receipt is not an object");
    }
    if (saved_projection.at("schema").dump() == "2" &&
            ((!expected_prefix_sha256.empty() && !saved_projection.contains("prefix_sha256")) ||
             (!expected_tool_manifest_sha256.empty() && !saved_projection.contains("tool_manifest_sha256")))) {
        return invalid("schema-2 projection is missing a pinned request hash");
    }
    if (!optional_hash_matches(saved_projection, "prefix_sha256", expected_prefix_sha256, error) ||
            !optional_hash_matches(saved_projection, "tool_manifest_sha256", expected_tool_manifest_sha256, error)) {
        return invalid(std::move(error));
    }

    load_result result;
    result.status = load_status::reused;
    const size_t common = std::min(raw_ids.size(), captured_raw_source_ids.size());
    for (size_t i = 0; i < common; ++i) {
        if (raw_ids.at(i).get<std::string>() != captured_raw_source_ids[i]) {
            result.status = load_status::transcript_mismatch;
            result.first_mismatch = i;
            return result;
        }
    }
    if (raw_ids.size() > captured_raw_source_ids.size()) {
        result.status = load_status::transcript_mismatch;
        result.first_mismatch = captured_raw_source_ids.size();
        return result;
    }
    if (projected_ids.size() > MAX_SOURCE_IDS - (captured_raw_source_ids.size() - raw_ids.size())) {
        return invalid("stitched projection exceeds the source ID bound");
    }

    result.messages = projected_messages;
    result.source_ids.reserve(projected_ids.size() + captured_raw_source_ids.size() - raw_ids.size());
    for (size_t i = 0; i < projected_ids.size(); ++i) {
        result.source_ids.push_back(projected_ids.at(i).get<std::string>());
    }
    for (size_t i = raw_ids.size(); i < raw_messages.size(); ++i) {
        result.messages.push_back(raw_messages.at(i));
        result.source_ids.push_back(captured_raw_source_ids[i]);
        ++result.appended;
    }
    if (result.appended == 0 && saved_projection.contains("compaction_receipt")) {
        result.compaction_receipt = saved_projection.at("compaction_receipt");
    }
    return result;
}

bool visible_suffix(const common_chat_msg & aggregate,
        size_t text_offset, size_t reasoning_offset, json & tail, std::string & error) {
    tail = nullptr;
    error.clear();
    if (!aggregate.content.empty() && !aggregate.content_parts.empty()) {
        error = "visible aggregate mixes plain content and typed parts"; return false;
    }
    std::string aggregate_text = aggregate.content;
    for (const auto & part : aggregate.content_parts) {
        if (part.type != "text" || !part.name.empty() || part.text.size() > aggregate_text.max_size() - aggregate_text.size()) {
            error = "visible aggregate contains unsupported typed content"; return false;
        }
        aggregate_text += part.text; // exact stream order; no synthetic separator
    }
    if (text_offset > aggregate_text.size() || reasoning_offset > aggregate.reasoning_content.size()) {
        error = "visible archive projection frontier exceeds the streamed aggregate";
        return false;
    }
    const std::string text = aggregate_text.substr(text_offset);
    const std::string reasoning = aggregate.reasoning_content.substr(reasoning_offset);
    if (text.empty() && reasoning.empty()) return true;
    tail = json{{"role", "assistant"}, {"content", text}};
    if (!reasoning.empty()) tail["reasoning_content"] = reasoning;
    return true;
}

bool remove_working_tail(json & message, const std::string & expected_note) {
    if (!message.is_object() || !message.contains("content") || expected_note.empty() ||
            expected_note.size() > std::string().max_size() - 2) {
        return false;
    }

    const std::string suffix = std::string("\n\n") + expected_note;
    json replacement = message;
    json * content = &replacement["content"];
    size_t matches=0, selected_part=0, selected_offset=0;
    const auto inspect = [&](const std::string & value, size_t part) {
        size_t from=0;
        while (from<value.size()) {
            const auto at=value.find(suffix,from);
            if(at==std::string::npos)break;
            ++matches;selected_part=part;selected_offset=at;
            if(matches>1)break;
            from=at+1;
        }
    };
    if (content->is_string()) {
        std::string value = content->get<std::string>();
        inspect(value,0);
        if(matches!=1)return false;
        value.erase(selected_offset,suffix.size());
        *content = std::move(value);
        message = std::move(replacement);
        return true;
    }
    if (!content->is_array() || content->empty()) return false;
    for(size_t i=0;i<content->size();++i) {
        const auto & part=content->at(i);
        if(!part.is_object() || !part.contains("type") || !part.at("type").is_string())return false;
        if(part.at("type").get<std::string>()!="text")continue;
        if(!part.contains("text") || !part.at("text").is_string())return false;
        inspect(part.at("text").get<std::string>(),i);
        if(matches>1)return false;
    }
    if(matches!=1)return false;
    auto & part=content->at(selected_part);
    auto value=part.at("text").get<std::string>();
    value.erase(selected_offset,suffix.size());
    if(value.empty() && part.size()==2)content->erase(selected_part);
    else part["text"]=std::move(value);
    message = std::move(replacement);
    return true;
}

attachment_removal remove_trusted_attachment(json & message, const std::string & expected_note) {
    if (!message.is_object() || expected_note.empty()) return attachment_removal::ambiguous;
    if (!message.contains("content") || message.at("content").is_null()) return attachment_removal::absent;
    auto & content = message["content"];
    auto occurrences = [&](const std::string & value) {
        size_t count = 0, from = 0;
        while (from < value.size()) {
            const auto at = value.find(expected_note, from);
            if (at == std::string::npos) break;
            if (++count > 1) break;
            from = at + 1;
        }
        return count;
    };
    if (content.is_string()) {
        const std::string value = content.get<std::string>();
        const size_t count = occurrences(value);
        if (count == 0) return attachment_removal::absent;
        if (count > 1) return attachment_removal::ambiguous;
        if (value == expected_note) { content = ""; return attachment_removal::removed; }
        if (remove_working_tail(message, expected_note)) return attachment_removal::removed;
        return attachment_removal::ambiguous;
    }
    if (content.is_array()) {
        size_t mentions = 0;
        for (const auto & part : content) {
            if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) return attachment_removal::ambiguous;
            if (part.at("type").get<std::string>() != "text") continue;
            if (!part.contains("text") || !part.at("text").is_string()) return attachment_removal::ambiguous;
            const std::string value = part.at("text").get<std::string>();
            mentions += occurrences(value);
            if (mentions > 1) return attachment_removal::ambiguous;
        }
        if (mentions == 0) return attachment_removal::absent;
        if (remove_working_tail(message, expected_note)) return attachment_removal::removed;
        for (size_t i = 0; i < content.size(); ++i) {
            const auto & part = content.at(i);
            if (!part.is_object() || part.at("type").get<std::string>() != "text" ||
                    part.at("text").get<std::string>() != expected_note) continue;
            if (part.size() == 2) content.erase(i);
            else content.at(i)["text"] = "";
            return attachment_removal::removed;
        }
        return attachment_removal::ambiguous;
    }
    return attachment_removal::ambiguous;
}

} // namespace server_prompt_projection
