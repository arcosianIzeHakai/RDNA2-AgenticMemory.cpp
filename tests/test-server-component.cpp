#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-context.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../tools/server/server-task.h"
#include "../tools/server/server-tools.h"
#include "../tools/server/server-mcp.h"
#include "../tools/server/server-cpu-models.h"
#include "../tools/server/server-visual-consumption.h"
#include "../tools/server/server-visual-receipt.h"
#include "../tools/server/server-delegated-router.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_storage_accounting(testing & t) {
    using plan = server_tokens::storage_accounting;
    auto check_roundtrip = [&](server_tokens & source, bool media) {
        plan save, load;
        t.assert_true("save query", source.query_storage_accounting(save));
        auto bounded = source.serialize_bounded();
        t.assert_true("wire compatibility", bounded == source.serialize());
        t.assert_equal("exact serialized bytes", bounded.size(), save.serialized_bytes);
        t.assert_equal("exact packed bytes", bounded.size(), save.packed_bytes);
        t.assert_true("save allocations charged", save.serialize_peak_bytes >= 2 * bounded.size());
        t.assert_true("load query", server_tokens::query_deserialize_accounting(bounded.data(), bounded.size(), media, load));
        t.assert_equal("token count", source.size(), load.token_count);
        t.assert_equal("ticket composition", load.decode_peak_bytes,
            load.packed_allocation_bytes + load.decode_additional_peak_bytes);
        t.assert_true("retained accounted", load.decode_peak_bytes >= load.decoded_retained_bytes);
        llama_tokens packed(bounded.size() / sizeof(llama_token));
        std::memcpy(packed.data(), bounded.data(), bounded.size());
        auto restored = server_tokens::deserialize(packed, media);
        t.assert_true("decoded wire unchanged", restored.serialize() == bounded);
        t.assert_true("decoded hashes unchanged", restored.get_prefix_hashes() == source.get_prefix_hashes());
        t.assert_true("small save envelope rejects", !source.query_storage_accounting(save, bounded.size() - 1));
        t.assert_true("small load envelope rejects", !server_tokens::query_deserialize_accounting(bounded.data(), bounded.size(), media, load, bounded.size() - 1));
        auto bad = bounded;
        uint32_t huge = UINT32_MAX;
        std::memcpy(bad.data() + 8, &huge, sizeof(huge));
        t.assert_true("inflated token count rejects", !server_tokens::query_deserialize_accounting(bad.data(), bad.size(), media, load));
        bad = bounded; bad.resize(bad.size() + 4, 0);
        t.assert_true("trailing words reject", !server_tokens::query_deserialize_accounting(bad.data(), bad.size(), media, load));
        bad = bounded; bad[4] = 99;
        t.assert_true("unknown version rejects", !server_tokens::query_deserialize_accounting(bad.data(), bad.size(), media, load));
        t.assert_true("unaligned input rejects", !server_tokens::query_deserialize_accounting(bounded.data(), bounded.size() - 1, media, load));
    };
    server_tokens empty(llama_tokens{}, false);
    check_roundtrip(empty, false);
    server_tokens text(llama_tokens(1025, 7), false);
    check_roundtrip(text, false);
    plan load;
    llama_tokens legacy{1,2,3};
    t.assert_true("legacy accounting", server_tokens::query_deserialize_accounting(
        reinterpret_cast<const char *>(legacy.data()), legacy.size()*sizeof(llama_token), false, load));
    t.assert_equal("legacy count", legacy.size(), load.token_count);
    t.assert_true("fixed 16MiB cap cannot be raised", !server_tokens::query_deserialize_accounting(
        reinterpret_cast<const char *>(legacy.data()), server_tokens::storage_envelope_limit + 4, false, load, SIZE_MAX));
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    for (size_t i=0; i<2; ++i) {
        size_t size=0, old_size=0, written=0;
        t.assert_equal("nonallocating media size", 0, mtmd_input_chunk_save_size(chunks[i], &size));
        t.assert_equal("ordinary media size", 0, mtmd_input_chunk_save(chunks[i], nullptr, 0, &old_size));
        t.assert_equal("same media size", old_size, size);
        std::vector<char> direct(size), ordinary(size);
        t.assert_equal("direct media write", 0, mtmd_input_chunk_save_to_buffer(chunks[i], direct.data(), size, &written));
        t.assert_equal("ordinary media write", 0, mtmd_input_chunk_save(chunks[i], ordinary.data(), size, &old_size));
        t.assert_true("media bytes unchanged", direct == ordinary);
        mtmd_input_chunk_memory memory{};
        t.assert_equal("media structural accounting", 0, mtmd_input_chunk_load_accounting(direct.data(), direct.size(), &memory));
        t.assert_equal("media exact serialized bytes", uint64_t(size), memory.serialized_bytes);
        t.assert_true("media private allocations charged", memory.decoded_heap_bytes > 0);
        t.assert_true("short media rejects", mtmd_input_chunk_load_accounting(direct.data(), direct.size()-1, &memory) != 0);
        t.assert_true("small destination rejects", mtmd_input_chunk_save_to_buffer(chunks[i], direct.data(), size-1, &written) != 0);
        direct.push_back(0);
        t.assert_true("media trailing byte rejects", mtmd_input_chunk_load_accounting(direct.data(), direct.size(), &memory) != 0);
    }
    server_tokens media(llama_tokens(60, 8), true);
    media.push_back(chunks[1]); media.insert(llama_tokens(130, 9));
    check_roundtrip(media, true);
    auto data=media.serialize_bounded();
    t.assert_true("media requires capability", !server_tokens::query_deserialize_accounting(data.data(), data.size(), false, load));
    uint32_t invalid_key=UINT32_MAX;
    std::memcpy(data.data()+16+media.size()*sizeof(llama_token), &invalid_key, sizeof(invalid_key));
    t.assert_true("out of range media key rejects", !server_tokens::query_deserialize_accounting(data.data(), data.size(), true, load));
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_prefix_hashes(testing & t) {
    const size_t n_blk = server_tokens::hash_block_size;

    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(3 * n_blk + 10), false);
        t.assert_equal("full blocks only", (size_t) 3, a.get_prefix_hashes().size());
        t.assert_equal("same tokens", 3 * n_blk, a.get_common_prefix_lower(a.clone().get_prefix_hashes()));
        t.assert_equal("no hashes",   (size_t) 0, a.get_common_prefix_lower({}));

        // the exact value is 2 * n_blk + 5
        llama_tokens toks = make_tokens(3 * n_blk + 10);
        toks[2 * n_blk + 5] = 7;
        server_tokens b(toks, false);
        t.assert_equal("diverge in block 2", 2 * n_blk, a.get_common_prefix_lower(b.get_prefix_hashes()));
        t.assert_equal("exact, diverge in block 2", 2 * n_blk + 5, a.get_common_prefix(b));
        t.assert_equal("exact, same tokens",        3 * n_blk + 10, a.get_common_prefix(a.clone()));
        t.assert_equal("b is shorter",       1 * n_blk, a.get_common_prefix_lower(server_tokens(make_tokens(n_blk + 3), false).get_prefix_hashes()));

        toks[0] = 7;
        t.assert_equal("diverge in block 0", (size_t) 0, a.get_common_prefix_lower(server_tokens(toks, false).get_prefix_hashes()));
    }

    {
        server_tokens a(make_tokens(3 * n_blk), false);
        const auto hashes = a.get_prefix_hashes();

        server_tokens b = a.clone();
        b.set_token(n_blk + 1, 7);
        t.assert_equal("set_token", n_blk, b.get_common_prefix_lower(hashes));

        b = a.clone();
        b.keep_first(n_blk + 1);
        for (size_t i = n_blk + 1; i < 3 * n_blk; i++) {
            b.push_back(7);
        }
        t.assert_equal("keep_first + push_back", n_blk, b.get_common_prefix_lower(hashes));

        b.clear();
        t.assert_equal("clear", (size_t) 0, b.get_prefix_hashes().size());
    }

    {
        // the image chunk starts in block 0 and ends in a later block
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = n_blk - 4;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image is longer than a block", n_image > n_blk);
        t.assert_equal("exact value", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("block ends inside the image", i_image, a.get_common_prefix_lower(make_mtmd(true, 2).get_prefix_hashes()));
        t.assert_equal("text in place of the image",  (size_t) 0, a.get_common_prefix_lower(make_mtmd(false, 1).get_prefix_hashes()));
    }
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("storage_accounting", test_server_tokens_storage_accounting);
    t.test("clone",         test_server_tokens_clone);
    t.test("prefix_hashes", test_server_tokens_prefix_hashes);
}

static void test_runtime_archive_followup_choice(testing & t) {
    const json client_body = {
        {"tool_choice", {{"type", "function"}, {"function", {{"name", "archive_get"}}}}},
        {"tools", json::array({
            {{"type", "function"}, {"function", {{"name", "archive_get"}}}},
            {{"type", "function"}, {"function", {{"name", "client_file_tool"}}}}
        })},
        {"messages", json::array({{{"role", "user"}, {"content", "retrieve source"}}})},
        {"temperature", 0.25}
    };
    const json followup = server_context_detail::body_for_runtime_archive_followup(client_body);

    t.assert_equal("follow-up tool choice", std::string("auto"), followup.at("tool_choice").get<std::string>());
    t.assert_equal("runtime and client tool schemas preserved", client_body.at("tools").dump(), followup.at("tools").dump());
    t.assert_equal("messages preserved", client_body.at("messages").dump(), followup.at("messages").dump());
    t.assert_equal("other request options preserved", client_body.at("temperature").dump(), followup.at("temperature").dump());
    t.assert_true("client body is unchanged", client_body.at("tool_choice").is_object());
}

static void test_runtime_archive_followup_repairs_malformed_arguments(testing & t) {
    const std::string malformed = R"args({"source_id":"evt-test","text_offset":0,"max_bytes":2048)args";
    const json assistant_message = {
        {"role", "assistant"},
        {"tool_calls", json::array({
            {{"id", "internal-bad"}, {"type", "function"},
             {"function", {{"name", "archive_get"}, {"arguments", malformed}}}},
            {{"id", "client-call"}, {"type", "function"},
             {"function", {{"name", "client_file_tool"}, {"arguments", malformed}}}}
        })}
    };

    const json followup = server_context_detail::normalize_runtime_archive_tool_arguments_for_followup(assistant_message);
    t.assert_equal("raw malformed arguments remain available for journaling",
            malformed, assistant_message.at("tool_calls").at(0).at("function").at("arguments").get<std::string>());
    t.assert_equal("internal archive call is valid JSON for the next prompt",
            std::string("{}"), followup.at("tool_calls").at(0).at("function").at("arguments").get<std::string>());
    t.assert_equal("external client call is unchanged",
            malformed, followup.at("tool_calls").at(1).at("function").at("arguments").get<std::string>());
    bool parses_as_object = false;
    try {
        parses_as_object = json::parse(followup.at("tool_calls").at(0).at("function").at("arguments").get<std::string>()).is_object();
    } catch (...) {}
    t.assert_true("repaired internal arguments survive chat argument parsing", parses_as_object);

    const std::string valid_arguments = "{ \"text_offset\" : 0, \"source_id\" : \"evt-test\" }";
    json valid_message = assistant_message;
    valid_message["tool_calls"][0]["function"]["arguments"] = valid_arguments;
    const json valid_followup = server_context_detail::normalize_runtime_archive_tool_arguments_for_followup(valid_message);
    t.assert_equal("valid internal arguments retain original whitespace and key order", valid_arguments,
            valid_followup.at("tool_calls").at(0).at("function").at("arguments").get<std::string>());
    valid_message["tool_calls"][0]["function"]["arguments"] = json{{"source_id", "evt-test"}};
    const json object_followup = server_context_detail::normalize_runtime_archive_tool_arguments_for_followup(valid_message);
    t.assert_true("valid object-valued arguments are unchanged", object_followup == valid_message);
    for (const auto & invalid : {json("[]"), json("null"), json(42), json(nullptr)}) {
        valid_message["tool_calls"][0]["function"]["arguments"] = invalid;
        const json repaired = server_context_detail::normalize_runtime_archive_tool_arguments_for_followup(valid_message);
        t.assert_equal("non-object internal arguments become valid empty objects", std::string("{}"),
                repaired.at("tool_calls").at(0).at("function").at("arguments").get<std::string>());
    }
}

static void test_document_worker_evidence_is_not_discarded(testing & t) {
    const json response = {{"choices", json::array({{{"message", {
            {"role", "assistant"}, {"content", "Exact fact: 913704"},
            {"reasoning_content", "Source evidence checked."}}}}})}};
    auto wrap = [](int status, const std::string & raw, bool cancelled = false) {
        return json({{"http_status", status}, {"raw_response", raw}, {"cancelled", cancelled}}).dump();
    };
    const std::string raw = response.dump();
    const json accepted = server_context_detail::classify_document_worker_response(wrap(200, raw));
    t.assert_equal("worker note decoded", std::string("Exact fact: 913704"), accepted.at("note").get<std::string>());
    t.assert_equal("full response including reasoning retained", raw, accepted.at("raw_response").get<std::string>());
    t.assert_true("accepted text has no structural error", accepted.at("error").get<std::string>().empty());

    const json cancelled = server_context_detail::classify_document_worker_response(wrap(200, raw, true));
    t.assert_true("cancellation is preserved for caller to journal before stopping", cancelled.at("cancelled").get<bool>());
    t.assert_equal("cancelled response evidence remains intact", raw, cancelled.at("raw_response").get<std::string>());

    for (const auto & item : std::vector<std::pair<int, std::string>>{
            {503, "unavailable: detailed worker failure"}, {200, "{incomplete"}, {200, "{}"},
            {200, R"({"choices":[{"message":{"content":"","reasoning_content":"partial reasoning survives"}}]})"},
            {200, R"({"choices":[{"message":{"content":null}}]})"},
            {200, R"({"choices":[{"message":{"content":"bad call","tool_calls":[{"id":"x"}]}}]})"},
            {200, R"({"choices":[{"message":{"content":[{"type":"image_url","image_url":{"url":"fixture"}}]}}]})"}}) {
        const json rejected = server_context_detail::classify_document_worker_response(wrap(item.first, item.second));
        t.assert_equal("rejected response raw bytes retained", item.second, rejected.at("raw_response").get<std::string>());
        t.assert_true("rejected response has actionable classification", !rejected.at("error").get<std::string>().empty());
    }
    const std::string malformed_envelope = "not an envelope";
    const json malformed = server_context_detail::classify_document_worker_response(malformed_envelope);
    t.assert_equal("malformed callback return is retained", malformed_envelope,
            malformed.at("raw_worker_return").get<std::string>());
    t.assert_true("malformed callback is classified", !malformed.at("error").get<std::string>().empty());
}

static void test_archive_citation_extraction(testing & t) {
    const std::string event = "evt-" + std::string(64, 'a');
    const std::string aux = "aux-" + std::string(64, 'f');
    const auto ids = server_context_detail::cited_archive_sources(
            "UTF-8 reference: \xc3\xa9 [" + event + "] duplicate `" + event + "`; (" + aux + ")");
    t.assert_equal("citations deduplicate", size_t(2), ids.size());
    t.assert_equal("event citation exact bytes", event, ids.at(0));
    t.assert_equal("auxiliary citation exact bytes", aux, ids.at(1));
    t.assert_true("ordinary prose contains no citations", server_context_detail::cited_archive_sources("no citations here").empty());
    const auto malformed = server_context_detail::cited_archive_sources("EVT-ABC evt-short " + event + "z");
    t.assert_equal("malformed citations are not silently omitted", size_t(3), malformed.size());
    t.assert_equal("case is preserved for integrity classifier", std::string("EVT-ABC"), malformed.at(0));
    t.assert_true("overlong citation is not shortened to a valid ID", malformed.at(2) != event);
    const json hidden = {{"content", "No visible citation."}, {"reasoning_content", event},
            {"tool_calls", json::array({{{"function", {{"name", "archive_get"}, {"arguments", aux}}}}})}};
    t.assert_true("hidden reasoning and tool arguments are not visible citations",
            server_context_detail::visible_archive_citations(hidden).empty());
    const json visible = {{"content", json::array({{{"type", "text"}, {"text", event}},
            {{"type", "output_text"}, {"text", aux}}, {{"type", "image_url"}, {"url", event}}})}};
    const auto visible_ids = server_context_detail::visible_archive_citations(visible);
    t.assert_equal("only visible text parts scanned", size_t(2), visible_ids.size());
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int value = i;
                p.write(std::move(value));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_response
//

static void test_server_response_terminate(testing & t) {
    auto is_unavailable = [](const server_task_result_ptr & res) {
        const auto * err = dynamic_cast<const server_task_result_error *>(res.get());
        return err != nullptr && err->err_type == ERROR_TYPE_UNAVAILABLE;
    };
    auto post_completion = [](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    };
    auto stop_now = []() { return true; };

    server_queue    queue_tasks;
    server_response queue_results;

    // task loop is not running, so no result will ever be sent
    server_response_reader rd(queue_tasks, queue_results, 1);
    post_completion(rd);
    queue_results.terminate();
    t.assert_true("waiting reader gets an error", is_unavailable(rd.next(stop_now)));

    server_response_reader rd_late(queue_tasks, queue_results, 1);
    post_completion(rd_late);
    t.assert_true("reader added later gets an error", is_unavailable(rd_late.next(stop_now)));
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context::parse_state: "images" and "audio" are aliases of "files"
//

static void test_decision_media_fields(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_CLEF_OMNI;

    // only base64-decoded, the media itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";
    const std::string audio = "data:audio/wav;base64,AQID";

    std::vector<raw_buffer> files;
    ctx.parse_state({{"state", "x"}, {"audio", json::array({audio})}}, files);
    t.assert_equal("audio is read", (size_t) 1, files.size());
    t.assert_true("audio content", files[0] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"files", json::array({image})}, {"images", json::array({image})}, {"audio", json::array({audio})}}, files);
    t.assert_equal("all fields are read", (size_t) 3, files.size());
    t.assert_true("audio after files and images", files[2] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"audio", nullptr}}, files);
    t.assert_true("null audio", files.empty());

    std::string error;
    try {
        ctx.parse_state({{"state", "x"}, {"audio", audio}}, files);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("audio must be an array: " + error, error.find("\"audio\" must be an array") != std::string::npos);
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

//
// server_decision_context: the joint head reads media grouped by kind (images, then audio, then video)
//

static std::vector<uint8_t> make_wav_16khz(size_t n_samples) {
    std::vector<uint8_t> b(44 + 2 * n_samples, 0);
    const auto put32 = [&](size_t o, uint32_t v) { b[o] = v; b[o + 1] = v >> 8; b[o + 2] = v >> 16; b[o + 3] = v >> 24; };
    const auto put16 = [&](size_t o, uint16_t v) { b[o] = v; b[o + 1] = v >> 8; };
    memcpy(b.data(),      "RIFF", 4);
    put32(4,  36 + (uint32_t) (2 * n_samples));
    memcpy(b.data() +  8, "WAVEfmt ", 8);
    put32(16, 16);             // fmt chunk size
    put16(20, 1);              // PCM
    put16(22, 1);              // channels
    put32(24, 16000);          // sample rate
    put32(28, 16000 * 2);      // byte rate
    put16(32, 2);              // block align
    put16(34, 16);             // bits per sample
    memcpy(b.data() + 36, "data", 4);
    put32(40, (uint32_t) (2 * n_samples));
    return b;
}

static void test_decision_media_order(testing & t) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();

    const std::vector<uint8_t> png = { // a 1x1 grayscale PNG
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
        0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    };
    const raw_buffer image   = png;
    const raw_buffer audio_a = make_wav_16khz(16);
    const raw_buffer audio_b = make_wav_16khz(32);

    // the detector recognizes the buffers, so the test exercises the real grouping
    mtmd_helper_media_meta meta;
    t.assert_true("image detected", mtmd_helper_get_media_meta(image.data(),   image.size(),   opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE);
    t.assert_true("audio detected", mtmd_helper_get_media_meta(audio_a.data(), audio_a.size(), opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO);

    // images come first even when the request lists audio first
    const std::vector<raw_buffer> grouped = decision_order_media({audio_a, image}, opt);
    t.assert_equal("count", (size_t) 2, grouped.size());
    t.assert_true("image first", grouped[0] == image);
    t.assert_true("audio last",  grouped[1] == audio_a);

    // the order within a kind is kept
    const std::vector<raw_buffer> stable = decision_order_media({audio_b, image, audio_a}, opt);
    t.assert_equal("stable count", (size_t) 3, stable.size());
    t.assert_true("stable image first", stable[0] == image);
    t.assert_true("stable audio order", stable[1] == audio_b && stable[2] == audio_a);

    // a decoder that reads any buffer as a video, the built-in one needs ffmpeg
    static int decoder_state = 0;
    mtmd_helper_video_decoder decoder = {};
    decoder.open = [](void *, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) -> void * {
        *info = {16, 16, 2.0f, 4, 2.0f};
        return &decoder_state;
    };
    decoder.read_frame = [](void *, unsigned char *, uint32_t, uint32_t) { return false; };
    decoder.close      = [](void *) {};

    mtmd_helper_init_opt opt_video = opt;
    opt_video.video_params.decoder = &decoder;

    const raw_buffer video = {'v', 'i', 'd', 'e', 'o'};
    t.assert_true("video detected", mtmd_helper_get_media_meta(video.data(), video.size(), opt_video, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);

    const std::vector<raw_buffer> with_video = decision_order_media({video, audio_a, image}, opt_video);
    t.assert_true("video last", with_video.size() == 3 && with_video[0] == image && with_video[1] == audio_a && with_video[2] == video);

    // cloudflare-clef-omni
    std::string error;
    try {
        decision_order_media({image, video}, opt_video, false);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("video rejected: " + error, error.find("video input is not supported") != std::string::npos);
    t.assert_equal("no video, nothing rejected", (size_t) 2, decision_order_media({audio_a, image}, opt_video, false).size());
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_schema_grammar_and_logit_bias_projection(testing & t) {
    common_params params_base;
    const json schema = {
        {"type", "object"},
        {"properties", {{"status", {{"type", "string"}, {"enum", json::array({"ready", "blocked"})}}}}},
        {"required", json::array({"status"})},
        {"additionalProperties", false},
    };
    const auto parsed = server_schema::eval_llama_cmpl_schema(
            nullptr, params_base, {}, json{{"json_schema", schema}});
    t.assert_true("json_schema selects output-format grammar",
            parsed.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT);
    t.assert_true("json_schema produces a non-empty grammar",
            !common_grammar_value(parsed.sampling.grammar).empty());

    const auto schema_precedence = server_schema::eval_llama_cmpl_schema(
            nullptr, params_base, {}, json{{"json_schema", schema}, {"grammar", "root ::= \"manual\""}});
    t.assert_true("json_schema wins over a simultaneously supplied grammar",
            schema_precedence.sampling.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
            common_grammar_value(schema_precedence.sampling.grammar) != "root ::= \"manual\"");

    task_params projected;
    llama_logit_bias banned{};
    banned.token = 17;
    banned.bias = -INFINITY;
    projected.sampling.logit_bias.push_back(banned);
    const auto json = projected.to_json();
    t.assert_true("task projection retains token ban",
            json.at("logit_bias").is_array() && json.at("logit_bias").size() == 1 &&
            json.at("logit_bias").at(0).at("token") == 17 &&
            std::isinf(json.at("logit_bias").at(0).at("bias").get<double>()) &&
            json.at("logit_bias").at(0).at("bias").get<double>() < 0.0);
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_anthropic_text_content(testing & t) {
    auto convert = [](const char * role, const json & content) {
        return server_chat_convert_anthropic_to_oai({
            {"messages", json::array({{{"role", role}, {"content", content}}})}
        }).at("messages");
    };
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};

    t.test("single_text", [&](testing & t) {
        for (const char * role : {"system", "user", "assistant"}) {
            for (const char * text : {"# Environment\nKeep this prefix unchanged.", ""}) {
                json block = {{"type", "text"}, {"text", text}};
                const json expected = convert(role, text);
                t.assert_equal("plain block", expected.dump(), convert(role, json::array({block})).dump());
                block["cache_control"] = cache_control;
                t.assert_equal("cached block", expected.dump(), convert(role, json::array({block})).dump());
            }
        }
    });

    t.test("system_parameter", [&](testing & t) {
        json body = {{"system", "Environment"}, {"messages", json::array({{{"role", "user"}, {"content", "Hello"}}})}};
        const json expected = server_chat_convert_anthropic_to_oai(body);
        body["system"] = json::array({{{"type", "text"}, {"text", "Environment"}, {"cache_control", cache_control}}});
        t.assert_equal("system block", expected.dump(), server_chat_convert_anthropic_to_oai(body).dump());
    });

    t.test("multipart_text", [&](testing & t) {
        const json expected = json::array({
            {{"type", "text"}, {"text", "First"}},
            {{"type", "text"}, {"text", "Second"}}
        });
        json content = expected;
        content[0]["cache_control"] = cache_control;
        content[1]["cache_control"] = cache_control;
        const json messages = convert("user", content);
        t.assert_equal("parts preserved without metadata", expected.dump(), messages.at(0).at("content").dump());
    });

    t.test("image", [&](testing & t) {
        const json image = {{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/image.png"}}}};
        const json expected_image = {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/image.png"}}}};
        const json text = {{"type", "text"}, {"text", "Describe this"}};
        json cached_text = text;
        cached_text["cache_control"] = cache_control;
        const json messages = convert("user", json::array({cached_text, image}));
        t.assert_equal("text and image preserved", json::array({text, expected_image}).dump(), messages.at(0).at("content").dump());
        const json image_only = convert("user", json::array({image}));
        t.assert_equal("single image stays an array", json::array({expected_image}).dump(), image_only.at(0).at("content").dump());
    });

    t.test("thinking_and_tool_use", [&](testing & t) {
        const json messages = convert("assistant", json::array({
            {{"type", "thinking"}, {"thinking", "Check the weather"}},
            {{"type", "text"}, {"text", "Looking it up"}, {"cache_control", cache_control}},
            {{"type", "tool_use"}, {"id", "call_1"}, {"name", "weather"}, {"input", {{"city", "Chicago"}}}}
        }));
        const json expected = json::array({{
            {"role", "assistant"},
            {"content", "Looking it up"},
            {"reasoning_content", "Check the weather"},
            {"tool_calls", json::array({{
                {"id", "call_1"}, {"type", "function"},
                {"function", {{"name", "weather"}, {"arguments", "{\"city\":\"Chicago\"}"}}}
            }})}
        }});
        t.assert_equal("one assistant message", expected.size(), messages.size());
        for (const char * field : {"role", "content", "reasoning_content", "tool_calls"}) {
            t.assert_equal(field, expected.at(0).at(field).dump(), messages.at(0).at(field).dump());
        }
    });
}

static void test_responses_tool_choice(testing & t) {
    const json schema = {
        {"type", "object"},
        {"properties", {{"query", {{"type", "string"}, {"minLength", 1}}}}},
        {"required", json::array({"query"})},
        {"additionalProperties", false},
    };
    auto convert = [&](const json & tool_choice) {
        return server_chat_convert_responses_to_chatcmpl({
            {"input", "Call the selected function."},
            {"tools", json::array({{{"type", "function"}, {"name", "archive_search"},
                {"description", "Search durable archive evidence."}, {"parameters", schema}}})},
            {"tool_choice", tool_choice},
        });
    };

    t.test("standard_named_function", [&](testing & t) {
        const json converted = convert({{"type", "function"}, {"name", "archive_search"}});
        t.assert_equal("normalized choice type", std::string("function"),
                converted.at("tool_choice").at("type").get<std::string>());
        t.assert_equal("normalized name", std::string("archive_search"),
                converted.at("tool_choice").at("function").at("name").get<std::string>());
        t.assert_equal("complete function schema preserved", schema.dump(),
                converted.at("tools").at(0).at("function").at("parameters").dump());
    });

    t.test("responses_strict_metadata", [&](testing & t) {
        json response_tool = {{"type", "function"}, {"name", "archive_search"},
                {"description", "Search durable archive evidence."}, {"parameters", schema}};
        const json absent = server_chat_convert_responses_tools(json::array({response_tool}));
        t.assert_true("missing strict stays absent", !absent.at(0).at("function").contains("strict"));
        t.assert_equal("schema preserved without strict", schema.dump(),
                absent.at(0).at("function").at("parameters").dump());

        for (const bool strict : {false, true}) {
            response_tool["strict"] = strict;
            const json converted = server_chat_convert_responses_tools(json::array({response_tool}));
            t.assert_equal(strict ? "explicit strict true preserved" : "explicit strict false preserved",
                    strict, converted.at(0).at("function").at("strict").get<bool>());
            t.assert_equal("explicit strict leaves schema unchanged", schema.dump(),
                    converted.at(0).at("function").at("parameters").dump());
        }
    });

    t.test("string_modes_preserved", [&](testing & t) {
        for (const char * mode : {"auto", "none", "required"}) {
            const json converted = convert(mode);
            t.assert_equal(mode, std::string(mode), converted.at("tool_choice").get<std::string>());
        }
    });

    t.test("object_modes_normalized", [&](testing & t) {
        for (const char * mode : {"auto", "none", "required"}) {
            const json converted = convert({{"type", mode}});
            t.assert_equal(mode, std::string(mode), converted.at("tool_choice").get<std::string>());
        }
    });

    t.test("flat_allowed_tools_normalized", [&](testing & t) {
        const json converted = convert({{"type", "allowed_tools"}, {"mode", "required"},
                {"tools", json::array({{{"type", "function"}, {"name", "archive_search"}}})}});
        const json normalized = converted.at("tool_choice");
        t.assert_equal("mode preserved", std::string("required"),
                normalized.at("allowed_tools").at("mode").get<std::string>());
        t.assert_equal("name nested for shared parser", std::string("archive_search"),
                normalized.at("allowed_tools").at("tools").at(0).at("function").at("name").get<std::string>());
    });

    t.test("chat_shape_compatibility", [&](testing & t) {
        const json converted = convert({{"type", "function"},
                {"function", {{"name", "archive_search"}}}});
        t.assert_equal("legacy nested name", std::string("archive_search"),
                converted.at("tool_choice").at("function").at("name").get<std::string>());
    });

    t.test("malformed_named_choices_rejected", [&](testing & t) {
        for (const json bad : {
                json{{"type", "function"}},
                json{{"type", "function"}, {"name", ""}},
                json{{"type", "function"}, {"name", 7}},
                json{{"type", "browser"}, {"name", "archive_search"}},
                json{{"type", "allowed_tools"}},
                json{{"type", "allowed_tools"}, {"mode", "required"}, {"tools", json::array({{{"type", "browser"}, {"name", "archive_search"}}})}},
                json{{"type", "allowed_tools"}, {"mode", "required"}, {"tools", json::array({{{"type", "function"}, {"name", ""}}})}},
                json(7), json("sometimes")}) {
            bool thrown = false;
            std::string message;
            try { (void) convert(bad); }
            catch (const std::exception & e) { thrown = true; message = e.what(); }
            t.assert_true("malformed choice rejected", thrown);
            t.assert_true("actionable tool_choice diagnostic", message.find("tool_choice") != std::string::npos);
        }
    });
}

static void test_tool_arguments_complete_before_dispatch(testing & t) {
    const std::string raw = R"({ "text" : "quote \" and \\ slash", "n" : 1 })";
    server_task_result_cmpl_final result;
    result.is_updated = true;
    result.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
    result.stream = true;
    result.oaicompat_msg.tool_calls.push_back({"echo", raw, "call_raw_bytes"});
    const json events = result.to_json();

    bool preserved = false;
    for (const auto & event : events) {
        if (event.value("event", std::string()) == "response.function_call_arguments.done") {
            preserved = event.at("data").at("arguments").get<std::string>() == raw;
        }
    }
    t.assert_true("completed argument event preserves exact bytes", preserved);

    common_chat_msg_diff ready;
    ready.tool_call_index = 0;
    ready.tool_call_complete = true;
    const json ready_delta = server_chat_msg_diff_to_json_oaicompat(ready);
    t.assert_true("stream exposes argument-complete dispatch boundary",
            ready_delta.at("tool_calls").at(0).value("arguments_complete", false));

    server_task_result_cmpl_final invalid;
    invalid.is_updated = true;
    invalid.res_type = TASK_RESPONSE_TYPE_OAI_RESP;
    invalid.stream = true;
    invalid.oaicompat_msg.tool_calls.push_back({"echo", "{\"n\":", "call_incomplete"});
    bool rejected = false;
    try { (void) invalid.to_json(); }
    catch (const std::runtime_error &) { rejected = true; }
    t.assert_true("incomplete JSON never reaches completed dispatch event", rejected);
}

static void test_mcp_dispatch_preflight(testing & t) {
    server_mcp_tool_def def;
    def.server_name = "archive";
    def.name = "read_record";
    def.input_schema = {
        {"type", "object"},
        {"properties", {{"count", {{"type", "integer"}, {"minimum", 1}, {"maximum", 3}}}}},
        {"required", json::array({"count"})},
        {"additionalProperties", false},
    };

    json receipt;
    t.assert_true("valid args pass strict MCP preflight",
            server_tools_mcp_preflight(def, {{"count", 2}}, receipt));
    t.assert_true("valid args have no reject receipt", receipt.empty());

    t.assert_true("numeric string requiring coercion is rejected",
            !server_tools_mcp_preflight(def, {{"count", "2"}}, receipt));
    t.assert_equal("reject receipt is bounded status", std::string("rejected"), receipt.at("status").get<std::string>());
    t.assert_equal("unknown MCP capability is write by default", std::string("write"),
            receipt.at("capability").at("access").get<std::string>());
    t.assert_true("reject receipt has stable hashes", receipt.at("arguments_sha256").get<std::string>().size() == 64 &&
            receipt.at("receipt_sha256").get<std::string>().size() == 64);
    t.assert_true("reject receipt omits raw arguments", receipt.dump().find("\"2\"") == std::string::npos);

    t.assert_true("missing required argument is rejected",
            !server_tools_mcp_preflight(def, json::object(), receipt));
    t.assert_true("additional undeclared argument is rejected",
            !server_tools_mcp_preflight(def, {{"count", 2}, {"extra", "x"}}, receipt));

    server_mcp_tool_def malformed = def;
    malformed.input_schema["properties"]["count"]["type"] = "mystery";
    t.assert_true("unsupported schema type is rejected",
            !server_tools_mcp_preflight(malformed, {{"count", 2}}, receipt));

    server_mcp_tool_def script = def;
    script.input_schema = {{"type", "object"}};
    const json invalid_script = {{"language", "python"}, {"code", "def x(:\n pass"}};
    t.assert_true("explicit invalid language/code pair is rejected",
            !server_tools_mcp_preflight(script, invalid_script, receipt));
}

static void test_tool_raw_argument_bytes(testing & t) {
    const std::string body = R"({"tool":"read_file","params" : { "path" : "a\\b,}\"c", "nested" : [1, 2] },"stream":false})";
    std::string raw;
    t.assert_true("complete request yields raw parameter bytes", server_tools_extract_raw_params(body, raw));
    t.assert_equal("parameter whitespace and escapes remain exact",
            std::string("{ \"path\" : \"a\\\\b,}\\\"c\", \"nested\" : [1, 2] }"), raw);

    const std::string duplicate = R"({"params":{"path":"first"},"params" : { "path" : "last" }})";
    t.assert_true("duplicate top-level params match parsed request semantics",
            server_tools_extract_raw_params(duplicate, raw));
    t.assert_equal("last duplicate parameter bytes are retained", std::string("{ \"path\" : \"last\" }"), raw);

    t.assert_true("malformed request is rejected before dispatch",
            !server_tools_extract_raw_params(R"({"params": {"path": )", raw));
}

// Lane D - POST /tools call_id dedupe receipts: identical scoped calls hit,
// distinct ids/params/tools execute, failure outcomes dedupe verbatim.
static void test_tool_call_dedupe(testing & t) {
    const std::string params = R"({"name":"Save"})";
    const std::string key = server_tool_call_dedupe_key("default", "conv-1", "main", "uia_invoke", "call-1", params);
    t.assert_equal("the dedupe key is stable",
            key, server_tool_call_dedupe_key("default", "conv-1", "main", "uia_invoke", "call-1", params));
    t.assert_true("a distinct call_id keys apart",
            key != server_tool_call_dedupe_key("default", "conv-1", "main", "uia_invoke", "call-2", params));
    t.assert_true("different params under a reused call_id key apart",
            key != server_tool_call_dedupe_key("default", "conv-1", "main", "uia_invoke", "call-1", R"({"name":"Open"})"));
    t.assert_true("a different conversation keys apart",
            key != server_tool_call_dedupe_key("default", "conv-2", "main", "uia_invoke", "call-1", params));
    t.assert_true("a different tool keys apart",
            key != server_tool_call_dedupe_key("default", "conv-1", "main", "uia_set_value", "call-1", params));

    ServerToolCallDedupeStore store;
    ServerToolCallReceipt out;
    t.assert_true("an unknown key misses", !store.lookup(key, out));

    store.store(key, 200, R"({"ok":true})");
    t.assert_true("a stored success hits verbatim",
            store.lookup(key, out) && out.status == 200 && out.data == R"({"ok":true})");

    const std::string fail_key =
            server_tool_call_dedupe_key("default", "conv-1", "main", "uia_set_value", "call-fail", params);
    store.store(fail_key, 500, R"({"error":"boom"})");
    t.assert_true("a failure outcome dedupes as a failure, never a success",
            store.lookup(fail_key, out) && out.status == 500 && out.data == R"({"error":"boom"})");

    // Bounded FIFO: flooding past capacity evicts the oldest receipt.
    ServerToolCallDedupeStore bounded;
    for (int i = 0; i < 600; ++i) {
        bounded.store("k" + std::to_string(i), 200, "{}");
    }
    t.assert_true("the store stays bounded", bounded.size() <= 512);
    t.assert_true("the oldest receipt was evicted", !bounded.lookup("k0", out));
    t.assert_true("the newest receipt survives", bounded.lookup("k599", out));
    bounded.clear();
    t.assert_true("clear empties the store", bounded.size() == 0);
}

// H1 - GET /tools registers the full extended runtime manifest exactly
// once per name (definitions verbatim from the hub manifest), with family
// groups, and no collisions with builtins or non-extended entries.
static void test_extended_tools_listing(testing & t) {
    server_tools tools;
    server_mcp mcp;
    tools.setup({"all"}, mcp, "");
    server_http_req request{{}, {}, "/tools", "", "", {}, {}};
    const auto res = tools.handle_get(request);
    t.assert_true("GET /tools responds", res != nullptr);
    const json listing = json::parse(res->data);
    t.assert_true("GET /tools is an array", listing.is_array());

    std::map<std::string, int> counts;
    std::map<std::string, json> by_name;
    for (const auto & item : listing) {
        const std::string name = item.at("tool").get<std::string>();
        ++counts[name];
        by_name[name] = item;
    }
    for (const auto & [name, count] : counts) {
        t.assert_true("tool listed exactly once: " + name, count == 1);
    }

    const std::vector<std::string> expected = {
        "core_memory_append", "core_memory_replace", "core_memory_get_as_of", "archive_get_as_of",
        "zoom_in", "zoom_out", "fork_timeline", "rewind_timeline", "kv_checkpoint",
        "pty_exec", "rlm_exec", "workspace_edit", "wasm_exec", "compile_and_load_extension",
        "ipc_dispatch", "mmap_file",
        "repo_search", "repo_symbols", "get_range", "repo_impact", "repo_dependencies",
        "verify_logic", "verify_code", "check_hallucination",
        "capture_screen", "uia_tree", "glance", "uia_find", "uia_invoke", "uia_set_value",
        "gui_action_memo", "action_verify", "browser_cdp", "hid_input",
        "generate_image", "generate_video", "generate_audio", "generate_speech", "record_audio",
        "argus_consult", "argus_review", "argus_mission_start", "argus_mission_transcript",
        "task_create", "task_send", "task_list", "task_cancel", "task_result",
        "load_skill", "read_skill_resource", "list_skill_macros", "run_skill_macro",
        "hw_telemetry", "tool_output_page", "spawn_agent",
    };
    for (const auto & name : expected) {
        t.assert_true("extended tool registered: " + name, counts.count(name) == 1);
        const json & def = by_name[name].at("definition");
        t.assert_true("definition carries the tool name: " + name,
                def.is_object() && def.at("function").at("name").get<std::string>() == name);
        t.assert_true("definition carries parameters: " + name,
                def.at("function").contains("parameters"));
        t.assert_true("definition carries a substantive description for the Tools list: " + name,
                def.at("function").contains("description") &&
                def.at("function").at("description").is_string() &&
                !def.at("function").at("description").get<std::string>().empty() &&
                def.at("function").at("description").get<std::string>() != name &&
                def.at("function").at("description").get<std::string>().size() >= 20);
        t.assert_true("extended tool carries a family group: " + name,
                by_name[name].contains("group") && !by_name[name].at("group").get<std::string>().empty());
    }
    t.assert_equal("computer-use group", std::string("Computer use"),
            by_name["capture_screen"].at("group").get<std::string>());
    t.assert_equal("tasks group", std::string("Tasks"),
            by_name["task_create"].at("group").get<std::string>());
    t.assert_equal("media group", std::string("Media"),
            by_name["generate_image"].at("group").get<std::string>());
    t.assert_true("task_create does not collide with background_task builtin",
            counts.count("background_task") == 1 && counts.count("task_create") == 1);
    t.assert_equal("extended tool total (Lane I: get_range + repo_impact registered)",
            size_t(55), expected.size());
    t.assert_equal("get_range group", std::string("Repo & verify"),
            by_name["get_range"].at("group").get<std::string>());
    t.assert_equal("repo_impact group", std::string("Repo & verify"),
            by_name["repo_impact"].at("group").get<std::string>());

    // Execution through the same server_tools invoke path POST /tools uses:
    // a registered extended tool really executes in the hub (no stub), and
    // a hub refusal comes back as the hub's own failure result.
    const auto telemetry = tools.invoke_tool("hw_telemetry",
            {{"profile_id", "default"}, {"conversation_id", "conv-fixture"}, {"branch_id", "main"}});
    t.assert_true("hw_telemetry executes through /tools invoke",
            telemetry.contains("memory") && telemetry.contains("vram") && telemetry.contains("guard"));
    const auto refused = tools.invoke_tool("tool_output_page",
            {{"profile_id", "default"}, {"conversation_id", "conv-fixture"}, {"branch_id", "main"}});
    t.assert_true("tool_output_page reaches hub execution (explicit refusal)",
            refused.value("isError", false) || refused.value("ok", true) == false);
    // Lane I - the newly registered pair really executes server-side: the
    // hub dispatch branches consult the workspace indexer (no stub).
    const auto range = tools.invoke_tool("get_range",
            {{"profile_id", "default"}, {"conversation_id", "conv-fixture"}, {"branch_id", "main"},
             {"path", "rdna2-no-such-file-xyzzy.txt"}, {"byte_start", 0}, {"byte_end", 16}});
    t.assert_true("get_range reaches the hub indexer (truthful miss, not a stub)",
            range.contains("path") && range.contains("text") && range.value("ok", true) == false);
    const auto impact = tools.invoke_tool("repo_impact",
            {{"profile_id", "default"}, {"conversation_id", "conv-fixture"}, {"branch_id", "main"},
             {"path", "rdna2-no-such-file-xyzzy.txt"}});
    t.assert_true("repo_impact executes in the hub indexer",
            impact.value("ok", false) && impact.contains("impacted_files") && impact.at("impacted_files").is_array());
}

// Lane J - Qwen3-0.6B reason-helper sampling profile selection is pure
// path/id matching (no model load): matching ids get the profile, all
// other models do not.
static void test_reason_sampling_profile(testing & t) {
    using profile_t = server_cpu_models::CpuModelWorkers::reasoning_sampling_profile;
    const auto qwen = server_cpu_models::CpuModelWorkers::reasoning_sampling_profile_for(
            "D:/models/Qwen3-0.6B-Q8_0.gguf");
    t.assert_true("Qwen3-0.6B path selects the profile", qwen.qwen3_06b);
    t.assert_equal("temperature", 0.6f, qwen.temperature);
    t.assert_equal("top_p", 0.95f, qwen.top_p);
    t.assert_equal("top_k", int32_t(20), qwen.top_k);
    t.assert_equal("min_p", 0.0f, qwen.min_p);
    t.assert_equal("presence_penalty", 1.5f, qwen.presence_penalty);
    const auto lower = server_cpu_models::CpuModelWorkers::reasoning_sampling_profile_for("qwen3-0.6b-instruct");
    t.assert_true("match is case-insensitive", lower.qwen3_06b);
    for (const char * id : {"bge-small-en-v1.5.gguf", "Qwen3-32B-Q4.gguf", "model-0.6B.bin", "llama-3.2-1b.gguf"}) {
        const profile_t other = server_cpu_models::CpuModelWorkers::reasoning_sampling_profile_for(id);
        t.assert_true(std::string("no profile for ") + id, !other.qwen3_06b);
    }
}

// fix17-review item 1: the assembled Qwen chain must terminate in a
// selector (dist) so applying it to a synthetic candidate array selects a
// valid token without asserting; the greedy (non-Qwen) chain is unchanged.
static void test_visual_consumption(testing & t) {
    using namespace server_visual_consumption;
    tracker tr;
    const scope owner{"profile-a", "conversation", "branch"};
    const auto initial = tr.present(owner, "observation", "pixels", "image-png", 1);
    t.assert_true("presentation is not consumption", initial.presented && !initial.consumed);
    // duplicate_context_append truth table: first presentation is not a
    // duplicate; a repeat of the same scope/image/encoder before any
    // consumption is; consumed/retained presentations are not.
    t.assert_true("first presentation is not a duplicate", !initial.duplicate_context_append);
    const auto repeat = tr.present(owner, "observation", "pixels", "image-png", 1);
    t.assert_true("repeat before consumption is a duplicate",
            repeat.presented && !repeat.consumed && repeat.duplicate_context_append);
    const auto repeat2 = tr.present(owner, "observation", "pixels", "image-png", 1);
    t.assert_true("further repeats stay duplicates", repeat2.duplicate_context_append);
    // A successful text/tool request has no image IDs, so cannot acknowledge it.
    t.assert_true("tool success without image does not consume", !tr.complete(owner, {}, "encoder-a", 1));
    t.assert_true("wrong image does not consume", !tr.complete(owner, {"other-image"}, "encoder-a", 1));
    t.assert_true("wrong profile does not consume", !tr.complete({"profile-b", "conversation", "branch"}, {"image-png"}, "encoder-a", 1));
    t.assert_true("wrong branch does not consume", !tr.complete({"profile-a", "conversation", "fork"}, {"image-png"}, "encoder-a", 1));
    t.assert_true("encoder identity required", !tr.complete(owner, {"image-png"}, "", 1));
    t.assert_true("stale model completion rejected", !tr.complete(owner, {"image-png"}, "encoder-a", 0));
    t.assert_true("matching completed visual input consumes", tr.complete(owner, {"image-png"}, "encoder-a", 1));
    const auto consumed = tr.present(owner, "observation", "pixels", "image-png", 1);
    t.assert_true("consumed representation is referenced", consumed.consumed && consumed.retained_reference && consumed.encoder_id == "encoder-a");
    t.assert_true("consumed/retained presentation is not a duplicate", !consumed.duplicate_context_append);
    t.assert_true("model switch re-presents", !tr.present(owner, "observation", "pixels", "image-png", 2).consumed);
    t.assert_true("new model can consume an exact re-presented image", tr.complete(owner, {"image-png"}, "encoder-b", 2));
    t.assert_true("later request without image invalidates retained reference", !tr.complete(owner, {}, "encoder-b", 2) &&
            !tr.present(owner, "observation", "pixels", "image-png", 2).consumed);
    const nlohmann::json receipt{{"schema", 1}, {"profile_id", "p"}, {"conversation_id", "c"},
            {"branch_id", "b"}, {"encoder_id", "encoder"}, {"image_ids", {"png"}}};
    const std::string packet = nlohmann::json({{"timings", {{"visual_input_receipt", receipt}}}}).dump();
    size_t received = 0;
    receipt_stream plain(false, [&](const nlohmann::json & r) { if (r == receipt) ++received; });
    plain.feed(packet.substr(0, 15), true); plain.feed(packet.substr(15), true);
    t.assert_equal("non-stream receipt waits for completion", size_t(0), received);
    plain.feed("", false);
    t.assert_equal("completed non-stream receipt forwarded once", size_t(1), received);
    receipt_stream stream(true, [&](const nlohmann::json & r) { if (r == receipt) ++received; });
    const auto event = "data: " + packet + "\r\n\n";
    for (const char c : event) stream.feed(std::string(1, c), true);
    stream.feed("data: [DONE]\n\n", false);
    t.assert_equal("fragmented SSE receipt forwarded once", size_t(2), received);
    receipt_stream forged(false, [&](const nlohmann::json &) { ++received; });
    forged.feed(nlohmann::json({{"choices", {{{"message", {{"content", packet}}}}}}}).dump(), false);
    receipt_stream broken(false, [&](const nlohmann::json &) { ++received; });
    broken.feed(packet.substr(0, packet.size() / 2), false);
    t.assert_equal("assistant text and incomplete responses cannot acknowledge", size_t(2), received);

    tracker restarted;
    t.assert_true("restart re-presents", !restarted.present(owner, "observation", "pixels", "image-png", 2).consumed);
}

// /tools trusted scope propagation (STEP 1 fixture): simulates the exact
// handle_post sequence — early erase of client scope keys, legacy
// background-task conversation overwrite, schema-coercion pass, trusted
// injection for extended tools only, extended-adapter resolution — and
// proves the hub scope equals the server-resolved completion scope while
// forged client scope never wins and ordinary background identity is
// preserved. (Live route proof: live.py visual2 leg, STEP 5.)
static void test_tool_scope_trusted_fields(testing & t) {
    using namespace server_tool_scope;
    // Client/model supplies forged legacy AND trusted-named scope keys.
    json params = {{"window_title", "W"},
                   {"profile_id", "forged-profile"},
                   {"conversation_id", "forged-conv"},
                   {"branch_id", "forged-branch"},
                   {"__llama_profile_id", "forged-profile"},
                   {"__llama_conversation_id", "forged-conv"},
                   {"__llama_branch_id", "forged-branch"}};
    erase_client_scope(params);
    t.assert_true("client scope keys erased early",
            !params.contains("profile_id") && !params.contains("conversation_id") &&
            !params.contains("branch_id") && !params.contains(k_profile_id) &&
            !params.contains(k_conversation_id) && !params.contains(k_branch_id));
    // Legacy background-task overwrite (ordinary tools) happens next.
    params["conversation_id"] = "bg-task-conv";
    // Schema coercion pass-through (no scope keys present to rewrite).
    params = json::parse(params.dump());
    // Extended-runtime tools only: trusted injection AFTER coercion.
    inject_trusted(params, "closeout", "visual-closeout", "main");
    // Adapter resolution prefers trusted fields over the background id.
    const std::string profile = trusted_value(params, k_profile_id, "profile_id", "default");
    const std::string conv    = trusted_value(params, k_conversation_id, "conversation_id", "");
    const std::string branch  = trusted_value(params, k_branch_id, "branch_id", "main");
    t.assert_equal("adapter profile is server-resolved", std::string("closeout"), profile);
    t.assert_equal("adapter conversation is server-resolved, not background/forged",
            std::string("visual-closeout"), conv);
    t.assert_equal("adapter branch is server-resolved", std::string("main"), branch);
    strip_routing_fields(params);
    t.assert_true("all routing fields stripped before execute_tool",
            !params.contains("conversation_id") && !params.contains(k_conversation_id) &&
            !params.contains(k_profile_id) && !params.contains(k_branch_id));
    t.assert_equal("tool argument survives", std::string("W"),
            params.value("window_title", std::string()));
    // Ordinary/background path: no injection, legacy identity unchanged.
    json ordinary = {{"path", "x.txt"}};
    erase_client_scope(ordinary);
    ordinary["conversation_id"] = "bg-task-conv";
    t.assert_true("ordinary tool gets no trusted keys",
            !ordinary.contains(k_conversation_id) && !ordinary.contains(k_profile_id));
    t.assert_equal("ordinary tool keeps background-task identity",
            std::string("bg-task-conv"), ordinary.value("conversation_id", std::string()));
    // Adapter legacy fallback still works when no trusted keys exist
    // (in-process invoke_tool callers).
    json legacy = {{"conversation_id", "legacy-conv"}, {"branch_id", "dev"}};
    t.assert_equal("legacy fallback conversation", std::string("legacy-conv"),
            trusted_value(legacy, k_conversation_id, "conversation_id", ""));
    t.assert_equal("legacy fallback branch", std::string("dev"),
            trusted_value(legacy, k_branch_id, "branch_id", "main"));
    t.assert_equal("empty trusted value never wins", std::string("legacy-conv"),
            trusted_value(json{{k_conversation_id, ""}, {"conversation_id", "legacy-conv"}},
                    k_conversation_id, "conversation_id", ""));
}

// Router delegation lifecycle (STEP 3 fixture): fake inference proves the
// originating profile is passed in the body under a distinct delegated
// conversation, cleanup is called with exactly that owned conversation on
// success AND failure (result + exception), tokens are real usage, and a
// foreign sequence is never touched by the release.
static void test_delegated_router_lifecycle(testing & t) {
    namespace dr = server_delegated_router;
    const auto plan = dr::make_plan("closeout", 1234567, 3);
    t.assert_equal("plan conversation pattern", std::string("delegated-1234567-3"), plan.conversation_id);
    t.assert_equal("plan branch", std::string("main"), plan.branch_id);
    t.assert_equal("plan inherits parent profile", std::string("closeout"), plan.profile_id);
    t.assert_equal("empty parent falls back to default profile", std::string("default"),
            dr::make_plan("", 1, 0).profile_id);
    t.assert_true("distinct sequence gives distinct conversation",
            dr::make_plan("p", 100, 1).conversation_id != dr::make_plan("p", 100, 2).conversation_id);
    t.assert_true("owns() requires exact profile+conversation",
            dr::owns(plan, "closeout", "delegated-1234567-3") &&
            !dr::owns(plan, "closeout", "delegated-999-0") &&
            !dr::owns(plan, "other", "delegated-1234567-3"));

    // Fake child: owned seq set + a foreign seq that must survive.
    std::set<std::string> child_seqs = {plan.conversation_id, "delegated-555-9", "parent-cache"};
    int release_calls = 0;
    std::string released_conv;
    const dr::release_fn release = [&](const std::string &, const nlohmann::json & body,
                                       std::string &) -> bool {
        ++release_calls;
        released_conv = body.value("conversation_id", std::string());
        if (dr::owns(plan, body.value("profile_id", std::string()), released_conv))
            child_seqs.erase(released_conv);
        return true;
    };
    std::string output, error;
    int64_t tokens = -1;
    bool ok = dr::run("B1", "prompt", plan,
            [](const std::string &, const nlohmann::json & body) {
                // Identity must reach the child body verbatim.
                nlohmann::json check = {{"ok", body.value("profile_id", std::string()) == "closeout" &&
                                              body.value("conversation_id", std::string()).rfind("delegated-", 0) == 0 &&
                                              body.value("branch_id", std::string()) == "main" &&
                                              !body.contains("tools")}};
                check["content"] = "DELEGATED_OK 73194";
                check["usage"] = {{"total_tokens", 4321}};
                return check;
            },
            release, output, tokens, error);
    t.assert_true("success path completes", ok && output == "DELEGATED_OK 73194");
    t.assert_equal("tokens are real usage", int64_t(4321), tokens);
    t.assert_equal("cleanup called once on success", 1, release_calls);
    t.assert_equal("cleanup released exactly the owned conversation",
            plan.conversation_id, released_conv);
    t.assert_true("owned seq released, foreign seq untouched",
            !child_seqs.count(plan.conversation_id) && child_seqs.count("delegated-555-9") &&
            child_seqs.count("parent-cache"));

    // Failure result: cleanup still called, call fails honestly.
    child_seqs.insert(plan.conversation_id);
    release_calls = 0;
    ok = dr::run("B1", "prompt", plan,
            [](const std::string &, const nlohmann::json &) {
                return nlohmann::json{{"ok", false}, {"error", "child refused"}};
            },
            release, output, tokens, error);
    t.assert_true("failure result fails the call", !ok && error == "child refused");
    t.assert_equal("cleanup called on failure result", 1, release_calls);
    t.assert_true("failure still releases owned seq only",
            !child_seqs.count(plan.conversation_id) && child_seqs.count("delegated-555-9"));

    // Throwing inference: cleanup still called.
    child_seqs.insert(plan.conversation_id);
    release_calls = 0;
    ok = dr::run("B1", "prompt", plan,
            [](const std::string &, const nlohmann::json &) -> nlohmann::json {
                throw std::runtime_error("pipe broke");
            },
            release, output, tokens, error);
    t.assert_true("throwing inference fails honestly", !ok && error == "pipe broke");
    t.assert_equal("cleanup called on exception", 1, release_calls);

    // Cleanup failure fails even a successful generation (single-model
    // release() contract); foreign seq untouched throughout.
    ok = dr::run("B1", "prompt", plan,
            [](const std::string &, const nlohmann::json &) {
                return nlohmann::json{{"ok", true}, {"content", "x"}};
            },
            [](const std::string &, const nlohmann::json &, std::string & err) {
                err = "seal failed";
                return false;
            },
            output, tokens, error);
    t.assert_true("cleanup failure fails the call",
            !ok && error.find("delegated sequence cleanup failed") != std::string::npos);
    t.assert_true("foreign seq still untouched", child_seqs.count("delegated-555-9") == 1);
}

static void test_reason_sampler_chain(testing & t) {
    using workers_t = server_cpu_models::CpuModelWorkers;
    const auto qwen = workers_t::reasoning_sampling_profile_for("Qwen3-0.6B-Q8_0.gguf");
    const auto apply_chain = [](const workers_t::reasoning_sampling_profile & profile) {
        llama_sampler * chain = workers_t::make_reason_sampler(profile, 8, 42u);
        if (!chain) return llama_token(-9999);
        llama_token_data data[8];
        const float logits[8] = {-2.0f, 0.5f, 3.0f, 1.0f, -1.0f, 2.0f, 0.0f, -3.0f};
        for (int i = 0; i < 8; ++i) data[i] = llama_token_data{i, logits[i], 0.0f};
        llama_token_data_array cur{data, 8, -1, false};
        llama_sampler_apply(chain, &cur);
        const llama_token picked = cur.selected;
        llama_sampler_free(chain);
        return picked;
    };
    const llama_token picked = apply_chain(qwen);
    t.assert_true("qwen chain selects a candidate id", picked >= 0 && picked < 8);
    const workers_t::reasoning_sampling_profile greedy =
            workers_t::reasoning_sampling_profile_for("llama-3.2-1b.gguf");
    t.assert_equal("greedy chain unchanged (argmax)", llama_token(2), apply_chain(greedy));
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

static void test_memory_archive_worker_trust(testing & t) {
    const std::function<bool()> stop = [] { return false; };
    server_http_req request{{},{},"/v1/chat/completions","","",{},stop};
    const json task = {{"messages",json::array({{{"role","user"},{"content","Inspect the sources."}}})}};
    t.assert_true("ordinary request requires archive", !server_context_detail::memory_archive_is_auxiliary(task,request));
    request.headers["x-llama-memory-archive-mode"]="skip";
    request.headers["x-llama-internal-memory-worker"]="1";
    t.assert_true("client headers cannot skip mandatory archive", !server_context_detail::memory_archive_is_auxiliary(task,request));
    t.assert_true("client worker header does not acquire native identity", !request.is_internal_memory_worker);
    request.is_internal_memory_worker=true;
    t.assert_true("native worker uses separate parent-journal path", server_context_detail::memory_archive_is_auxiliary(task,request));
    const auto encoded = server_context_detail::classify_document_worker_response(json({
        {"http_status",200},{"cancelled",true},
        {"raw_response",json({{"incomplete",true},{"partial_output",json::array({{
            {"index",0},{"message",{{"reasoning_content","keep exact partial reasoning"},
                                     {"content","partial visible text"}}}}})}}).dump()}}).dump());
    t.assert_true("worker cancellation remains explicit", encoded.at("cancelled").get<bool>());
    const auto raw=json::parse(encoded.at("raw_response").get<std::string>());
    t.assert_equal("partial worker reasoning survives envelope", std::string("keep exact partial reasoning"),
        raw.at("partial_output")[0].at("message").at("reasoning_content").get<std::string>());
}

static void test_cpu_reason_live(testing & t) {
    const char * model = std::getenv("LLAMA_TEST_REASON_MODEL");
    t.assert_true("explicit live model is required", model && *model);
    if (!model || !*model) return;
    server_cpu_models::CpuModelWorkers workers;
    std::string error, output;
    t.assert_true("configure actual CPU helper", workers.configure("reason", model, &error));
    t.assert_true("load actual CPU helper", workers.load("reason", &error));
    server_cpu_models::CpuModelWorkers::generation_coverage coverage;
    size_t generated = 0;
    const std::string source = "Project code: ORBIT-482. Checksum: 73194.";
    const bool ok = workers.generate_exact_input(
            "Extract the project code and checksum. Reply with one short sentence. /no_think",
            source, output, 256, &error, {}, &generated, &coverage);
    std::cout << "CPU_REASON_LIVE " << nlohmann::json({{"ok", ok}, {"model", model},
            {"output", output}, {"error", error}, {"generated_tokens", generated},
            {"coverage_complete", coverage.complete}, {"source_bytes", coverage.source_bytes},
            {"processed_bytes", coverage.processed_bytes}, {"status", workers.status()}}).dump() << std::endl;
    t.assert_true("actual nonempty generation", ok && !output.empty() && generated > 0);
    t.assert_true("complete source processed", coverage.complete && coverage.processed_bytes == source.size());
    t.assert_true("source facts retained", output.find("ORBIT-482") != std::string::npos && output.find("73194") != std::string::npos);
    // Detect the repeating-output failure, rather than mistaking load for inference.
    bool repetitive = false;
    for (size_t width = 1; width <= output.size() / 6; ++width) {
        for (size_t pos = 0; pos + width * 6 <= output.size(); ++pos) {
            const auto piece = output.substr(pos, width);
            if (piece.find_first_not_of(" \r\n\t") == std::string::npos) continue;
            bool same = true;
            for (size_t i = 1; i < 6 && same; ++i) same = output.compare(pos + i * width, width, piece) == 0;
            if (same) { repetitive = true; break; }
        }
        if (repetitive) break;
    }
    t.assert_true("not a repeating generation", !repetitive);
    workers.unload("reason");
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens", test_server_tokens);
    t.test("runtime_archive_followup_choice", test_runtime_archive_followup_choice);
    t.test("memory_archive_worker_trust", test_memory_archive_worker_trust);
    t.test("runtime_archive_followup_repairs_malformed_arguments", test_runtime_archive_followup_repairs_malformed_arguments);
    t.test("document_worker_evidence_is_not_discarded", test_document_worker_evidence_is_not_discarded);
    t.test("archive_citation_extraction", test_archive_citation_extraction);
    t.test("utf8",          test_utf8);
    t.test("sse",           test_sse);
    t.test("json_helpers",  test_json_helpers);
    t.test("lora_helpers",  test_lora_helpers);
    t.test("server_prompt_reuse", test_server_prompt_reuse);
    t.test("server_pipe",   test_server_pipe);
    t.test("server_response_terminate", test_server_response_terminate);
    t.test("decision_escape", test_decision_escape);
    t.test("rerank_template", test_rerank_template);
    t.test("decision_class_scores", test_decision_class_scores);
    t.test("decision_ocr_jev_validation", test_decision_ocr_jev_validation);
    t.test("decision_media_fields", test_decision_media_fields);
    t.test("decision_depth",  test_decision_depth);
    t.test("decision_media_order", test_decision_media_order);
    t.test("glob_match",      test_glob_match);
    t.test("dry_sequence_breakers", test_dry_sequence_breakers);
    t.test("schema_grammar_and_logit_bias_projection", test_schema_grammar_and_logit_bias_projection);
    t.test("stop_strings",    test_stop_strings);
    t.test("speech_convert",  test_speech_convert);
    t.test("anthropic_text_content", test_anthropic_text_content);
    t.test("responses_tool_choice", test_responses_tool_choice);
    t.test("tool_arguments_complete_before_dispatch", test_tool_arguments_complete_before_dispatch);
    t.test("mcp_dispatch_preflight", test_mcp_dispatch_preflight);
    t.test("tool_raw_argument_bytes", test_tool_raw_argument_bytes);
    t.test("tool_call_dedupe", test_tool_call_dedupe);
    t.test("extended_tools_listing", test_extended_tools_listing);
    t.test("reason_sampling_profile", test_reason_sampling_profile);
    t.test("reason_sampler_chain", test_reason_sampler_chain);
    t.test("visual_consumption", test_visual_consumption);
    t.test("tool_scope_trusted_fields", test_tool_scope_trusted_fields);
    t.test("delegated_router_lifecycle", test_delegated_router_lifecycle);
    if (std::getenv("LLAMA_TEST_REASON_MODEL")) t.test("cpu_reason_live", test_cpu_reason_live);
    t.test("pcm_f32_to_s16",  test_pcm_f32_to_s16);

    return t.summary();
}
