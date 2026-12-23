#include "server-archive-evidence.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); throw std::runtime_error("archive evidence check failed"); } } while (0)

static bool valid_utf8(const std::string & text) {
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t n = c < 0x80 ? 1 : (c >= 0xc2 && c <= 0xdf ? 2 : (c >= 0xe0 && c <= 0xef ? 3 : (c >= 0xf0 && c <= 0xf4 ? 4 : 0)));
        if (!n || i + n > text.size()) return false;
        for (size_t j = 1; j < n; ++j) if ((static_cast<unsigned char>(text[i + j]) & 0xc0) != 0x80) return false;
        i += n;
    }
    return true;
}

int main() {
    using namespace server_archive_evidence;
    const std::vector<source_candidate> search_order = {
        {"aux-derived-state", "memory", "working_state", "PHASE4_CLOSEOUT_FACT_3 value=931508; excludes duplicate entries."},
        {"evt-original-tool", "tool", "message", "PHASE4_CLOSEOUT_FACT_3 value=931508; excludes duplicate invoice IDs."},
        {"aux-document-note", "memory", "document_chunk_note", "fact marker; derived summary"},
        {"evt-original-user", "user", "message", "fact marker; original user record"},
    };
    const auto ranked_sources = source_priority_order(search_order);
    CHECK(ranked_sources.size() == 4);
    CHECK(search_order[ranked_sources[0]].source_id == "evt-original-tool");
    CHECK(search_order[ranked_sources[1]].source_id == "evt-original-user");
    CHECK(search_order[ranked_sources[2]].source_id == "aux-document-note");
    CHECK(search_order[ranked_sources[3]].source_id == "aux-derived-state");
    std::vector<source_candidate> ranked_search_results;
    for (const size_t index : ranked_sources) ranked_search_results.push_back(search_order[index]);
    const auto original_first = collect(std::vector<std::string>{"PHASE4_CLOSEOUT_FACT_3"}, 1024,
            [&](const std::string &) { return ranked_search_results; }, [] { return false; });
    CHECK(original_first.selected.size() == 1);
    CHECK(original_first.selected.front().source_id == "evt-original-tool");
    CHECK(original_first.selected.front().excerpt.find("excludes duplicate invoice IDs.") != std::string::npos);

    const auto anchors = query_identifiers(
            "Find CASE_A_1 CASE_B_2 CASE_C_3 CASE_D_4 CASE_E_5 and CASE_A_1.");
    CHECK(anchors.size() == 5);
    std::vector<source_candidate> pool;
    for (size_t i = 0; i < anchors.size(); ++i) {
        pool.push_back({"assistant-summary-" + std::to_string(i), "assistant", "assistant_output",
                anchors[i] + " value=wrong; qualifier=omitted; " + std::string(1800, 'x')});
        pool.push_back({"evt-source-" + std::to_string(i), "tool", "message",
                "Record " + anchors[i] + " value=VALUE_" + std::to_string(i) +
                "; qualifier=QUALIFIER_" + std::to_string(i) + ". Unrelated distractor " + std::string(2500, 'z')});
    }
    const auto selected = collect(anchors, 6000, [&](const std::string & anchor) {
        std::vector<source_candidate> matches;
        for (const auto & candidate : pool) if (contains_case_insensitive(candidate.text, anchor)) matches.push_back(candidate);
        return matches;
    }, [] { return false; });
    CHECK(!selected.cancelled && selected.missing.empty());
    CHECK(selected.selected.size() == 5 && selected.bytes_used <= 6000);
    const auto rendered = format(selected);
    CHECK(rendered.size() <= 6000);
    for (size_t i = 0; i < anchors.size(); ++i) {
        CHECK(rendered.find("evt-source-" + std::to_string(i)) != std::string::npos);
        CHECK(rendered.find("QUALIFIER_" + std::to_string(i)) != std::string::npos);
        CHECK(rendered.find("assistant-summary-" + std::to_string(i)) == std::string::npos);
    }

    CHECK(query_identifiers("ordinary prose without an explicit ID").empty());
    CHECK(query_identifiers("two-phase bounded-retrieval").empty());
    CHECK(query_identifiers("Ticket-AB123 and ticket-ab123").size() == 1);
    CHECK(!contains_case_insensitive("XCASE_A_1Z", "CASE_A_1"));
    CHECK(excerpt_for_identifier("XCASE_A_1Z", "CASE_A_1", 128).empty());
    const auto all_missing = collect(anchors, 100, [](const std::string &) {
        return std::vector<source_candidate>{};
    }, [] { return false; });
    CHECK(all_missing.selected.empty() && all_missing.missing.size() == 5);
    CHECK(format(all_missing).size() <= 100);
    const auto no_budget = collect(anchors, 0, [](const std::string &) {
        return std::vector<source_candidate>{};
    }, [] { return false; });
    CHECK(format(no_budget).empty());
    const std::string multibyte = "\xe7\x95\x8c";
    std::string utf8_prefix;
    for (size_t i = 0; i < 40; ++i) utf8_prefix += multibyte;
    const std::string utf8 = std::string(60, 'x') + utf8_prefix + "\n\nCASE_UTF8_6 value=VALUE; qualifier=\xe4\xbf\x9d\xe7\x95\x99\xe5\x8e\x9f\xe6\x96\x87\xe3\x80\x82" + std::string(120, 'y');
    const auto utf8_excerpt = excerpt_for_identifier(utf8, "CASE_UTF8_6", 96);
    CHECK(utf8_excerpt.find("CASE_UTF8_6") != std::string::npos);
    CHECK(utf8_excerpt.find("\xe4\xbf\x9d\xe7\x95\x99\xe5\x8e\x9f\xe6\x96\x87") != std::string::npos);
    CHECK(utf8_excerpt.size() <= 96 && valid_utf8(utf8_excerpt));

    size_t lookups = 0;
    const auto cancelled = collect(anchors, 6000, [&](const std::string & anchor) {
        ++lookups;
        return std::vector<source_candidate>{{"evt-" + anchor, "tool", "message", anchor + " value"}};
    }, [&] { return lookups >= 1; });
    CHECK(cancelled.cancelled && lookups == 1);
    CHECK(cancelled.selected.size() == 1 && cancelled.missing.empty());
    CHECK(checks >= 20);
    return 0;
}
