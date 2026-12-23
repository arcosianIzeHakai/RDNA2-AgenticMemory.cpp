#include "server-archive-text-stream.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using nlohmann::ordered_json;
using server_archive_text_stream::extractor;
using server_archive_text_stream::limits;
using server_archive_text_stream::mode;

namespace {

bool media_key(std::string_view key) {
    return key == "data" || key == "image_url" || key == "audio" || key == "video" || key == "base64";
}

void legacy_append(const ordered_json & value, std::string & out, const std::string & key = {}) {
    if (value.is_string()) {
        if (media_key(key)) return;
        const std::string text = value.get<std::string>();
        if (text.rfind("data:", 0) == 0) return;
        out += text;
        out.push_back('\n');
    } else if (value.is_array()) {
        for (const auto & child : value) legacy_append(child, out);
    } else if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (media_key(it.key())) continue;
            legacy_append(it.value(), out, it.key());
        }
    }
}

std::string legacy(const ordered_json & value) {
    std::string result;
    legacy_append(value, result);
    return result;
}

struct collected {
    std::string text;
    size_t max_chunk = 0;
};

struct scoped_collected {
    std::string all;
    std::string content;
    size_t max_chunk = 0;
    bool found_content = false;
    std::vector<bool> chunk_scopes;
};

collected parse_chunks(std::string_view input, size_t chunk_size, mode extraction_mode,
        limits lim = {}) {
    collected result;
    extractor stream(extraction_mode, [&](std::string_view piece) {
        result.max_chunk = std::max(result.max_chunk, piece.size());
        result.text.append(piece.data(), piece.size());
        return true;
    }, lim);
    for (size_t offset = 0; offset < input.size();) {
        const size_t count = std::min(chunk_size, input.size() - offset);
        stream.consume(input.substr(offset, count));
        offset += count;
    }
    stream.finish();
    return result;
}

scoped_collected parse_scoped_chunks(std::string_view input, size_t chunk_size, limits lim = {}) {
    scoped_collected result;
    extractor stream(mode::all_strings, [&](std::string_view piece, bool in_root_content) {
        result.max_chunk = std::max(result.max_chunk, piece.size());
        result.all.append(piece.data(), piece.size());
        if (in_root_content) result.content.append(piece.data(), piece.size());
        result.chunk_scopes.push_back(in_root_content);
        return true;
    }, lim);
    for (size_t offset = 0; offset < input.size();) {
        const size_t count = std::min(chunk_size, input.size() - offset);
        stream.consume(input.substr(offset, count));
        offset += count;
    }
    stream.finish();
    result.found_content = stream.has_root_content();
    return result;
}

void test_differential_and_splits() {
    ordered_json value = ordered_json::object();
    value["z-last"] = "late";
    value["content"] = ordered_json::array({
            "plain",
            ordered_json::object({{"text", "snowman ☃ and emoji 😀"}, {"image_url", "data:image/png;base64,AAAA"}}),
            ordered_json::array({"", "data:application/octet-stream,AAAA", "escaped\nline"}),
    });
    value["a-first"] = "early";
    value["data"] = ordered_json::object({{"nested", "must not emit"}});
    value["video"] = "skip me";
    value["ordinary"] = ordered_json::object({{"base64", "skip"}, {"visible", "ok"}});

    const std::string encoded = value.dump(-1, ' ', false, ordered_json::error_handler_t::strict);
    const std::string expected_all = legacy(value);
    const std::string expected_content = legacy(value.at("content"));

    // Every possible two-chunk boundary, including boundaries inside UTF-8,
    // escape sequences and JSON punctuation.
    for (size_t split = 0; split <= encoded.size(); ++split) {
        collected got;
        extractor stream(mode::all_strings, [&](std::string_view piece) {
            got.max_chunk = std::max(got.max_chunk, piece.size());
            got.text.append(piece.data(), piece.size());
            return true;
        });
        stream.consume(std::string_view(encoded).substr(0, split));
        stream.consume(std::string_view(encoded).substr(split));
        stream.finish();
        if (got.text != expected_all) {
            size_t first = 0;
            while (first < got.text.size() && first < expected_all.size() && got.text[first] == expected_all[first]) ++first;
            const size_t begin = first > 24 ? first - 24 : 0;
            std::cerr << "archive text split mismatch: split=" << split
                      << " actual_bytes=" << got.text.size() << " expected_bytes=" << expected_all.size()
                      << " first_difference=" << first << '\n'
                      << "actual_context=" << ordered_json(got.text.substr(begin, 80)).dump() << '\n'
                      << "expected_context=" << ordered_json(expected_all.substr(begin, 80)).dump() << '\n';
            throw std::runtime_error("streamed text differs from legacy extractor");
        }
    }

    // One-byte chunks exercise every cross-chunk parser state transition.
    const collected bytewise = parse_chunks(encoded, 1, mode::all_strings);
    assert(bytewise.text == expected_all);

    for (size_t chunk = 1; chunk <= 17; ++chunk) {
        const collected got = parse_chunks(encoded, chunk, mode::all_strings);
        assert(got.text == expected_all);
    }

    const collected content = parse_chunks(encoded, 3, mode::root_content_strings);
    assert(content.text == expected_content);
    assert(content.max_chunk <= limits{}.output_chunk_bytes);
}

void test_root_content_presence_and_duplicates() {
    for (const std::string input : {"{}", "{\"other\":\"x\"}", "{\"content\":null}",
            "{\"content\":\"\"}", "{\"content\":[]}"}) {
        bool found = false;
        std::string output;
        extractor stream(mode::root_content_strings, [&](std::string_view s) {
            output.append(s.data(), s.size()); return true;
        });
        stream.consume(input);
        assert(!stream.has_root_content());
        stream.finish();
        found = stream.has_root_content();
        assert(found == (input.find("\"content\"") != std::string::npos));
        if (input == "{\"content\":\"\"}") assert(output == "\n");
    }

    // The extractor has wire-event semantics for duplicate object names. It
    // processes each occurrence; archive serialization emits canonical JSON
    // without duplicate keys, so this differs from nlohmann's last-key-wins
    // DOM behavior only for noncanonical input.
    assert(parse_chunks("{\"content\":\"first\",\"content\":\"second\"}", 2,
            mode::root_content_strings).text == "first\nsecond\n");
}

void test_scoped_single_pass_differential() {
    ordered_json value = ordered_json::object();
    value["before"] = "outside before";
    value["other"] = ordered_json::object({{"content", "nested content key is not root content"}});
    value["content"] = ordered_json::object({
            {"lines", ordered_json::array({"inside", ordered_json::object({{"leaf", "deep"}})})},
            {"image_url", "skipped media"},
    });
    value["after"] = "outside after";
    const std::string encoded = value.dump(-1, ' ', false, ordered_json::error_handler_t::strict);
    const std::string expected_all = legacy(value);
    const std::string expected_content = legacy(value.at("content"));
    limits lim;
    lim.output_chunk_bytes = 4;
    lim.max_depth = 64;

    for (size_t split = 0; split <= encoded.size(); ++split) {
        scoped_collected got;
        extractor stream(mode::all_strings, [&](std::string_view piece, bool in_root_content) {
            got.max_chunk = std::max(got.max_chunk, piece.size());
            got.all.append(piece.data(), piece.size());
            if (in_root_content) got.content.append(piece.data(), piece.size());
            got.chunk_scopes.push_back(in_root_content);
            return true;
        }, lim);
        stream.consume(std::string_view(encoded).substr(0, split));
        stream.consume(std::string_view(encoded).substr(split));
        stream.finish();
        got.found_content = stream.has_root_content();
        assert(got.all == expected_all);
        assert(got.content == expected_content);
        assert(got.found_content);
        assert(got.max_chunk <= lim.output_chunk_bytes);
    }

    // Scope switches must flush the prior four-byte buffer before labeling
    // the next callback, even when a string crosses the transition boundary.
    const auto scoped = parse_scoped_chunks(encoded, 7, lim);
    assert(scoped.all == expected_all);
    assert(scoped.content == expected_content);
    assert(scoped.found_content);
    assert(scoped.max_chunk <= lim.output_chunk_bytes);
    assert(std::any_of(scoped.chunk_scopes.begin(), scoped.chunk_scopes.end(), [](bool b) { return b; }));
    assert(std::any_of(scoped.chunk_scopes.begin(), scoped.chunk_scopes.end(), [](bool b) { return !b; }));

    for (const auto & item : std::vector<std::pair<std::string, bool>>{
            {"[]", false}, {"[{\"content\":\"array nested\"}]", false},
            {"{\"other\":{\"content\":\"nested\"}}", false},
            {"{\"content\":null}", true}, {"{\"content\":[]}", true},
            {"{\"content\":\"\"}", true}}) {
        scoped_collected got = parse_scoped_chunks(item.first, 2, lim);
        assert(got.found_content == item.second);
    }
}

void test_large_string_is_chunked() {
    const size_t count = 5 * 1024 * 1024;
    std::string input;
    input.reserve(count + 32);
    input += "{\"large\":\"";
    input.append(count, 'x');
    input += "\"}";

    size_t delivered = 0;
    size_t max_piece = 0;
    limits lim;
    lim.output_chunk_bytes = 257;
    lim.max_depth = 32;
    extractor stream(mode::all_strings, [&](std::string_view part) {
        max_piece = std::max(max_piece, part.size());
        delivered += part.size();
        return true;
    }, lim);
    size_t offset = 0;
    while (offset < input.size()) {
        const size_t take = std::min<size_t>(997, input.size() - offset);
        stream.consume(input.data() + offset, take);
        offset += take;
    }
    stream.finish();
    assert(delivered == count + 1);
    assert(max_piece <= lim.output_chunk_bytes);
    size_t bound = 0;
    assert(extractor::resident_bytes_bound(lim, bound));
    assert(bound < 1024 * 1024);
}

void expect_rejected(std::string_view input, limits lim = {}) {
    bool threw = false;
    try {
        extractor stream(mode::all_strings, [](std::string_view) { return true; }, lim);
        // Deliberately split input so malformed encodings cross chunk edges.
        for (char c : input) stream.consume(&c, 1);
        stream.finish();
    } catch (const std::exception &) {
        threw = true;
    }
    assert(threw);
}

void test_strict_rejection() {
    for (const std::string bad : {
            "", " ", "{}x", "[]{}", "{", "[1,]", "{\"a\":1,}", "{a:1}",
            "\"\\x\"", "\"\\uD800\"", "\"\\uDC00\"", "\"\\uD800\\u0041\"",
            "01", "-", "1.", "1e", "1e+", "tru", "truth", "nul", "\"raw\nnewline\""}) {
        expect_rejected(bad);
    }
    expect_rejected(std::string_view("\"\xC0\x80\"", 4)); // overlong UTF-8
    expect_rejected(std::string_view("\"\xED\xA0\x80\"", 5)); // encoded surrogate
    expect_rejected(std::string_view("\"\xF4\x90\x80\x80\"", 6)); // > U+10FFFF
    expect_rejected(std::string_view("\"\xE2\x82\"", 4)); // truncated UTF-8

    limits shallow;
    shallow.max_depth = 2;
    expect_rejected("[[[\"x\"]]]", shallow);
}

void test_utf8_and_callback_failure() {
    const std::string json = "{\"s\":\"é😀\\uD834\\uDD1E\"}";
    const std::string expected = "é😀𝄞\n";
    assert(parse_chunks(json, 1, mode::all_strings).text == expected);

    limits tiny;
    tiny.output_chunk_bytes = 4;
    const auto prefix_mismatch = parse_chunks("{\"s\":\"data😀\"}", 1, mode::all_strings, tiny);
    assert(prefix_mismatch.text == "data😀\n");
    assert(prefix_mismatch.max_chunk <= 4);

    bool threw = false;
    try {
        extractor stream(mode::all_strings, [](std::string_view) { return false; }, limits{8, 4});
        stream.consume("{\"s\":\"abcdef\"}");
        stream.finish();
    } catch (const std::exception &) { threw = true; }
    assert(threw);
}

void test_fast_ascii_run_boundaries() {
    ordered_json value = ordered_json::object();
    value["visible"] = "datax with tab\t, then emoji 😀 and a long ascii tail";
    value["data"] = "must be skipped";
    value["url"] = "data:text/plain,also skipped";
    value["base64"] = ordered_json::array({"nested media skip"});
    value["after"] = "still visible";
    const std::string encoded = value.dump(-1, ' ', false, ordered_json::error_handler_t::strict);
    const std::string expected = legacy(value);
    limits lim;
    lim.output_chunk_bytes = 4;
    lim.max_depth = 64;

    for (size_t split = 0; split <= encoded.size(); ++split) {
        std::string actual;
        size_t max_piece = 0;
        extractor stream(mode::all_strings, [&](std::string_view piece) {
            max_piece = std::max(max_piece, piece.size());
            actual.append(piece.data(), piece.size());
            return true;
        }, lim);
        stream.consume(std::string_view(encoded).substr(0, split));
        stream.consume(std::string_view(encoded).substr(split));
        stream.finish();
        assert(actual == expected);
        assert(max_piece <= lim.output_chunk_bytes);
    }

    // A long value behind a media key takes the skip fast path but still must
    // parse the closing quote and following member correctly.
    std::string large = "{\"audio\":\"";
    large.append(1024 * 1024, 'q');
    large += "\",\"after\":\"ok\"}";
    assert(parse_chunks(large, 257, mode::all_strings, lim).text == "ok\n");
}

void test_malformed_byte_fuzz() {
    std::mt19937 rng(0x4a17u);
    size_t rejected = 0;
    size_t nlohmann_raw_nul_extensions = 0;
    static constexpr char hex[] = "0123456789ABCDEF";
    const char * trace_env = std::getenv("LLAMA_ARCHIVE_TEXT_FUZZ_TRACE");
    const bool trace = trace_env != nullptr && trace_env[0] == '1';
    for (size_t trial = 0; trial < 10000; ++trial) {
        const size_t length = rng() % 48;
        std::string input(length, '\0');
        for (char & c : input) c = static_cast<char>(rng() & 0xff);
        auto trace_input = [&](const char * stage) {
            if (!trace) return;
            std::cerr << "fuzz " << stage << ": trial=" << trial << " length=" << input.size() << " hex=";
            for (unsigned char c : input) std::cerr << hex[c >> 4] << hex[c & 0x0f];
            std::cerr << '\n' << std::flush;
        };
        trace_input("before-oracle");
        const bool has_raw_nul = input.find('\0') != std::string::npos;
        const bool nlohmann_accepts = ordered_json::accept(input);
        if (trace) std::cerr << "fuzz after-oracle: trial=" << trial << " accepted=" << nlohmann_accepts << '\n' << std::flush;
        if (has_raw_nul && nlohmann_accepts) ++nlohmann_raw_nul_extensions;
        // nlohmann's string adapter treats an embedded raw NUL as end-of-input
        // and may accept a valid prefix. Raw NUL is not valid JSON input; the
        // streaming extractor must consume and reject the complete byte span.
        const bool oracle_accepts = nlohmann_accepts && !has_raw_nul;
        bool stream_accepts = false;
        std::string parser_error;
        trace_input("before-extractor");
        try {
            // A 48-byte input cannot contain more than 24 nested containers,
            // so this bound does not exclude any valid fuzz input.
            extractor stream(mode::all_strings, [](std::string_view) { return true; }, limits{64, 32});
            for (char c : input) stream.consume(&c, 1);
            stream.finish();
            stream_accepts = true;
        } catch (const std::exception & e) {
            parser_error = e.what();
            ++rejected;
        }
        if (trace) std::cerr << "fuzz after-extractor: trial=" << trial << " accepted=" << stream_accepts
                             << " error=" << parser_error << '\n' << std::flush;
        if (stream_accepts != oracle_accepts) {
            std::cerr << "archive JSON fuzz disagreement: trial=" << trial
                      << " length=" << input.size()
                      << " oracle_accepts=" << oracle_accepts
                      << " stream_accepts=" << stream_accepts
                      << " parser_error=" << parser_error << " input_hex=";
            for (unsigned char c : input) std::cerr << hex[c >> 4] << hex[c & 0x0f];
            std::cerr << '\n';
            throw std::runtime_error("stream parser and JSON oracle acceptance differ");
        }
    }
    assert(rejected > 900);
    assert(nlohmann_raw_nul_extensions > 0);
    std::cout << "nlohmann raw-NUL prefix accepts isolated: " << nlohmann_raw_nul_extensions << '\n';
}

void test_raw_nul_is_not_end_of_json() {
    const std::string input("8\0not-json", 10);
    assert(ordered_json::accept(input)); // nlohmann string-adapter extension.
    expect_rejected(input);              // Strict byte-stream JSON consumes all bytes.
}

} // namespace

int main() {
    try {
        std::cerr << "test_differential_and_splits\n" << std::flush;
        test_differential_and_splits();
        std::cerr << "test_root_content_presence_and_duplicates\n" << std::flush;
        test_root_content_presence_and_duplicates();
        std::cerr << "test_scoped_single_pass_differential\n" << std::flush;
        test_scoped_single_pass_differential();
        std::cerr << "test_large_string_is_chunked\n" << std::flush;
        test_large_string_is_chunked();
        std::cerr << "test_strict_rejection\n" << std::flush;
        test_strict_rejection();
        std::cerr << "test_utf8_and_callback_failure\n" << std::flush;
        test_utf8_and_callback_failure();
        std::cerr << "test_fast_ascii_run_boundaries\n" << std::flush;
        test_fast_ascii_run_boundaries();
        std::cerr << "test_malformed_byte_fuzz\n" << std::flush;
        test_malformed_byte_fuzz();
        test_raw_nul_is_not_end_of_json();
        std::cout << "archive text stream tests passed\n";
    } catch (const std::exception & e) {
        std::cerr << "archive text stream test failed: " << e.what() << '\n' << std::flush;
        return 1;
    }
    return 0;
}
