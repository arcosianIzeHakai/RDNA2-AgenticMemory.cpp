// CPU-only authenticated, disk-backed archive suffix index tests.
#include "server-disk-suffix-index.h"
#include "suffix-automaton.h"
#include "hash/hash.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace dsi = server_disk_suffix_index;
using llama_storage::stream_options;
using llama_storage::stream_result;
using llama_storage::verified_reader;
using llama_storage::write_sink;

static uint64_t checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
    throw std::runtime_error("disk suffix index check failed"); } } while (0)

struct fixture_root {
    fs::path path;
    ~fixture_root() { std::fprintf(stderr, "disk suffix index fixture retained at %s\n", path.string().c_str()); }
};

static fs::path new_root() {
    return fs::path("D:/Codex/work/RDNA2-16GB-Runtime/.disk-suffix-index") /
            ("fixture-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

struct source_data {
    std::string key;
    std::string payload_sha256;
    llama_tokens tokens;
};

static std::string scope_hash(const std::string & label) {
    return hash_sha256_hex(label.data(), label.size());
}

static std::string payload_hash(const llama_tokens & tokens) {
    static const char empty[] = "";
    return hash_sha256_hex(tokens.empty() ? empty : reinterpret_cast<const char *>(tokens.data()),
            tokens.size() * sizeof(llama_token));
}

static std::vector<source_data> make_sources(const std::vector<llama_tokens> & tokens) {
    std::vector<source_data> sources;
    sources.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        source_data item;
        item.key = "doc-" + std::to_string(i);
        item.tokens = tokens[i];
        item.payload_sha256 = payload_hash(item.tokens);
        sources.push_back(std::move(item));
    }
    return sources;
}

struct vector_sink final : write_sink {
    std::array<unsigned char, 4096> page{};
    std::vector<unsigned char> bytes;
    llama_storage::mutable_buffer acquire_buffer() override { return {page.data(), page.size()}; }
    bool pin_staging(llama_storage::staging_register_callback, llama_storage::staging_unregister_callback) override { return false; }
    void commit_buffer(size_t count) override {
        CHECK(count <= page.size());
        bytes.insert(bytes.end(), page.begin(), page.begin() + static_cast<std::ptrdiff_t>(count));
    }
    void append(const void * data, size_t count) override {
        CHECK(data || count == 0);
        if (count == 0) return;
        const auto * first = static_cast<const unsigned char *>(data);
        bytes.insert(bytes.end(), first, first + count);
    }
};

struct packaged_index {
    fs::path path;
    stream_options options;
    stream_result storage;
    dsi::descriptor format;
    uint64_t builder_resident_budget = 0;
    uint64_t builder_sqlite_cache_bytes = 0;
    uint64_t builder_scratch_bytes = 0;
};

static void write_index_bytes(const fs::path & root, const std::string & name,
        const std::vector<unsigned char> & bytes, const dsi::descriptor & format, packaged_index & result) {
    result.path = root / (name + ".llama-index");
    result.options.cache_root = root.u8string();
    result.options.logical_bytes = bytes.size();
    result.options.maximum_logical_bytes = std::max<uint64_t>(bytes.size(), 1);
    const fs::path staged_path = result.path.string() + ".new";
    auto writer = llama_storage::stream_writer::create(staged_path.u8string(), result.options);
    writer->append(bytes.data(), bytes.size());
    result.storage = writer->finish();
    writer->publish_as(result.path.u8string());
    result.format = format;
    CHECK(result.storage.logical_bytes == bytes.size());
}

static std::vector<unsigned char> build_memory_index(const fs::path & root, const std::string & name,
        const std::vector<source_data> & sources, const std::string & scope, uint32_t n_vocab,
        uint64_t resident_budget, bool chunked, uint8_t selected_channel = 1,
        const std::vector<llama_tokens> * alternate_channel = nullptr,
        dsi::descriptor * out_descriptor = nullptr) {
    const fs::path scratch = root / (name + "-scratch");
    dsi::builder builder(scratch, scope, n_vocab, resident_budget, 512ull * 1024 * 1024);
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto & source = sources[i];
        builder.begin_source(source.key, source.payload_sha256);
        const auto append_chunks = [&](const llama_tokens & tokens, uint8_t channel) {
            if (tokens.empty()) return;
            size_t at = 0;
            while (at < tokens.size()) {
                const size_t count = chunked ? std::min<size_t>(1 + ((at + i) % 31), tokens.size() - at) : tokens.size() - at;
                builder.append_tokens(tokens.data() + at, count, channel);
                at += count;
            }
        };
        append_chunks(source.tokens, 1);
        if (alternate_channel && i < alternate_channel->size()) append_chunks((*alternate_channel)[i], 2);
        builder.end_source(selected_channel);
    }
    vector_sink sink;
    const dsi::descriptor descriptor = builder.finish(sink);
    CHECK(descriptor.scope_sha256 == scope && descriptor.n_vocab == n_vocab);
    CHECK(descriptor.source_count == sources.size());
    CHECK(descriptor.logical_bytes == sink.bytes.size());
    if (out_descriptor) *out_descriptor = descriptor;
    return sink.bytes;
}

static packaged_index build_storage_index(const fs::path & root, const std::string & name,
        const std::vector<source_data> & sources, const std::string & scope, uint32_t n_vocab,
        uint64_t resident_budget, uint64_t disk_budget, bool chunked, uint64_t * elapsed_us = nullptr) {
    const fs::path scratch = root / (name + "-scratch");
    packaged_index result;
    result.path = root / (name + ".llama-index");
    result.options.cache_root = root.u8string();
    result.options.logical_bytes = llama_storage::unknown_logical_bytes;
    result.options.maximum_logical_bytes = disk_budget;
    const fs::path staged_path = result.path.string() + ".new";
    auto writer = llama_storage::stream_writer::create(staged_path.u8string(), result.options);
    const auto start = std::chrono::steady_clock::now();
    dsi::builder builder(scratch, scope, n_vocab, resident_budget, disk_budget);
    for (const auto & source : sources) {
        builder.begin_source(source.key, source.payload_sha256);
        size_t at = 0;
        while (at < source.tokens.size()) {
            const size_t count = chunked ? std::min<size_t>(1 + (at % 127), source.tokens.size() - at) : source.tokens.size() - at;
            builder.append_tokens(source.tokens.data() + at, count, 1);
            at += count;
        }
        builder.end_source(1);
    }
    result.format = builder.finish(*writer);
    result.builder_resident_budget = builder.resident_budget_bytes();
    result.builder_sqlite_cache_bytes = builder.sqlite_cache_used_bytes();
    result.builder_scratch_bytes = builder.scratch_file_bytes();
    result.storage = writer->finish();
    writer->publish_as(result.path.u8string());
    if (elapsed_us) *elapsed_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count());
    CHECK(result.format.scope_sha256 == scope && result.format.n_vocab == n_vocab);
    CHECK(result.format.source_count == sources.size());
    CHECK(result.format.logical_bytes == result.storage.logical_bytes);
    CHECK(result.builder_resident_budget == resident_budget);
    CHECK(result.builder_sqlite_cache_bytes <= resident_budget);
    CHECK(result.builder_scratch_bytes <= disk_budget);
    return result;
}

static std::shared_ptr<verified_reader> open_verified(const packaged_index & file) {
    auto reader = llama_storage::stream_reader::open(file.path.u8string(), file.storage, file.options);
    return std::shared_ptr<verified_reader>(std::move(reader));
}

// Fault-injection wrapper for bounded-reader failure cases. The optional cap
// prevents a malformed walk from spinning forever without additional I/O.
class fault_reader final : public verified_reader {
public:
    std::shared_ptr<verified_reader> inner;
    uint64_t read_calls = 0, read_call_limit = UINT64_MAX;
    bool partial_throw_next = false, workspace_busy_next = false;
    explicit fault_reader(std::shared_ptr<verified_reader> r) : inner(std::move(r)) {}
    uint64_t logical_size() const noexcept override { return inner->logical_size(); }
    stream_result descriptor() const override { return inner->descriptor(); }
    llama_storage::stream_provenance provenance() const noexcept override { return llama_storage::stream_provenance::expected_root; }
    void read_at(uint64_t off, void * dst, size_t n) override {
        if (++read_calls > read_call_limit) throw std::runtime_error("test reader call cap");
        if (workspace_busy_next) { workspace_busy_next=false; throw llama_storage::workspace_busy_error("test workspace pressure"); }
        if (partial_throw_next) {
            partial_throw_next = false;
            std::vector<unsigned char> tmp(n);
            inner->read_at(off,tmp.data(),n);
            const size_t partial = n ? std::max<size_t>(1,n/2) : 0;
            if (partial) std::memcpy(dst,tmp.data(),partial);
            throw std::runtime_error("test partial read failure");
        }
        inner->read_at(off,dst,n);
    }
    void visit_verified(uint64_t a,uint64_t b,const verified_consumer & c) override { inner->visit_verified(a,b,c); }
    void visit_verified_sequential(uint64_t a,uint64_t b,uint64_t c0,uint64_t d,const verified_consumer & c) override { inner->visit_verified_sequential(a,b,c0,d,c); }
    void prefetch_view_begin(uint64_t a,uint64_t b) override { inner->prefetch_view_begin(a,b); }
    llama_storage::stream_metrics verify_all() override { return inner->verify_all(); }
    llama_storage::stream_metrics diagnostic_raw_read() override { return inner->diagnostic_raw_read(); }
    llama_storage::stream_metrics metrics() const override { return inner->metrics(); }
    bool pin_staging(llama_storage::staging_register_callback a,llama_storage::staging_unregister_callback b) override { return inner->pin_staging(a,b); }
    void cancel_and_drain() noexcept override { inner->cancel_and_drain(); }
};

static bool same_match(const dsi::match & a, const dsi::match & b) {
    return a.source_key == b.source_key && a.payload_sha256 == b.payload_sha256 &&
            a.source_index == b.source_index && a.continuation_offset == b.continuation_offset &&
            a.matched_tokens == b.matched_tokens && a.continuation == b.continuation;
}

static bool match_empty(const dsi::match & value) {
    return value.source_key.empty() && value.payload_sha256.empty() && value.source_index == 0 &&
            value.continuation_offset == 0 && value.matched_tokens == 0 && value.continuation.empty();
}

static bool oracle(const std::vector<source_data> & sources, const llama_tokens & prompt,
        size_t max_tokens, dsi::match & out) {
    out = {};
    if (prompt.empty() || max_tokens == 0 || std::any_of(prompt.begin(), prompt.end(), [](llama_token t) { return t < 0; })) return false;
    size_t best_source = 0, best_start = 0, best_length = 0;
    for (size_t si = 0; si < sources.size(); ++si) {
        const auto & source = sources[si].tokens;
        for (size_t start = 0; start + 1 < source.size(); ++start) {
            const size_t limit = std::min(prompt.size(), source.size() - start - 1);
            for (size_t length = limit; length > 0; --length) {
                if (!std::equal(prompt.end() - static_cast<std::ptrdiff_t>(length), prompt.end(),
                        source.begin() + static_cast<std::ptrdiff_t>(start))) continue;
                if (length > best_length || (length == best_length && si == best_source && start > best_start)) {
                    best_source = si; best_start = start; best_length = length;
                }
                break;
            }
        }
    }
    if (!best_length) return false;
    out.source_key = sources[best_source].key;
    out.payload_sha256 = sources[best_source].payload_sha256;
    out.source_index = best_source;
    out.matched_tokens = best_length;
    out.continuation_offset = best_start + best_length;
    const auto & selected = sources[best_source].tokens;
    const size_t count = std::min(max_tokens, selected.size() - out.continuation_offset);
    out.continuation.assign(selected.begin() + static_cast<std::ptrdiff_t>(out.continuation_offset),
            selected.begin() + static_cast<std::ptrdiff_t>(out.continuation_offset + count));
    return !out.continuation.empty();
}

static void compare_query(const dsi::index & index, const std::vector<source_data> & sources,
        const common_suffix_automaton & memory_index, const llama_tokens & prompt, size_t cap) {
    dsi::match actual, expected, oracle_result;
    std::string error;
    const bool found = index.draft(prompt, cap, actual, error);
    CHECK(error.empty());
    common_suffix_automaton_match memory_match;
    const bool memory_found = memory_index.draft(prompt, cap, memory_match);
    const bool oracle_found = oracle(sources, prompt, cap, oracle_result);
    CHECK(found == memory_found && found == oracle_found);
    if (!found) { CHECK(match_empty(actual)); return; }
    expected.source_key = sources[memory_match.source_index].key;
    expected.payload_sha256 = sources[memory_match.source_index].payload_sha256;
    expected.source_index = memory_match.source_index;
    expected.continuation_offset = memory_match.continuation_offset;
    expected.matched_tokens = memory_match.matched_tokens;
    expected.continuation = memory_match.continuation;
    CHECK(same_match(actual, expected));
    CHECK(same_match(actual, oracle_result));
}

static packaged_index package_memory_index(const fs::path & root, const std::string & name,
        const std::vector<source_data> & sources, const std::string & scope, uint32_t n_vocab,
        uint64_t resident_budget, bool chunked, dsi::descriptor & descriptor,
        uint8_t selected_channel = 1, const std::vector<llama_tokens> * alternate_channel = nullptr) {
    const auto bytes = build_memory_index(root,name,sources,scope,n_vocab,resident_budget,chunked,
            selected_channel,alternate_channel,&descriptor);
    packaged_index packaged;
    write_index_bytes(root,name,bytes,descriptor,packaged);
    return packaged;
}

static void test_randomized_exhaustive_differential_and_channels(const fs::path & root) {
    std::vector<llama_tokens> token_sources = {{}, {0,1,0,1,2}, {0,1,0,1,2}, {9,10,11}, {12}};
    for (size_t i = 0; i < 16; ++i) {
        llama_tokens source;
        for (size_t j = 0; j < 18 + i; ++j)
            source.push_back(static_cast<llama_token>((i * 7 + j * 3 + (j >> 2)) % 64));
        token_sources.push_back(std::move(source));
    }
    const auto sources = make_sources(token_sources);
    const std::string scope = scope_hash("small-corpus-scope");
    dsi::descriptor direct_desc, chunked_desc;
    auto direct = package_memory_index(root,"small-direct",sources,scope,64,16*1024*1024,false,direct_desc);
    auto chunked = package_memory_index(root,"small-chunked",sources,scope,64,16*1024*1024,true,chunked_desc);
    CHECK(direct_desc.source_count > 16 && direct_desc.token_count == chunked_desc.token_count);
    auto direct_reader = open_verified(direct);
    auto chunked_reader = open_verified(chunked);
    std::string error;
    auto direct_index = dsi::index::open(direct_reader,scope,64,16*1024*1024,error);
    CHECK(direct_index && error.empty());
    auto chunked_index = dsi::index::open(chunked_reader,scope,64,16*1024*1024,error);
    CHECK(chunked_index && error.empty());
    common_suffix_automaton memory_index;
    std::vector<llama_tokens> raw_sources;
    for (const auto & source : sources) raw_sources.push_back(source.tokens);
    CHECK(memory_index.build(raw_sources,32*1024*1024));
    auto check_prompt = [&](const llama_tokens & prompt, size_t cap) {
        compare_query(*direct_index,sources,memory_index,prompt,cap);
        dsi::match a,b;
        std::string local_error;
        const bool found_a = direct_index->draft(prompt,cap,a,local_error);
        CHECK(local_error.empty());
        const bool found_b = chunked_index->draft(prompt,cap,b,local_error);
        CHECK(local_error.empty() && found_a == found_b);
        CHECK(!found_a || same_match(a,b));
    };
    llama_tokens prompt;
    std::function<void(size_t)> enumerate = [&](size_t remaining) {
        check_prompt(prompt,5);
        if (!remaining) return;
        for (const llama_token token : {llama_token(0),llama_token(1),llama_token(2),llama_token(63)}) {
            prompt.push_back(token);
            enumerate(remaining-1);
            prompt.pop_back();
        }
    };
    enumerate(4);
    check_prompt({63,0,63,0,1},2);

    const auto boundary_sources = make_sources({{10,11},{12,13}});
    dsi::descriptor boundary_desc;
    auto boundary_file = package_memory_index(root,"boundary",boundary_sources,scope,64,8*1024*1024,true,boundary_desc);
    auto boundary_reader = open_verified(boundary_file);
    auto boundary_index = dsi::index::open(boundary_reader,scope,64,8*1024*1024,error);
    CHECK(boundary_index && error.empty());
    dsi::match no_cross;
    CHECK(boundary_index->draft({11,12},8,no_cross,error));
    CHECK(error.empty() && no_cross.source_index==1 && no_cross.matched_tokens==1 &&
            no_cross.continuation_offset==1 && no_cross.continuation==llama_tokens({13}));
    CHECK(!boundary_index->draft({10,11},8,no_cross,error));
    CHECK(error.empty() && match_empty(no_cross));

    const std::vector<source_data> dual_source = make_sources({{1,2,3,4}});
    const std::vector<llama_tokens> content_channel = {{41,42,43,44}};
    dsi::descriptor content_desc;
    auto content_file = package_memory_index(root,"channel-content",dual_source,scope,64,8*1024*1024,
            true,content_desc,2,&content_channel);
    auto content_reader = open_verified(content_file);
    auto content_index = dsi::index::open(content_reader,scope,64,8*1024*1024,error);
    CHECK(content_index && error.empty());
    dsi::match content_match;
    CHECK(content_index->draft({41,42},2,content_match,error));
    CHECK(error.empty() && content_match.continuation == llama_tokens({43,44}));
    CHECK(!content_index->draft({1,2},2,no_cross,error));
    CHECK(error.empty() && match_empty(no_cross));

    dsi::match stale;
    stale.source_key = "sentinel";
    error.clear();
    CHECK(!direct_index->draft({0,64},4,stale,error));
    CHECK(!error.empty() && match_empty(stale));
    error.clear();
    stale.source_key = "sentinel";
    CHECK(!direct_index->draft({0,-1},4,stale,error));
    CHECK(!error.empty() && match_empty(stale));
}

static void test_invalid_source_tokens_fail_builder(const fs::path & root) {
    for (const llama_token invalid : {llama_token(-1),llama_token(64)}) {
        bool rejected = false;
        try {
            dsi::builder builder(root / ("invalid-source-" + std::to_string(invalid)),scope_hash("invalid-scope"),64,1024*1024,16*1024*1024);
            builder.begin_source("bad-source",payload_hash({}));
            builder.append_tokens(std::vector<llama_token>{0,1,invalid});
            builder.end_source();
        } catch (const std::exception &) { rejected = true; }
        CHECK(rejected);
    }
}

static std::vector<source_data> medium_corpus() {
    std::vector<llama_tokens> tokens(16);
    uint32_t state = 0x12345678u;
    for (size_t source = 0; source < tokens.size(); ++source) {
        tokens[source].reserve(512);
        for (size_t i = 0; i < 512; ++i) {
            state = state * 1664525u + 1013904223u;
            tokens[source].push_back(static_cast<llama_token>((state >> 8) % 127));
        }
    }
    return make_sources(tokens);
}

static void test_seven_sample_build_query_metrics(const fs::path & root) {
    const auto sources = medium_corpus();
    const auto scope = scope_hash("disk-index-medium-metrics");
    std::vector<uint64_t> build_samples;
    packaged_index last;
    for (unsigned rep = 0; rep < 7; ++rep) {
        uint64_t elapsed = 0;
        last = build_storage_index(root,"metric-index-"+std::to_string(rep),sources,scope,128,
                8*1024*1024,256*1024*1024,true,&elapsed);
        build_samples.push_back(elapsed);
    }
    auto reader = open_verified(last);
    std::string error;
    auto index = dsi::index::open(reader,scope,128,8*1024*1024,error);
    CHECK(index && error.empty());
    std::vector<llama_tokens> raw_sources;
    for (const auto & source : sources) raw_sources.push_back(source.tokens);
    common_suffix_automaton memory_index;
    CHECK(memory_index.build(raw_sources,16*1024*1024));
    const llama_tokens prompt(sources[0].tokens.begin()+100,sources[0].tokens.begin()+164);
    dsi::match expected;
    CHECK(oracle(sources,prompt,8,expected));
    std::vector<uint64_t> query_samples;
    std::vector<uint64_t> query_read_calls;
    std::vector<uint64_t> query_cache_misses;
    const auto workspace_before = llama_storage::shared_workspace().snapshot();
    for (unsigned rep = 0; rep < 7; ++rep) {
        const uint64_t calls_before = index->reader_read_calls();
        const uint64_t misses_before = index->cache_misses();
        const auto start = std::chrono::steady_clock::now();
        dsi::match actual;
        CHECK(index->draft(prompt,8,actual,error));
        const uint64_t elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-start).count());
        CHECK(error.empty() && same_match(actual,expected));
        query_samples.push_back(elapsed);
        const uint64_t read_delta = index->reader_read_calls()-calls_before;
        query_read_calls.push_back(read_delta);
        query_cache_misses.push_back(index->cache_misses()-misses_before);
        CHECK(read_delta <= 4*(prompt.size()+8)+256);
    }
    const auto workspace_after = llama_storage::shared_workspace().snapshot();
    CHECK(workspace_after.reserved_bytes == workspace_before.reserved_bytes);
    CHECK(last.format.logical_bytes == last.storage.logical_bytes);
    std::fprintf(stderr,"disk_suffix_index_metrics sources=%llu tokens=%llu states=%llu slots=%llu logical_bytes=%llu physical_bytes=%llu workspace_peak=%llu builder_budget=%llu builder_sqlite_cache=%llu builder_scratch_bytes=%llu index_budget=%llu build_us=",
            static_cast<unsigned long long>(last.format.source_count),static_cast<unsigned long long>(last.format.token_count),
            static_cast<unsigned long long>(last.format.state_count),static_cast<unsigned long long>(last.format.transition_slots),
            static_cast<unsigned long long>(last.storage.logical_bytes),static_cast<unsigned long long>(last.storage.physical_bytes),
            static_cast<unsigned long long>(last.storage.metrics.workspace_peak_bytes),
            static_cast<unsigned long long>(last.builder_resident_budget),
            static_cast<unsigned long long>(last.builder_sqlite_cache_bytes),
            static_cast<unsigned long long>(last.builder_scratch_bytes),
            static_cast<unsigned long long>(index->resident_budget_bytes()));
    for (size_t i=0;i<build_samples.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(build_samples[i]));
    std::fprintf(stderr," query_us=");
    for (size_t i=0;i<query_samples.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(query_samples[i]));
    std::fprintf(stderr," read_at_calls=");
    for (size_t i=0;i<query_read_calls.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(query_read_calls[i]));
    std::fprintf(stderr," cache_misses=");
    for (size_t i=0;i<query_cache_misses.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(query_cache_misses[i]));
    std::fputc('\n',stderr);
}

static void test_query_prefix_beyond_corpus_is_exact_and_bounded(const fs::path & root) {
    const auto sources = make_sources({{1,2,3,4},{2,3,6,7}});
    const auto scope = scope_hash("exact-query-corpus-bound");
    const auto file = build_storage_index(root,"query-bound",sources,scope,16,
            2*1024*1024,16*1024*1024,true);
    auto reader = open_verified(file);
    std::string error;
    auto index = dsi::index::open(reader,scope,16,128*1024,error);
    CHECK(index && error.empty() && index->token_count()==8);
    for (const llama_tokens tail : {llama_tokens{1,2},llama_tokens{2,3},llama_tokens{1,2,3,4,2,3},llama_tokens{0,0}}) {
        llama_tokens query(500000,0);
        std::copy(tail.begin(),tail.end(),query.end()-tail.size());
        dsi::match expected, actual;
        const bool want = oracle(sources,query,8,expected);
        const auto hits_before = index->cache_hits();
        const auto reads_before = index->reader_read_calls();
        const bool got = index->draft(query,8,actual,error);
        CHECK(got==want && error.empty() && same_match(expected,actual));
        // Counter bounds prove that the SAM walk does not process 500K old
        // prefix tokens. Wall-time thresholds would be scheduler-dependent.
        CHECK(index->cache_hits()-hits_before<=256);
        CHECK(index->reader_read_calls()-reads_before<=32);
    }
    llama_tokens invalid_prefix(500000,0);
    invalid_prefix.front()=-1;
    invalid_prefix[invalid_prefix.size()-2]=1;
    invalid_prefix.back()=2;
    dsi::match rejected;
    CHECK(!index->draft(invalid_prefix,8,rejected,error));
    CHECK(error.find("outside vocabulary")!=std::string::npos && match_empty(rejected));
}

static void test_large_corpus_small_resident_budget(const fs::path & root) {
    constexpr uint32_t vocab = 70001;
    llama_tokens tokens;
    tokens.reserve(70000);
    for (uint32_t token = 1; token <= 70000; ++token) tokens.push_back(static_cast<llama_token>(token));
    const std::string source_key = "large-sequential-source";
    const std::string source_hash = payload_hash(tokens);
    std::vector<source_data> sources = {{source_key,source_hash,std::move(tokens)}};
    const auto scope = scope_hash("disk-index-large-corpus");
    const uint64_t source_token_bytes = sources.front().tokens.size()*sizeof(llama_token);
    constexpr uint64_t resident_budget = 2*1024*1024;
    uint64_t build_us = 0;
    auto file = build_storage_index(root,"large-index",sources,scope,vocab,resident_budget,
            512ull*1024*1024,true,&build_us);
    CHECK(file.format.token_count == 70000 && file.format.source_count == 1);
    CHECK(file.format.logical_bytes > 128*1024);
    const llama_tokens long_prompt(sources.front().tokens.begin()+200,sources.front().tokens.begin()+8400);
    const llama_tokens short_prompt(sources.front().tokens.begin()+20000,sources.front().tokens.begin()+20064);
    const uint64_t long_match_length = long_prompt.size();
    const uint64_t long_continuation_offset = 8400;
    const uint64_t short_match_length = short_prompt.size();
    const uint64_t short_continuation_offset = 20064;
    sources.clear();
    sources.shrink_to_fit();
    const auto workspace_before = llama_storage::shared_workspace().snapshot();
    auto reader = open_verified(file);
    std::string error;
    constexpr uint64_t query_budget = 256*1024;
    auto index = dsi::index::open(reader,scope,vocab,query_budget,error);
    CHECK(index && error.empty());
    CHECK(index->resident_budget_bytes() == query_budget);
    CHECK(index->source_count() == 1 && index->token_count() == 70000);
    CHECK(index->state_count() == file.format.state_count && index->transition_slots() == file.format.transition_slots);
    std::vector<uint64_t> long_query_us, long_query_reads, short_query_us, short_query_reads, short_query_misses;
    for (unsigned rep=0;rep<7;++rep) {
        const uint64_t long_calls_before = index->reader_read_calls();
        const auto start = std::chrono::steady_clock::now();
        dsi::match found;
        CHECK(index->draft(long_prompt,8,found,error));
        const uint64_t elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-start).count());
        CHECK(error.empty() && found.source_key == source_key && found.payload_sha256 == source_hash);
        CHECK(found.source_index == 0 && found.matched_tokens == long_match_length);
        CHECK(found.continuation_offset == long_continuation_offset);
        CHECK(found.continuation == llama_tokens({8401,8402,8403,8404,8405,8406,8407,8408}));
        long_query_us.push_back(elapsed);
        const uint64_t long_read_delta = index->reader_read_calls()-long_calls_before;
        long_query_reads.push_back(long_read_delta);
        CHECK(long_read_delta <= 4*long_prompt.size()+256);

        const uint64_t short_calls_before = index->reader_read_calls();
        const uint64_t short_misses_before = index->cache_misses();
        const auto short_start = std::chrono::steady_clock::now();
        CHECK(index->draft(short_prompt,8,found,error));
        const uint64_t short_elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-short_start).count());
        CHECK(error.empty() && found.matched_tokens == short_match_length && found.continuation_offset == short_continuation_offset);
        CHECK(found.continuation == llama_tokens({20065,20066,20067,20068,20069,20070,20071,20072}));
        short_query_us.push_back(short_elapsed);
        const uint64_t short_read_delta = index->reader_read_calls()-short_calls_before;
        short_query_reads.push_back(short_read_delta);
        short_query_misses.push_back(index->cache_misses()-short_misses_before);
        CHECK(short_read_delta <= 4*short_prompt.size()+256);
    }
    CHECK(source_token_bytes > query_budget);
    const uint64_t index_reads_total = index->reader_read_calls();
    const uint64_t index_cache_hits = index->cache_hits();
    const uint64_t index_cache_misses = index->cache_misses();
    index.reset();
    reader.reset();
    const auto workspace_after = llama_storage::shared_workspace().snapshot();
    CHECK(workspace_after.reserved_bytes == workspace_before.reserved_bytes);
    std::fprintf(stderr,"disk_suffix_index_large token_bytes=%llu query_resident_budget=%llu builder_budget=%llu builder_sqlite_cache=%llu builder_scratch_bytes=%llu logical_bytes=%llu storage_bytes=%llu storage_workspace_peak=%llu index_read_calls=%llu index_cache_hits=%llu index_cache_misses=%llu builder_us=%llu long_query_us=",
            static_cast<unsigned long long>(source_token_bytes),static_cast<unsigned long long>(query_budget),
            static_cast<unsigned long long>(resident_budget),static_cast<unsigned long long>(file.builder_sqlite_cache_bytes),
            static_cast<unsigned long long>(file.builder_scratch_bytes),static_cast<unsigned long long>(file.storage.logical_bytes),
            static_cast<unsigned long long>(file.storage.physical_bytes),
            static_cast<unsigned long long>(file.storage.metrics.workspace_peak_bytes),
            static_cast<unsigned long long>(index_reads_total),static_cast<unsigned long long>(index_cache_hits),
            static_cast<unsigned long long>(index_cache_misses),static_cast<unsigned long long>(build_us));
    for (size_t i=0;i<long_query_us.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(long_query_us[i]));
    std::fprintf(stderr," short_query_us=");
    for (size_t i=0;i<short_query_us.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(short_query_us[i]));
    std::fprintf(stderr," long_query_read_at_calls=");
    for (size_t i=0;i<long_query_reads.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(long_query_reads[i]));
    std::fprintf(stderr," short_query_read_at_calls=");
    for (size_t i=0;i<short_query_reads.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(short_query_reads[i]));
    std::fprintf(stderr," short_query_cache_misses=");
    for (size_t i=0;i<short_query_misses.size();++i) std::fprintf(stderr,"%s%llu",i?",":"",static_cast<unsigned long long>(short_query_misses[i]));
    std::fputc('\n',stderr);
}

static uint32_t read_u32_le(const std::vector<unsigned char> & bytes, size_t offset) {
    CHECK(offset <= bytes.size() && bytes.size()-offset >= 4);
    return uint32_t(bytes[offset]) | (uint32_t(bytes[offset+1])<<8) |
            (uint32_t(bytes[offset+2])<<16) | (uint32_t(bytes[offset+3])<<24);
}

static uint64_t read_u64_le(const std::vector<unsigned char> & bytes, size_t offset) {
    CHECK(offset <= bytes.size() && bytes.size()-offset >= 8);
    uint64_t value = 0;
    for (unsigned i=0;i<8;++i) value |= uint64_t(bytes[offset+i]) << (8*i);
    return value;
}

static void write_u32_le(std::vector<unsigned char> & bytes, size_t offset, uint32_t value) {
    CHECK(offset <= bytes.size() && bytes.size()-offset >= 4);
    for (unsigned i=0;i<4;++i) bytes[offset+i] = static_cast<unsigned char>(value>>(8*i));
}

static void write_u64_le(std::vector<unsigned char> & bytes, size_t offset, uint64_t value) {
    CHECK(offset <= bytes.size() && bytes.size()-offset >= 8);
    for (unsigned i=0;i<8;++i) bytes[offset+i] = static_cast<unsigned char>(value>>(8*i));
}

static bool malformed_index_rejected(const fs::path & root, const std::string & name,
        const std::vector<unsigned char> & bytes, const std::string & scope, uint32_t vocab,
        const dsi::descriptor & descriptor, const llama_tokens & trigger_prompt = {0,1,2,3}) {
    packaged_index file;
    write_index_bytes(root,name,bytes,descriptor,file);
    std::string error;
    try {
        auto reader = open_verified(file);
        auto index = dsi::index::open(reader,scope,vocab,16*1024*1024,error);
        if (!index) return !error.empty();
        dsi::match stale;
        stale.source_key = "stale-sentinel";
        const bool found = index->draft(trigger_prompt,8,stale,error);
        return !found && !error.empty() && match_empty(stale);
    } catch (const std::exception &) {
        return true;
    }
}

static void require_suffix_link_rejected(const fs::path & root, const std::string & name,
        const std::vector<unsigned char> & bytes, const std::string & scope, uint32_t vocab,
        const dsi::descriptor & descriptor) {
    packaged_index file;
    write_index_bytes(root,name,bytes,descriptor,file);
    auto limited = std::make_shared<fault_reader>(open_verified(file));
    limited->read_call_limit = 64;
    std::string error;
    auto index = dsi::index::open(limited,scope,vocab,64*1024,error);
    CHECK(index && error.empty()); // storage framing and expected-root authentication succeeded
    dsi::match stale; stale.source_key="sentinel";
    const bool found = index->draft({1,31},4,stale,error);
    CHECK(!found && match_empty(stale) && error.find("suffix-link") != std::string::npos);
    CHECK(limited->read_calls <= limited->read_call_limit);
}

static uint64_t test_token_hash(uint32_t t) {
    uint64_t x = uint64_t(t) + 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static uint64_t root_transition_target(const std::vector<unsigned char> & bytes, uint32_t token) {
    const uint64_t slot_off = read_u64_le(bytes,80);
    const size_t root = static_cast<size_t>(read_u64_le(bytes,72));
    const uint64_t off = read_u64_le(bytes,root+32), cap = read_u64_le(bytes,root+40);
    CHECK(cap && !(cap & (cap-1)));
    uint64_t slot = test_token_hash(token) & (cap-1);
    for (uint64_t probe=0; probe<cap; ++probe) {
        const size_t entry = static_cast<size_t>(slot_off + (off+slot)*16);
        const uint32_t got = read_u32_le(bytes,entry);
        if (got == token) return read_u64_le(bytes,entry+8);
        if (got == 0xffffffffu) break;
        slot = (slot+1)&(cap-1);
    }
    throw std::runtime_error("test root transition missing");
}

static void test_malformed_suffix_walks_are_bounded(const fs::path & root) {
    const auto sources = make_sources({{1,2,3,4,5,6}});
    const std::string scope = scope_hash("malformed-suffix-links");
    dsi::descriptor descriptor;
    const auto bytes = build_memory_index(root,"suffix-link-source",sources,scope,64,16*1024*1024,true,1,nullptr,&descriptor);
    const uint64_t state_off = read_u64_le(bytes,72);
    const uint64_t a = root_transition_target(bytes,1);
    const uint64_t b = root_transition_target(bytes,2);
    CHECK(a != 0 && b != 0 && a != b);
    const auto state_len = [&](uint64_t id) { return read_u64_le(bytes,static_cast<size_t>(state_off+id*48)); };
    CHECK(state_len(a)>0 && state_len(b)>=state_len(a));

    // Each malformed walk must fail closed. A reader call cap is also applied
    // so a broken cycle cannot hang the test if it repeatedly revisits cached pages.
    auto self = bytes;
    write_u64_le(self,static_cast<size_t>(state_off+a*48+8),a);
    require_suffix_link_rejected(root,"suffix-self-link",self,scope,64,descriptor);

    auto nondecreasing = bytes;
    write_u64_le(nondecreasing,static_cast<size_t>(state_off+a*48+8),b);
    require_suffix_link_rejected(root,"suffix-nondecreasing-link",nondecreasing,scope,64,descriptor);

    auto cycle = nondecreasing;
    write_u64_le(cycle,static_cast<size_t>(state_off+b*48+8),a);
    require_suffix_link_rejected(root,"suffix-two-state-cycle",cycle,scope,64,descriptor);
}

static void test_partial_cache_fill_failure_cannot_publish_stale_page(const fs::path & root) {
    const auto sources = make_sources({{1,2,3,4,5,6,7,8}});
    const std::string scope = scope_hash("partial-cache-fill-failure");
    dsi::descriptor descriptor;
    const auto bytes = build_memory_index(root,"partial-fill-source",sources,scope,32,16*1024*1024,true,1,nullptr,&descriptor);
    packaged_index file;
    write_index_bytes(root,"partial-fill-valid",bytes,descriptor,file);
    auto injected = std::make_shared<fault_reader>(open_verified(file));
    std::string error;
    auto index = dsi::index::open(injected,scope,32,64*1024,error);
    CHECK(index && error.empty());

    // The first demand miss partially overwrites the chosen page then throws.
    // A subsequent request must fail closed (and clear output), never consume
    // bytes left under the evicted page's old cache tag.
    injected->partial_throw_next = true;
    dsi::match first; first.source_key="stale-first";
    CHECK(!index->draft({1,2},3,first,error));
    CHECK(!injected->partial_throw_next && !error.empty() && match_empty(first));
    dsi::match second; second.source_key="stale-second";
    CHECK(!index->draft({1,2},3,second,error));
    CHECK(!error.empty() && match_empty(second));
}

static void test_scratch_directory_pins(const fs::path & root) {
#if defined(_WIN32)
    const fs::path parent = root / "scratch-pin-parent";
    const fs::path scratch = parent / "private-scratch";
    const fs::path moved_scratch = parent / "private-scratch-moved";
    const fs::path moved_parent = root / "scratch-pin-parent-moved";
    CHECK(fs::create_directory(parent));
    {
        auto builder = std::make_unique<dsi::builder>(scratch,scope_hash("scratch-pin"),64,1024*1024);
        CHECK(fs::is_directory(parent) && fs::is_directory(scratch));
        std::error_code scratch_ec, parent_ec;
        fs::rename(scratch,moved_scratch,scratch_ec);
        fs::rename(parent,moved_parent,parent_ec);
        CHECK(bool(scratch_ec) && bool(parent_ec));
        CHECK(fs::is_directory(parent) && fs::is_directory(scratch));
        CHECK(!fs::exists(moved_scratch) && !fs::exists(moved_parent));
    }
    std::error_code ec;
    fs::rename(scratch,moved_scratch,ec);
    CHECK(!ec && fs::is_directory(moved_scratch));
    fs::rename(parent,moved_parent,ec);
    CHECK(!ec && fs::is_directory(moved_parent / "private-scratch-moved"));

    // Directory symlink creation may be unavailable without Windows developer
    // mode or privilege. If available, the builder must reject the reparse path.
    const fs::path link = root / "scratch-reparse-link";
    ec.clear();
    fs::create_directory_symlink(root,link,ec);
    if (ec) {
        std::fprintf(stderr,"scratch reparse test skipped: directory symlink unavailable (%s)\n",ec.message().c_str());
    } else {
        bool rejected = false;
        try {
            dsi::builder builder(link,scope_hash("scratch-reparse"),64,1024*1024);
        } catch (const std::exception &) {
            rejected = true;
        }
        CHECK(rejected && fs::is_symlink(fs::symlink_status(link)));
    }
#else
    (void) root;
#endif
}

static void test_trusted_root_scope_provenance_and_format_rejection(const fs::path & root) {
    const auto sources = make_sources({{1,2,3,4,5,6,7,8},{9,10,11}});
    const std::string scope = scope_hash("format-validation-scope");
    dsi::descriptor descriptor;
    const auto bytes = build_memory_index(root,"format-source",sources,scope,32,16*1024*1024,true,1,nullptr,&descriptor);
    packaged_index valid;
    write_index_bytes(root,"format-valid",bytes,descriptor,valid);
    auto reader = open_verified(valid);
    CHECK(reader->provenance() == llama_storage::stream_provenance::expected_root);
    std::string error;
    error.clear();
    CHECK(!dsi::index::open(reader,scope_hash("wrong-scope"),32,16*1024*1024,error));
    CHECK(!error.empty());
    error.clear();
    CHECK(!dsi::index::open(open_verified(valid),scope,31,16*1024*1024,error));
    CHECK(!error.empty());
    error.clear();
    auto valid_index = dsi::index::open(open_verified(valid),scope,32,16*1024*1024,error);
    CHECK(valid_index && error.empty());

    // A self-described storage root is not accepted as trusted provenance.
    auto untrusted = llama_storage::stream_reader::open_self_checked_user_file(valid.path.u8string(),valid.options);
    CHECK(untrusted && untrusted->provenance() == llama_storage::stream_provenance::self_checked_user_file);
    std::shared_ptr<verified_reader> untrusted_reader(std::move(untrusted));
    error.clear();
    CHECK(!dsi::index::open(untrusted_reader,scope,32,16*1024*1024,error));
    CHECK(!error.empty());

    // Header u64 sections: sources@56, tokens@64, states@72, slots@80,
    // logical EOF@88. Each must be checked with overflow-safe bounds.
    for (const size_t offset : {size_t(56),size_t(64),size_t(72),size_t(80),size_t(88)}) {
        auto malformed = bytes;
        write_u64_le(malformed,offset,std::numeric_limits<uint64_t>::max());
        CHECK(malformed_index_rejected(root,"bad-offset-"+std::to_string(offset),malformed,scope,32,descriptor));
    }
    auto truncated = bytes;
    CHECK(truncated.size() > 1);
    truncated.resize(truncated.size()-1);
    CHECK(malformed_index_rejected(root,"truncated-logical",truncated,scope,32,descriptor));

    auto bad_source_record = bytes;
    write_u32_le(bad_source_record,256,257); // u16 key length plus the first reserved bytes
    CHECK(malformed_index_rejected(root,"bad-source-record",bad_source_record,scope,32,descriptor,{1,2}));

    const uint64_t token_offset = read_u64_le(bytes,64);
    CHECK(token_offset <= bytes.size() && bytes.size()-static_cast<size_t>(token_offset) >= 4);
    auto bad_token_id = bytes;
    write_u32_le(bad_token_id,static_cast<size_t>(token_offset)+4,32); // corrupt the second token used by prompt {1}'s continuation
    CHECK(malformed_index_rejected(root,"bad-token-id",bad_token_id,scope,32,descriptor,{1}));

    const uint64_t state_offset = read_u64_le(bytes,72);
    const uint64_t transition_offset = read_u64_le(bytes,80);
    const uint64_t state_count = read_u64_le(bytes,40);
    bool changed_transition = false;
    llama_token corrupt_transition_token = -1;
    auto bad_transition = bytes;
    for (uint64_t state=0;state<1 && !changed_transition;++state) {
        const size_t record = static_cast<size_t>(state_offset + state*48);
        const uint64_t slot_offset = read_u64_le(bytes,record+32);
        const uint64_t capacity = read_u64_le(bytes,record+40);
        for (uint64_t slot=0;slot<capacity;++slot) {
            const size_t entry = static_cast<size_t>(transition_offset + (slot_offset+slot)*16);
            const uint32_t token = read_u32_le(bytes,entry);
            if (token == 0xffffffffu) continue;
            write_u64_le(bad_transition,entry+8,state_count);
            corrupt_transition_token = static_cast<llama_token>(token);
            changed_transition = true;
            break;
        }
    }
    CHECK(changed_transition);
    CHECK(corrupt_transition_token >= 0);
    CHECK(malformed_index_rejected(root,"bad-transition-target",bad_transition,scope,32,descriptor,{corrupt_transition_token}));

    auto bad_magic = bytes;
    bad_magic[0] ^= 0x40;
    CHECK(malformed_index_rejected(root,"bad-magic",bad_magic,scope,32,descriptor));

    // Physical tamper/truncation remains rejected under the original trusted
    // Merkle root; a resulting query must never publish its prior output.
    const auto exercise_bad_storage = [&](const fs::path & path) {
        packaged_index bad = valid;
        bad.path = path;
        bool rejected = false;
        try {
            auto bad_reader = open_verified(bad);
            error.clear();
            auto bad_index = dsi::index::open(bad_reader,scope,32,16*1024*1024,error);
            if (!bad_index) rejected = !error.empty();
            else {
                dsi::match stale;
                stale.source_key = "stale-sentinel";
                const bool found = bad_index->draft({1,2},4,stale,error);
                rejected = !found && !error.empty() && match_empty(stale);
            }
        } catch (const std::exception &) { rejected = true; }
        CHECK(rejected);
    };
    const fs::path bitflip_path = root / "physical-bitflip.llama-index";
    fs::copy_file(valid.path,bitflip_path);
    {
        std::fstream file(bitflip_path,std::ios::binary|std::ios::in|std::ios::out);
        CHECK(bool(file));
        char byte=0; file.read(&byte,1); CHECK(bool(file)); byte^=0x55;
        file.seekp(0); file.write(&byte,1); file.flush(); CHECK(bool(file));
    }
    exercise_bad_storage(bitflip_path);
    const fs::path truncated_path = root / "physical-truncated.llama-index";
    fs::copy_file(valid.path,truncated_path);
    fs::resize_file(truncated_path,1);
    exercise_bad_storage(truncated_path);
}

static void test_semantic_channel_cleanup_and_temporary_pressure(const fs::path & root) {
    const auto scope=scope_hash("semantic-channel-cleanup");
    const fs::path scratch=root/"exact-cleanup";
    vector_sink output;
    dsi::builder builder(scratch,scope,64,1024*1024);
    builder.begin_source("semantic",payload_hash({1,2,3,4}));
    builder.append_tokens(llama_tokens{40,41},1);
    builder.append_tokens(llama_tokens{1,2,3,4},4);
    builder.end_source(4);
    const auto descriptor=builder.finish(output);
    CHECK(descriptor.token_count==4);
#if defined(_WIN32)
    std::string cleanup_error;
    CHECK(builder.close_and_discard_scratch(cleanup_error) && cleanup_error.empty());
    CHECK(!fs::exists(scratch));
    CHECK(builder.resident_budget_bytes()==0);
    const fs::path guarded=root/"nonempty-cleanup";
    dsi::builder failed(guarded,scope,64,1024*1024);
    { std::ofstream sentinel(guarded/"foreign.txt"); sentinel<<"preserve"; }
    CHECK(!failed.close_and_discard_scratch(cleanup_error) && !cleanup_error.empty());
    CHECK(fs::exists(guarded/"foreign.txt"));
    CHECK(!fs::exists(guarded/"sam-build.sqlite"));
#endif
    packaged_index file;
    write_index_bytes(root,"temporary-pressure",output.bytes,descriptor,file);
    auto reader=std::make_shared<fault_reader>(open_verified(file));
    std::string error;
    auto index=dsi::index::open(reader,scope,64,256*1024,error);
    CHECK(index && error.empty());
    dsi::match found;
    found.source_key="stale-pressure";
    reader->workspace_busy_next=true;
    bool yielded=false;
    try { index->draft({1,2},2,found,error); }
    catch (const llama_storage::workspace_busy_error &) { yielded=true; }
    CHECK(yielded && !reader->workspace_busy_next && error.empty() && match_empty(found));
    CHECK(index->draft({1,2},2,found,error) && found.continuation==llama_tokens({3,4}));
}

int main() {
    const fs::path root = new_root();
    try {
        CHECK(!fs::exists(root));
        fs::create_directories(root);
        test_invalid_source_tokens_fail_builder(root);
        test_randomized_exhaustive_differential_and_channels(root);
        test_seven_sample_build_query_metrics(root);
        test_query_prefix_beyond_corpus_is_exact_and_bounded(root);
        test_large_corpus_small_resident_budget(root);
        test_malformed_suffix_walks_are_bounded(root);
        test_partial_cache_fill_failure_cannot_publish_stale_page(root);
        test_scratch_directory_pins(root);
        test_trusted_root_scope_provenance_and_format_rejection(root);
        test_semantic_channel_cleanup_and_temporary_pressure(root);
        std::printf("disk suffix index checks passed: %llu\n",static_cast<unsigned long long>(checks));
        std::fprintf(stderr,"fixture retained at %s\n",root.string().c_str());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"disk suffix index failed after %llu checks: %s; fixture=%s\n",
                static_cast<unsigned long long>(checks),e.what(),root.string().c_str());
        return 1;
    }
}
