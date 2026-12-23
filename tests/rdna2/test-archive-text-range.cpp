// Real archived-payload range tests. No model, GPU or installed application.
#include "server-memory-archive.h"
#include "server-archive-text-range.h"
#include "server-archive-text-stream.h"
#include "llama-storage-workspace.h"
#include "hash/hash.h"
#include "sqlite3.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using server_memory_archive::json;
static uint64_t checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); throw std::runtime_error("range check failed"); } } while (0)

static server_memory_archive::text_range reference(const json & payload, uint64_t offset, size_t width) {
    const auto text = server_memory_archive::extract_text(
            payload.is_object() && payload.contains("content") ? payload.at("content") : payload,
            256u * 1024u * 1024u);
    const size_t begin = static_cast<size_t>(std::min<uint64_t>(offset, text.size()));
    size_t aligned_begin = begin;
    while (aligned_begin && aligned_begin < text.size() && (static_cast<unsigned char>(text[aligned_begin]) & 0xc0) == 0x80) --aligned_begin;
    size_t end = aligned_begin + std::min(text.size() - aligned_begin, std::max<size_t>(1, width));
    while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) ++end;
    return {text.substr(aligned_begin, end - aligned_begin), aligned_begin, end, text.size()};
}

static server_memory_archive::text_range reference_text(const std::string & text, uint64_t offset, size_t width) {
    size_t begin = static_cast<size_t>(std::min<uint64_t>(offset, text.size()));
    while (begin && begin < text.size() && (static_cast<unsigned char>(text[begin]) & 0xc0) == 0x80) --begin;
    size_t end = begin + std::min(text.size() - begin, std::max<size_t>(1, width));
    while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) ++end;
    return {text.substr(begin, end - begin), begin, end, text.size()};
}

static void same(const server_memory_archive::text_range & actual,
        const server_memory_archive::text_range & expected) {
    CHECK(actual.text == expected.text);
    CHECK(actual.byte_offset == expected.byte_offset);
    CHECK(actual.next_offset == expected.next_offset);
    CHECK(actual.total_bytes == expected.total_bytes);
}

static void test_bounded_range_chunk_splits() {
    const std::string text = u8"Aé中😀Zé😀";
    const std::vector<size_t> widths = {0, 1, 2, 3, 4, 5, 17, std::numeric_limits<size_t>::max()};
    std::vector<uint64_t> offsets;
    for (uint64_t offset = 0; offset <= text.size() + 2; ++offset) offsets.push_back(offset);
    offsets.push_back(std::numeric_limits<uint64_t>::max());
    for (const uint64_t offset : offsets) for (const size_t width : widths) {
        const uint64_t effective = std::max<uint64_t>(1, static_cast<uint64_t>(width));
        const uint64_t capture_bound = effective > std::numeric_limits<uint64_t>::max() - 7
                ? std::numeric_limits<uint64_t>::max() : effective + 7;
        const size_t allowed_retained = static_cast<size_t>(std::min<uint64_t>(text.size(), capture_bound));
        const size_t admitted_capacity = static_cast<size_t>(server_memory_archive::detail::bounded_text_range::capacity_bound(
                offset, width, text.size()));
        CHECK(admitted_capacity <= std::numeric_limits<size_t>::max() - 127);
        const size_t allowed_capacity = admitted_capacity + 127;
        const auto expected = reference_text(text, offset, width);
        for (size_t split = 0; split <= text.size(); ++split) {
            server_memory_archive::detail::bounded_text_range bounded(offset, width, text.size());
            CHECK(bounded.capacity_bytes() <= allowed_capacity);
            CHECK(bounded.consume(std::string_view(text).substr(0, split)));
            CHECK(bounded.retained_bytes() <= allowed_retained);
            CHECK(bounded.capacity_bytes() <= allowed_capacity);
            CHECK(bounded.consume(std::string_view(text).substr(split)));
            CHECK(bounded.retained_bytes() <= allowed_retained);
            CHECK(bounded.capacity_bytes() <= allowed_capacity);
            same(bounded.finish(), expected);
            CHECK(bounded.total_bytes() == text.size());
        }
        // Also exercise every byte as its own chunk, including chunks that
        // split UTF-8 continuation sequences.
        server_memory_archive::detail::bounded_text_range bytewise(offset, width, text.size());
        CHECK(bytewise.capacity_bytes() <= allowed_capacity);
        for (const char byte : text) {
            CHECK(bytewise.consume(std::string_view(&byte, 1)));
            CHECK(bytewise.retained_bytes() <= allowed_retained);
            CHECK(bytewise.capacity_bytes() <= allowed_capacity);
        }
        same(bytewise.finish(), expected);
    }
}

int main(int argc, char ** argv) {
    const fs::path cwd = fs::absolute(fs::current_path());
    if (cwd.root_name() != L"D:") return 77;
    const auto root = cwd / ("archive-text-range-fixture-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        test_bounded_range_chunk_splits();
        CHECK(!fs::exists(root));
        CHECK(fs::create_directory(root));
        server_memory_archive::archive archive(root, 128u * 1024u * 1024u, 0);
        const server_memory_archive::identity id{"range-profile", "range-chat", "main"};
        const auto captured = archive.capture_messages(id, json::array({{{"role","user"},{"content","range fixture"}}}));
        CHECK(captured.error.empty());
        std::vector<json> payloads = {
            {{"role","tool"},{"content",u8"Aé中😀Z\nexact path D:\\models\\file.gguf; amount 45100; except on Friday"}},
            {{"role","tool"},{"content",json::array({"one",{{"type","text"},{"text",u8"deux é"}},
                    {{"image_url",{{"url","data:image/png;base64,AAAAAAAA"}}}},
                    {{"base64","ignored"},{"text",u8"三😀"}},"data:ignored"})}},
            {{"content",nullptr},{"fallback","must not leak into a content range"}},
            {{"content",json::object()},{"fallback","also not visible"}},
            {{"goal",u8"retain caveat: é"},{"facts",json::array({"literal",{{"path","D:\\repo\\file.cpp"}}})},
                    {"data","media hidden"},{"number",45100}},
            json::array({u8"αβ",nullptr,42,{{"audio",{{"text","hidden"}}},{"text","visible"}}}),
            "root string",
            {{"role","tool"},{"content",std::string("nul\0inside",10)}},
        };
        std::string error;
        uint64_t range_reads = 0;
        for (size_t p = 0; p < payloads.size(); ++p) {
            std::string source;
            CHECK(archive.append_auxiliary_event(id,"main","tool","source_document","success",
                    "range-case-" + std::to_string(p),payloads[p],source,error));
            const auto whole = reference(payloads[p],0,std::numeric_limits<size_t>::max());
            const std::vector<uint64_t> offsets = {0,1,2,3,4,5,7,9,whole.total_bytes,
                    whole.total_bytes+1,std::numeric_limits<uint64_t>::max()};
            for (const uint64_t offset : offsets) for (const size_t width : {size_t(0),size_t(1),size_t(2),size_t(5),size_t(17)}) {
                server_memory_archive::text_range result;
                error.clear();
                CHECK(archive.get_text_range(id,"main",source,offset,width,result,error));
                CHECK(error.empty());
                same(result, reference(payloads[p],offset,width));
                ++range_reads;
            }
        }

        // A multi-MiB single JSON string must not require a full decoded body
        // just to serve a small middle/end range. Creation/oracle are separate.
        std::string big;
        big.reserve(4u*1024u*1024u);
        while (big.size() < 4u*1024u*1024u) big += u8"D:\\repo\\exact.cpp amount=45100 caveat=unless archived é中😀\n";
        const json large = {{"role","tool"},{"content",big}};
        std::string large_source;
        CHECK(archive.append_auxiliary_event(id,"main","tool","source_document","success",
                "range-large",large,large_source,error));
        const auto profile = root / hash_sha256_hex(id.profile_id.data(),id.profile_id.size());
        uint64_t large_raw_bytes = 0;
        {
            sqlite3 * metadata_db = nullptr;
            CHECK(sqlite3_open((profile/"archive.sqlite").u8string().c_str(),&metadata_db)==SQLITE_OK);
            sqlite3_stmt * metadata_query = nullptr;
            CHECK(sqlite3_prepare_v2(metadata_db,"SELECT b.raw_bytes FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 WHERE e.source_id=?1",-1,&metadata_query,nullptr)==SQLITE_OK);
            sqlite3_bind_text(metadata_query,1,large_source.c_str(),-1,SQLITE_TRANSIENT);
            CHECK(sqlite3_step(metadata_query)==SQLITE_ROW && sqlite3_column_type(metadata_query,0)==SQLITE_INTEGER);
            large_raw_bytes=static_cast<uint64_t>(sqlite3_column_int64(metadata_query,0));
            sqlite3_finalize(metadata_query);sqlite3_close(metadata_db);
        }
        CHECK(large_raw_bytes >= big.size());
        const auto workspace_before = llama_storage::shared_workspace().snapshot();
        json streaming_samples = json::array();
        json legacy_samples = json::array();
        const uint64_t large_offset = big.size()/2+2;
        constexpr size_t large_width = 8192;
        const auto large_expected = reference(large,large_offset,large_width);
        for (unsigned i = 0; i < 7; ++i) {
            server_memory_archive::text_range result;
            auto time_streaming = [&]() {
                const auto begin = std::chrono::steady_clock::now();
                CHECK(archive.get_text_range(id,"main",large_source,large_offset,large_width,result,error));
                CHECK(error.empty());
                const double elapsed_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                same(result,large_expected);
                streaming_samples.push_back(elapsed_ms);
            };
            auto time_legacy = [&]() {
                json payload;
                const auto begin = std::chrono::steady_clock::now();
                CHECK(archive.get_json(id,"main",large_source,payload,error));
                CHECK(error.empty());
                const auto legacy_result = reference(payload,large_offset,large_width);
                const double elapsed_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                same(legacy_result,large_expected);
                legacy_samples.push_back(elapsed_ms);
            };
            if ((i & 1u) == 0) { time_streaming(); time_legacy(); }
            else { time_legacy(); time_streaming(); }
            range_reads += 2;
        }
        const auto workspace_after = llama_storage::shared_workspace().snapshot();
        CHECK(workspace_after.reserved_bytes == workspace_before.reserved_bytes);
        CHECK(workspace_after.peak_reserved_bytes <= workspace_after.limit_bytes);
        const server_archive_text_stream::limits decoder_limits{4096,4096};
        size_t decoder_resident_bound = 0;
        CHECK(server_archive_text_stream::extractor::resident_bytes_bound(decoder_limits,decoder_resident_bound));
        const uint64_t range_capacity_bound = server_memory_archive::detail::bounded_text_range::capacity_bound(
                large_offset,large_width,large_raw_bytes);
        server_memory_archive::text_range result;
        CHECK(archive.get_text_range(id,"main",large_source,big.size()-2,8192,result,error));
        same(result, reference(large,big.size()-2,8192));

        // Cross-chat/branch access and integrity failures must leave the
        // caller's previous output intact, never publish a provisional slice.
        server_memory_archive::text_range sentinel{"unchanged",1,2,3};
        const server_memory_archive::identity foreign{"range-profile","another-chat","main"};
        CHECK(!archive.get_text_range(foreign,"main",large_source,0,10,sentinel,error));
        same(sentinel,{"unchanged",1,2,3});
        CHECK(!archive.get_text_range(id,"missing",large_source,0,10,sentinel,error));
        same(sentinel,{"unchanged",1,2,3});
        sqlite3 * db = nullptr;
        CHECK(sqlite3_open((profile/"archive.sqlite").u8string().c_str(),&db)==SQLITE_OK);
        sqlite3_stmt * q = nullptr;
        CHECK(sqlite3_prepare_v2(db,"SELECT b.relative_path FROM events e JOIN blobs b ON b.sha256=e.blob_sha256 WHERE e.source_id=?1",-1,&q,nullptr)==SQLITE_OK);
        sqlite3_bind_text(q,1,large_source.c_str(),-1,SQLITE_TRANSIENT);
        CHECK(sqlite3_step(q)==SQLITE_ROW);
        const auto blob = profile / fs::u8path(reinterpret_cast<const char *>(sqlite3_column_text(q,0)));
        sqlite3_finalize(q);sqlite3_close(db);
        {
            std::fstream io(blob,std::ios::binary|std::ios::in|std::ios::out);
            CHECK(bool(io));io.seekg(0);
            char c=0;io.get(c);CHECK(bool(io));c^=0x5a;
            io.seekp(0);io.put(c);io.flush();CHECK(bool(io));
        }
        error.clear();
        CHECK(!archive.get_text_range(id,"main",large_source,0,10,sentinel,error));
        CHECK(!error.empty());
        same(sentinel,{"unchanged",1,2,3});

        const json receipt = {{"schema",1},{"kind","CPU archive range component"},{"checks",checks},
            {"range_reads",range_reads},{"large_text_bytes",big.size()},{"large_payload_raw_bytes",large_raw_bytes},
            {"requested_range_bytes",large_width},{"large_range_offset",large_offset},
            {"seven_range_streaming_ms",streaming_samples},{"seven_range_legacy_get_json_extract_ms",legacy_samples},
            {"timing_order","alternating; even iterations streaming-first, odd iterations legacy-first"},
            {"metadata_decoder_limits",{{"max_depth",decoder_limits.max_depth},{"output_chunk_bytes",decoder_limits.output_chunk_bytes}}},
            {"metadata_decoder_count",1},{"metadata_decoder_resident_bound_bytes_per_instance",decoder_resident_bound},
            {"metadata_decoders_combined_resident_bound_bytes",decoder_resident_bound},
            {"per_staging_range_capacity_bound_bytes",range_capacity_bound},{"staging_range_count",2},
            {"staging_ranges_combined_capacity_bound_bytes",2*range_capacity_bound},
            {"workspace_peak_bytes",workspace_after.peak_reserved_bytes},
            {"workspace_end_bytes",workspace_after.reserved_bytes},{"fixture",root.u8string()},
            {"status","pass"},{"model_loaded",false}};
        std::puts(receipt.dump(2).c_str());
        if (argc == 3 && std::string(argv[1]) == "--metrics") {
            const auto target=fs::absolute(fs::u8path(argv[2]));CHECK(target.root_name()==L"D:");
            std::ofstream out(target,std::ios::binary);out<<receipt.dump(2)<<'\n';CHECK(bool(out));
        }
        return 0;
    } catch(const std::exception & e) {
        std::fprintf(stderr,"archive text-range failed after %llu checks: %s; fixture=%s\n",
                static_cast<unsigned long long>(checks),e.what(),root.u8string().c_str());
        return 1;
    }
}
