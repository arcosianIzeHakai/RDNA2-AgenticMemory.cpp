#include "llama-storage-chain.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;
using llama_storage_chain::identity;
using llama_storage_chain::options;
using llama_storage_chain::reader;
using llama_storage_chain::writer;
using nlohmann::json;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); throw std::runtime_error("chain assertion failed"); } } while (0)

static bool abort_when_requested(void * data) { return *static_cast<bool *>(data); }

struct owned_tree {
    fs::path path;
    bool owned = false;
    ~owned_tree() { if (owned) { std::error_code ec; fs::remove_all(path, ec); } }
};

static void fill_block(std::vector<unsigned char> & bytes, size_t index, size_t block, unsigned char value) {
    std::fill(bytes.begin() + index * block, bytes.begin() + (index + 1) * block, value);
}

static void append_split(writer & out, const std::vector<unsigned char> & bytes) {
    size_t offset = 0;
    while (offset < bytes.size()) {
        const auto borrowed = out.acquire_buffer();
        const size_t count = std::min({borrowed.capacity, bytes.size() - offset, size_t(12347)});
        std::copy_n(bytes.data() + offset, count, borrowed.data);
        out.commit_buffer(count);
        offset += count;
    }
}

static std::vector<unsigned char> make_bytes(size_t size, uint32_t seed) {
    std::vector<unsigned char> bytes(size);
    uint32_t state = seed;
    for (auto & byte : bytes) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        byte = static_cast<unsigned char>(state >> 24);
    }
    return bytes;
}

static void append_segments(writer & out, const std::vector<std::vector<unsigned char>> & segments) {
    for (size_t i = 0; i < segments.size(); ++i) {
        append_split(out, segments[i]);
        if (i + 1 < segments.size()) out.begin_segment();
    }
}

static std::vector<unsigned char> join_segments(const std::vector<std::vector<unsigned char>> & segments) {
    size_t size = 0;
    for (const auto & segment : segments) size += segment.size();
    std::vector<unsigned char> bytes;
    bytes.reserve(size);
    for (const auto & segment : segments) bytes.insert(bytes.end(), segment.begin(), segment.end());
    return bytes;
}

int main() {
#if !defined(_WIN32)
    std::puts("Storage chain fixture is Windows-only");
    return 77;
#else
    try {
        const char * env_temp = std::getenv("LLAMA_TEST_TEMP_DIR");
        const fs::path base = (env_temp && *env_temp)
                ? fs::absolute(fs::u8path(env_temp))
                : fs::temp_directory_path() / "llama-storage-chain-tests";
        fs::create_directories(base);
        const fs::path root = base / ("storage-chain-fixture-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        owned_tree tree{root, false};
        CHECK(root.parent_path() == base);
        CHECK(!fs::exists(root));
        CHECK(fs::create_directory(root));
        tree.owned = true;

        constexpr size_t block = 64 * 1024;
        options opt;
        opt.block_bytes = block;
        opt.maximum_logical_bytes = 4 * block;
        opt.maximum_storage_bytes = 64 * 1024 * 1024;
        opt.stream.integrity_chunk_bytes = block;
        identity shared{"profile-a", "model-fingerprint-a", "config-a", ""};
        identity branch_a{"profile-a", "model-fingerprint-a", "config-a", "conversation-a"};
        identity branch_b{"profile-a", "model-fingerprint-a", "config-a", "conversation-b"};
        identity branch_c{"profile-a", "model-fingerprint-a", "config-a", "conversation-c"};
        const std::string h0(64, 'a'), h1(64, 'b'), h2(64, 'c');
        const std::string metadata = R"({"schema":5,"tokens":4,"frame":"native"})";

        // Structural boundaries keep unchanged tensor extents reusable when
        // an earlier variable-size header/tensor moves later extents by a
        // non-block-aligned amount. The legacy fixed-block reader remains the
        // same API and continues to read its parent generations.
        const auto fixed_segment_root = root / "segment-fixed";
        const auto cut_segment_root = root / "segment-cut";
        CHECK(fs::create_directory(fixed_segment_root));
        CHECK(fs::create_directory(cut_segment_root));
        options segment_opt = opt;
        segment_opt.maximum_logical_bytes = 16 * block;
        segment_opt.maximum_storage_bytes = 64ull * 1024 * 1024;
        segment_opt.segment_boundaries = true;
        options fixed_segment_opt = segment_opt;
        fixed_segment_opt.segment_boundaries = false;
        const identity segment_identity{"profile-segments", "model-segments", "config-segments", "chat-segments"};
        const std::string segment_branch = "branch-segments";
        std::vector<std::vector<unsigned char>> segments0 = {
            make_bytes(19, 0x1234567),
            make_bytes(3 * block + 113, 0x2345678),
            make_bytes(4 * block + 91, 0x3456789),
        };
        std::vector<std::vector<unsigned char>> segments1 = segments0;
        const auto header_growth = make_bytes(11, 0x456789a);
        segments1[0].insert(segments1[0].end(), header_growth.begin(), header_growth.end());
        const auto tensor_a_growth = make_bytes(733, 0x56789ab);
        segments1[1].insert(segments1[1].end(), tensor_a_growth.begin(), tensor_a_growth.end());
        const auto tensor_b_growth = make_bytes(521, 0x6789abc);
        segments1[2].insert(segments1[2].end(), tensor_b_growth.begin(), tensor_b_growth.end());
        std::vector<std::vector<unsigned char>> segments2 = segments1;
        const auto tensor_a_growth2 = make_bytes(block + 37, 0x789abcd);
        segments2[1].insert(segments2[1].end(), tensor_a_growth2.begin(), tensor_a_growth2.end());
        const auto tensor_b_growth2 = make_bytes(997, 0x89abcde);
        segments2[2].insert(segments2[2].end(), tensor_b_growth2.begin(), tensor_b_growth2.end());

        const auto fixed2 = join_segments(segments2);
        auto read_exact = [&](const fs::path & cache_root, const std::string & node_id,
                const std::vector<std::vector<unsigned char>> & expected_segments, const options & read_opt) {
            const auto expected = join_segments(expected_segments);
            auto view = reader::open(cache_root.u8string(), segment_identity, segment_branch, node_id, read_opt);
            CHECK(view->logical_size() == expected.size());
            std::vector<unsigned char> actual(expected.size());
            view->prefetch_view_begin(expected_segments.front().size(), expected.size());
            view->read_at(0, actual.data(), actual.size());
            CHECK(actual == expected);
            size_t boundary = 0;
            for (size_t i = 0; i + 1 < expected_segments.size(); ++i) {
                boundary += expected_segments[i].size();
                const size_t at = boundary > 7 ? boundary - 7 : 0;
                const size_t count = std::min<size_t>(31, expected.size() - at);
                std::vector<unsigned char> cross(count);
                view->read_at(at, cross.data(), cross.size());
                CHECK(std::equal(cross.begin(), cross.end(), expected.begin() + at));
            }
            view->verify_all();
        };
        auto publish_segments = [&](const fs::path & cache_root, bool use_segments,
                const std::vector<std::vector<unsigned char>> & first,
                const std::vector<std::vector<unsigned char>> & second,
                const std::vector<std::vector<unsigned char>> & third,
                llama_storage_chain::node_info & node0,
                llama_storage_chain::node_info & node1,
                llama_storage_chain::node_info & node2) {
            options current_opt = segment_opt;
            current_opt.segment_boundaries = use_segments;
            auto append = [&](writer & out, const std::vector<std::vector<unsigned char>> & values) {
                if (use_segments) append_segments(out, values);
                else append_split(out, join_segments(values));
            };
            auto first_writer = writer::create(cache_root.u8string(), segment_identity, segment_branch,
                    "", "", "", h0, join_segments(first).size(), current_opt, false, metadata);
            append(*first_writer, first);
            node0 = first_writer->finish_and_publish();
            read_exact(cache_root, node0.node_id, first, fixed_segment_opt);
            auto second_writer = writer::create(cache_root.u8string(), segment_identity, segment_branch,
                    node0.node_id, node0.node_id, node0.prefix_hash, h1, join_segments(second).size(), current_opt, false, metadata);
            append(*second_writer, second);
            node1 = second_writer->finish_and_publish();
            read_exact(cache_root, node1.node_id, second, fixed_segment_opt);
            auto third_writer = writer::create(cache_root.u8string(), segment_identity, segment_branch,
                    node1.node_id, node1.node_id, node1.prefix_hash, h2, join_segments(third).size(), current_opt, false, metadata);
            append(*third_writer, third);
            node2 = third_writer->finish_and_publish();
            read_exact(cache_root, node2.node_id, third, fixed_segment_opt);
        };
        llama_storage_chain::node_info fixed_node0, fixed_node1, fixed_node2;
        llama_storage_chain::node_info cut_node0, cut_node1, cut_node2;
        publish_segments(fixed_segment_root, false, segments0, segments1, segments2,
                fixed_node0, fixed_node1, fixed_node2);
        publish_segments(cut_segment_root, true, segments0, segments1, segments2,
                cut_node0, cut_node1, cut_node2);
        CHECK(cut_node1.new_pack_bytes < fixed_node1.new_pack_bytes);
        CHECK(cut_node1.reachable_pack_bytes >= cut_node1.new_pack_bytes);
        CHECK(cut_node2.parent_node_id == cut_node1.node_id);

        // The collector keeps the latest and fallback generation for a branch.
        read_exact(cut_segment_root, cut_node1.node_id, segments1, segment_opt);
        read_exact(cut_segment_root, cut_node2.node_id, segments2, segment_opt);
        read_exact(fixed_segment_root, fixed_node1.node_id, segments1, fixed_segment_opt);
        auto migrated_writer = writer::create(fixed_segment_root.u8string(), segment_identity, segment_branch,
                fixed_node2.node_id, fixed_node2.node_id, fixed_node2.prefix_hash,
                std::string(64, 'd'), fixed2.size(), segment_opt, false, metadata);
        append_segments(*migrated_writer, segments2);
        const auto migrated = migrated_writer->finish_and_publish();
        read_exact(fixed_segment_root, migrated.node_id, segments2, fixed_segment_opt);
        read_exact(fixed_segment_root, fixed_node2.node_id, segments2, fixed_segment_opt);

        bool interrupted_segments = false;
        options interrupted_opt = segment_opt;
        interrupted_opt.stream.abort = abort_when_requested;
        interrupted_opt.stream.abort_data = &interrupted_segments;
        auto interrupted_writer = writer::create(cut_segment_root.u8string(), segment_identity, segment_branch,
                cut_node2.node_id, cut_node2.node_id, cut_node2.prefix_hash,
                std::string(64, 'd'), fixed2.size(), interrupted_opt, false, metadata);
        append_segments(*interrupted_writer, segments2);
        interrupted_segments = true;
        bool interrupted_refused = false;
        try { (void) interrupted_writer->finish_and_publish(); }
        catch (const std::exception &) { interrupted_refused = true; }
        CHECK(interrupted_refused);
        interrupted_writer.reset();
        auto after_interrupted_segment = reader::open_head(cut_segment_root.u8string(), segment_identity,
                segment_branch, segment_opt);
        CHECK(after_interrupted_segment->info().node_id == cut_node2.node_id);
        std::vector<unsigned char> after_interrupted_bytes(fixed2.size());
        after_interrupted_segment->read_at(0, after_interrupted_bytes.data(), after_interrupted_bytes.size());
        CHECK(after_interrupted_bytes == fixed2);

        // A repeated immutable pack must be found and verified even when the
        // cache directory and content-derived names exceed MAX_PATH together.
        const auto long_root = root / std::string(75, 'p');
        CHECK(fs::create_directory(long_root));
        const std::vector<unsigned char> long_state(block, 0x5a);
        for (const std::string branch : {"long-first", "long-second"}) {
            auto out = writer::create(long_root.u8string(), branch_a, branch,
                    "", "", "", h0, long_state.size(), opt, false, metadata);
            append_split(*out, long_state);
            const auto saved = out->finish_and_publish();
            CHECK(llama_storage_chain::head_exists(long_root.u8string(), branch_a, branch));
            auto view = reader::try_open_head(long_root.u8string(), branch_a, branch, opt);
            CHECK(view && view->info().node_id == saved.node_id);
            std::vector<unsigned char> actual(long_state.size());
            view->read_at(0, actual.data(), actual.size());
            CHECK(actual == long_state);
        }

        // Repeated full snapshots roll their metadata lineage back to a
        // self-contained root at the configured bound while reusing unchanged
        // immutable pack blocks.
        const auto depth_root = root / "depth-rollover";
        CHECK(fs::create_directory(depth_root));
        identity depth_identity{"profile-depth", "model-depth", "config-depth", "conversation-depth"};
        const std::string depth_branch = "depth-branch";
        options depth_opt = opt;
        depth_opt.maximum_chain_depth = 4;
        depth_opt.maximum_storage_bytes = 256ull * 1024 * 1024;
        std::vector<unsigned char> depth_state(3 * block);
        fill_block(depth_state, 0, block, 0x10);
        fill_block(depth_state, 1, block, 0x21);
        fill_block(depth_state, 2, block, 0x32);
        auto depth_initial_writer = writer::create(depth_root.u8string(), depth_identity, depth_branch,
                "", "", "", h0, depth_state.size(), depth_opt, false, metadata);
        append_split(*depth_initial_writer, depth_state);
        auto depth_current = depth_initial_writer->finish_and_publish();
        CHECK(depth_current.chain_depth == 1 && depth_current.parent_node_id.empty());
        const auto depth_initial_state = depth_state;
        auto depth_old_pin = reader::open_head(depth_root.u8string(), depth_identity, depth_branch, depth_opt);
        CHECK(depth_old_pin->info().node_id == depth_current.node_id);

        auto publish_depth_state = [&](size_t generation, std::vector<unsigned char> & next_state,
                const std::string & next_prefix) {
            const auto previous = depth_current;
            auto next_writer = writer::create(depth_root.u8string(), depth_identity, depth_branch,
                    previous.node_id, previous.node_id, previous.prefix_hash, next_prefix,
                    next_state.size(), depth_opt, false, metadata);
            append_split(*next_writer, next_state);
            depth_current = next_writer->finish_and_publish();
            const uint32_t expected_depth = static_cast<uint32_t>((generation % depth_opt.maximum_chain_depth) + 1);
            CHECK(depth_current.chain_depth == expected_depth);
            CHECK(depth_current.parent_node_id.empty() == (expected_depth == 1));
            if (expected_depth != 1) CHECK(depth_current.parent_node_id == previous.node_id);
            CHECK(depth_current.user_metadata == metadata);
            if (generation >= 2) CHECK(depth_current.new_pack_bytes < depth_current.reachable_pack_bytes);
        };

        for (size_t generation = 1; generation <= 600; ++generation) {
            if (generation == 1) {
                fill_block(depth_state, 0, block, 0x41);
                fill_block(depth_state, 1, block, 0x42);
                fill_block(depth_state, 2, block, 0x43);
            } else {
                fill_block(depth_state, 0, block, static_cast<unsigned char>((generation % 251) + 1));
            }
            const std::string prefix(64, static_cast<char>('a' + (generation % 6)));
            publish_depth_state(generation, depth_state, prefix);
        }

        // Bring the branch to the exact rollover boundary for quota/abort
        // publication checks below.
        for (size_t generation = 601; generation <= 603; ++generation) {
            fill_block(depth_state, 0, block, static_cast<unsigned char>((generation % 251) + 1));
            publish_depth_state(generation, depth_state,
                    std::string(64, static_cast<char>('a' + (generation % 6))));
        }
        CHECK(depth_current.chain_depth == depth_opt.maximum_chain_depth);
        auto depth_latest_reader = reader::open_head(depth_root.u8string(), depth_identity, depth_branch, depth_opt);
        std::vector<unsigned char> latest_bytes(depth_state.size());
        depth_latest_reader->read_at(0, latest_bytes.data(), latest_bytes.size());
        CHECK(latest_bytes == depth_state && depth_latest_reader->info().chain_depth == depth_opt.maximum_chain_depth);
        depth_latest_reader->verify_all(); // Throws unless every referenced payload verifies.
        depth_latest_reader.reset();
        std::vector<unsigned char> pinned_initial(depth_initial_state.size());
        depth_old_pin->read_at(0, pinned_initial.data(), pinned_initial.size());
        CHECK(pinned_initial == depth_initial_state);
        depth_old_pin.reset();
        auto depth_reopened = reader::open_head(depth_root.u8string(), depth_identity, depth_branch, depth_opt);
        std::vector<unsigned char> reopened_latest(depth_state.size());
        depth_reopened->read_at(0, reopened_latest.data(), reopened_latest.size());
        CHECK(reopened_latest == depth_state && depth_reopened->info().chain_depth == depth_current.chain_depth);
        depth_reopened.reset();

        const auto pre_failed_rollover = depth_current;
        std::vector<unsigned char> failed_state = depth_state;
        fill_block(failed_state, 0, block, 0xee);
        bool depth_refused = false;
        options depth_low_quota = depth_opt;
        depth_low_quota.maximum_storage_bytes = 8192;
        auto quota_rollover = writer::create(depth_root.u8string(), depth_identity, depth_branch,
                pre_failed_rollover.node_id, pre_failed_rollover.node_id, pre_failed_rollover.prefix_hash,
                std::string(64, 'e'), failed_state.size(), depth_low_quota, false, metadata);
        append_split(*quota_rollover, failed_state);
        depth_refused = false;
        try { (void) quota_rollover->finish_and_publish(); }
        catch (const std::exception &) { depth_refused = true; }
        CHECK(depth_refused);
        quota_rollover.reset();
        auto after_quota_failure = reader::open_head(depth_root.u8string(), depth_identity, depth_branch, depth_opt);
        CHECK(after_quota_failure->info().node_id == pre_failed_rollover.node_id);
        after_quota_failure.reset();

        bool abort_rollover = false;
        options depth_abort = depth_opt;
        depth_abort.stream.abort = abort_when_requested;
        depth_abort.stream.abort_data = &abort_rollover;
        auto aborted_rollover = writer::create(depth_root.u8string(), depth_identity, depth_branch,
                pre_failed_rollover.node_id, pre_failed_rollover.node_id, pre_failed_rollover.prefix_hash,
                std::string(64, 'f'), failed_state.size(), depth_abort, false, metadata);
        append_split(*aborted_rollover, failed_state);
        abort_rollover = true;
        depth_refused = false;
        try { (void) aborted_rollover->finish_and_publish(); }
        catch (const std::exception &) { depth_refused = true; }
        CHECK(depth_refused);
        aborted_rollover.reset();
        auto after_abort = reader::open_head(depth_root.u8string(), depth_identity, depth_branch, depth_opt);
        CHECK(after_abort->info().node_id == pre_failed_rollover.node_id);
        after_abort.reset();

        std::vector<unsigned char> base_state(4 * block);
        fill_block(base_state, 0, block, 0x10); // native header
        fill_block(base_state, 1, block, 0x31); // stable interior
        fill_block(base_state, 2, block, 0x52); // stable interior
        fill_block(base_state, 3, block, 0x73); // recurrent/tail state
        auto base_writer = writer::create(root.u8string(), shared, "shared", "", "", "", h0,
                base_state.size(), opt, true, metadata);
        append_split(*base_writer, base_state);
        const auto base_node = base_writer->finish_and_publish();
        CHECK(base_node.user_metadata == metadata && base_node.new_pack_bytes > 0);
        CHECK(base_node.reachable_pack_bytes == base_node.new_pack_bytes);

        std::vector<unsigned char> a_state(4 * block);
        fill_block(a_state, 0, block, 0xa0); // changed serialization header
        fill_block(a_state, 1, block, 0x31);
        fill_block(a_state, 2, block, 0x52);
        fill_block(a_state, 3, block, 0xa3); // changed recurrent tail
        auto a_writer = writer::create(root.u8string(), branch_a, "branch-a", base_node.node_id, "", h0,
                h1, a_state.size(), opt, false, "branch-a-metadata");
        append_split(*a_writer, a_state);
        const auto a_node = a_writer->finish_and_publish();
        CHECK(a_node.new_pack_bytes > 0 && a_node.new_pack_bytes < base_node.new_pack_bytes);
        CHECK(a_node.reachable_pack_bytes < base_node.new_pack_bytes * 2);
        CHECK(llama_storage_chain::head_exists(root.u8string(), branch_a, "branch-a"));
        CHECK(llama_storage_chain::head_exists(root.u8string(), shared, "shared"));
        CHECK(!llama_storage_chain::head_exists(root.u8string(), branch_a, "absent-branch"));
        identity wrong_hint_scope{"profile-a", "different-model", "config-a", "conversation-a"};
        CHECK(!llama_storage_chain::head_exists(root.u8string(), wrong_hint_scope, "branch-a"));
        // Existence remains a hint only: a corrupt regular head counts as a
        // generation, while opening it still fails validation.
        fs::path branch_a_head;
        for (const auto & scope : fs::directory_iterator(root / "scopes")) {
            const auto heads = scope.path() / "heads";
            if (!fs::is_directory(heads)) continue;
            for (const auto & entry : fs::directory_iterator(heads)) {
                std::ifstream in(entry.path(), std::ios::binary);
                const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                try {
                    if (json::parse(bytes).value("branch_id", std::string()) == "branch-a") branch_a_head = entry.path();
                } catch (const std::exception &) {}
            }
        }
        CHECK(!branch_a_head.empty());
        std::string valid_head;
        { std::ifstream in(branch_a_head, std::ios::binary); valid_head.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }
        { std::ofstream out(branch_a_head, std::ios::binary | std::ios::trunc); out << "corrupt head"; }
        CHECK(llama_storage_chain::head_exists(root.u8string(), branch_a, "branch-a"));
        bool corrupt_refused = false;
        try { (void) reader::try_open_head(root.u8string(), branch_a, "branch-a", opt); }
        catch (const std::exception &) { corrupt_refused = true; }
        CHECK(corrupt_refused);
        { std::ofstream out(branch_a_head, std::ios::binary | std::ios::trunc); out << valid_head; }

        std::vector<unsigned char> b_state(4 * block);
        fill_block(b_state, 0, block, 0xb0);
        fill_block(b_state, 1, block, 0x31);
        fill_block(b_state, 2, block, 0x52);
        fill_block(b_state, 3, block, 0xb3);
        auto b_writer = writer::create(root.u8string(), branch_b, "branch-b", base_node.node_id, "", h0,
                h2, b_state.size(), opt);
        append_split(*b_writer, b_state);
        const auto b_node = b_writer->finish_and_publish();
        CHECK(b_node.new_pack_bytes > 0 && b_node.new_pack_bytes < base_node.new_pack_bytes);

        // Identical private bytes may share a Merkle ID, but each chat keeps
        // its own private object path and ownership scope.
        auto c_writer = writer::create(root.u8string(), branch_c, "branch-c", base_node.node_id, "", h0,
                std::string(64, '3'), a_state.size(), opt);
        append_split(*c_writer, a_state);
        const auto c_node = c_writer->finish_and_publish();

        identity branch_shrink{"profile-a", "model-fingerprint-a", "config-a", "conversation-shrink"};
        std::vector<unsigned char> four_block_parent = base_state;
        fill_block(four_block_parent, 0, block, 0xc0);
        auto shrink_setup = writer::create(root.u8string(), branch_shrink, "shrink", base_node.node_id, "", h0,
                std::string(64, '4'), four_block_parent.size(), opt);
        append_split(*shrink_setup, four_block_parent);
        const auto shrink_parent = shrink_setup->finish_and_publish();
        std::vector<unsigned char> two_block_child(2 * block);
        fill_block(two_block_child, 0, block, 0xc1); // changed header block
        fill_block(two_block_child, 1, block, 0x31); // reused interior block from 4-block pack
        auto shrink_writer = writer::create(root.u8string(), branch_shrink, "shrink", shrink_parent.node_id,
                shrink_parent.node_id, std::string(64, '4'), std::string(64, '5'), two_block_child.size(), opt);
        append_split(*shrink_writer, two_block_child);
        const auto shrink_node = shrink_writer->finish_and_publish();
        CHECK(shrink_node.logical_bytes == 2 * block);
        {
            auto shrink_reader = reader::open_head(root.u8string(), branch_shrink, "shrink", opt);
            std::vector<unsigned char> actual(two_block_child.size() + 1, 0xee);
            shrink_reader->read_at(0, actual.data(), two_block_child.size());
            CHECK(actual.back() == 0xee); // No stale tail bytes exposed.
            actual.pop_back();
            CHECK(actual == two_block_child);
        }

        {
            auto cache_reader = reader::open_head(root.u8string(), branch_a, "branch-a", opt);
            unsigned char probe[4]{};
            cache_reader->read_at(0, probe, sizeof(probe));
            const auto after_cold = cache_reader->metrics().read_bytes;
            for (uint64_t i = 1; i < 64; ++i)
                cache_reader->read_at(i * (block - sizeof(probe)) / 64, probe, sizeof(probe));
            CHECK(cache_reader->metrics().read_bytes == after_cold);
            const auto before_verify = after_cold;
            (void) cache_reader->verify_all();
            const auto after_verify = cache_reader->metrics().read_bytes;
            CHECK(after_verify > before_verify);
            (void) cache_reader->verify_all();
            CHECK(cache_reader->metrics().read_bytes == after_verify);
        }
        {
            bool abort_requested = false;
            options abort_options = opt;
            abort_options.stream.abort = abort_when_requested;
            abort_options.stream.abort_data = &abort_requested;
            auto cache_reader = reader::open_head(root.u8string(), branch_a, "branch-a", abort_options);
            unsigned char probe[4]{};
            cache_reader->read_at(0, probe, sizeof(probe));
            const auto before_retry = cache_reader->metrics().read_bytes;
            abort_requested = true;
            bool refused = false;
            try { cache_reader->read_at(1, probe, sizeof(probe)); }
            catch (const std::exception &) { refused = true; }
            CHECK(refused);
            refused = false;
            try { (void) cache_reader->verify_all(); }
            catch (const std::exception &) { refused = true; }
            CHECK(refused);
            refused = false;
            try { cache_reader->read_at(0, probe, 0); }
            catch (const std::exception &) { refused = true; }
            CHECK(refused);
            abort_requested = false;
            std::fill(std::begin(probe),std::end(probe),0xff);
            cache_reader->read_at(1, probe, sizeof(probe));
            CHECK(std::equal(std::begin(probe),std::end(probe),a_state.begin()+1));
            // The chain cache is invalidated, but the pinned pack reader may
            // legitimately retain authenticated bytes in its own ring.
            CHECK(cache_reader->metrics().read_bytes >= before_retry);
        }

        {
            auto a_reader = reader::open_head(root.u8string(), branch_a, "branch-a", opt);
            CHECK(a_reader->info().node_id == a_node.node_id);
            CHECK(a_reader->user_metadata() == "branch-a-metadata");
            CHECK(a_reader->descriptor().format_version == 2 && a_reader->logical_size() == a_state.size());
            CHECK(a_reader->storage_descriptor().node_id == a_node.node_id);
            std::vector<unsigned char> actual(a_state.size());
            a_reader->read_at(0, actual.data(), actual.size());
            CHECK(actual == a_state);
            std::vector<unsigned char> cross(block + 18);
            a_reader->read_at(block - 9, cross.data(), cross.size());
            CHECK(std::equal(cross.begin(), cross.end(), a_state.begin() + block - 9));
            size_t delivered = 0;
            a_reader->visit_verified_sequential(0, a_state.size(), 0, a_state.size(),
                [&](uint64_t at, const unsigned char * data, size_t count) {
                    CHECK(at == delivered);
                    CHECK(std::equal(data, data + count, a_state.data() + delivered));
                    delivered += count;
                });
            CHECK(delivered == a_state.size());
            CHECK(a_reader->verify_all().read_bytes > 0);
        }
        {
            auto b_reader = reader::open_head(root.u8string(), branch_b, "branch-b", opt);
            std::vector<unsigned char> actual(b_state.size());
            b_reader->read_at(0, actual.data(), actual.size());
            CHECK(actual == b_state);
            CHECK(b_reader->info().parent_node_id == base_node.node_id);
        }
        {
            fs::path native_root = root;
            native_root.make_preferred();
            const std::wstring extended = L"\\\\?\\" + native_root.native();
            auto extended_reader = reader::open_head(std::string(extended.begin(), extended.end()),
                    branch_a, "branch-a", opt);
            unsigned char bytes[16]{};
            extended_reader->read_at(0, bytes, sizeof(bytes));
            CHECK(std::equal(bytes, bytes + sizeof(bytes), a_state.begin()));
        }
        {
            const fs::path pinned_scope = fs::directory_iterator(root / "scopes")->path();
            const fs::path renamed_scope = pinned_scope.parent_path() / (pinned_scope.filename().wstring() + L".rename-probe");
            auto pin = reader::open_head(root.u8string(), branch_a, "branch-a", opt);
            const BOOL renamed = MoveFileExW(pinned_scope.c_str(), renamed_scope.c_str(), MOVEFILE_WRITE_THROUGH);
            if (renamed) {
                const BOOL restored = MoveFileExW(renamed_scope.c_str(), pinned_scope.c_str(), MOVEFILE_WRITE_THROUGH);
                CHECK(restored != FALSE);
            }
            CHECK(renamed == FALSE); // Ancestor directory pin denies rename while reader lives.
        }
        CHECK(!reader::try_open_head(root.u8string(), branch_a, "absent-branch", opt));

        bool refused = false;
        try {
            (void) writer::create(root.u8string(), branch_a, "branch-a", base_node.node_id, a_node.node_id,
                    h2, std::string(64, 'd'), a_state.size(), opt);
        } catch (const std::exception &) { refused = true; }
        CHECK(refused); // wrong expected parent prefix/head cannot publish
        refused = false;
        try {
            identity wrong_model{"profile-a", "model-fingerprint-b", "config-a", "conversation-a"};
            (void) reader::open(root.u8string(), wrong_model, "branch-a", a_node.node_id, opt);
        } catch (const std::exception &) { refused = true; }
        CHECK(refused);
        refused = false;
        try {
            (void) reader::open(root.u8string(), branch_a, "branch-b", a_node.node_id, opt);
        } catch (const std::exception &) { refused = true; }
        CHECK(refused);

        // Low quota refuses before replacing the valid branch head.
        options low_quota = opt;
        low_quota.maximum_storage_bytes = 8192;
        auto failed_writer = writer::create(root.u8string(), branch_a, "branch-a", a_node.node_id, a_node.node_id,
                h1, std::string(64, 'd'), a_state.size(), low_quota);
        append_split(*failed_writer, a_state);
        refused = false;
        try { (void) failed_writer->finish_and_publish(); }
        catch (const std::exception &) { refused = true; }
        CHECK(refused);
        failed_writer.reset();
        auto still_a = reader::open_head(root.u8string(), branch_a, "branch-a", opt);
        CHECK(still_a->info().node_id == a_node.node_id);
        still_a.reset();

        const fs::directory_entry scope_entry = *fs::directory_iterator(root / "scopes");
        const fs::path scope = scope_entry.path();
        const fs::path a_node_path = scope / "nodes" / (a_node.node_id + ".json");
        std::ifstream a_node_input(a_node_path, std::ios::binary);
        const json a_node_json = json::parse(std::string(std::istreambuf_iterator<char>(a_node_input), {}));
        a_node_input.close();
        fs::path obsolete_private_pack;
        for (const auto & pack : a_node_json.at("packs")) {
            if (pack.at("owner_conversation") == branch_a.conversation_id)
                obsolete_private_pack = scope / fs::u8path(pack.at("relative_path").get<std::string>());
        }
        CHECK(!obsolete_private_pack.empty() && fs::exists(obsolete_private_pack));
        const fs::path c_node_path = scope / "nodes" / (c_node.node_id + ".json");
        std::ifstream c_node_input(c_node_path, std::ios::binary);
        const json c_node_json = json::parse(std::string(std::istreambuf_iterator<char>(c_node_input), {}));
        c_node_input.close();
        fs::path c_private_pack;
        for (const auto & pack : c_node_json.at("packs")) {
            if (pack.at("owner_conversation") == branch_c.conversation_id)
                c_private_pack = scope / fs::u8path(pack.at("relative_path").get<std::string>());
        }
        CHECK(!c_private_pack.empty() && c_private_pack.filename() == obsolete_private_pack.filename());
        CHECK(c_private_pack != obsolete_private_pack && fs::exists(c_private_pack));

        // After two more heads, the first generation is outside current and
        // previous fallback. An open reader pin must keep its old pack alive.
        auto old_reader_pin = reader::open(root.u8string(), branch_a, "branch-a", a_node.node_id, opt);
        std::vector<unsigned char> a2_state = a_state;
        fill_block(a2_state, 0, block, 0xa5);
        fill_block(a2_state, 3, block, 0xa6); // Remove both refs to the obsolete private pack.
        auto a2_writer = writer::create(root.u8string(), branch_a, "branch-a", a_node.node_id, a_node.node_id,
                h1, std::string(64, 'd'), a2_state.size(), opt);
        append_split(*a2_writer, a2_state);
        const auto a2_node = a2_writer->finish_and_publish();
        std::vector<unsigned char> a3_state = a2_state;
        fill_block(a3_state, 3, block, 0xa8);
        auto a3_writer = writer::create(root.u8string(), branch_a, "branch-a", a2_node.node_id, a2_node.node_id,
                std::string(64, 'd'), std::string(64, 'e'), a3_state.size(), opt);
        append_split(*a3_writer, a3_state);
        const auto a3_node = a3_writer->finish_and_publish();
        {
            auto eviction_reader = reader::open_head(root.u8string(), branch_a, "branch-a", opt);
            unsigned char probe[4]{};
            eviction_reader->read_at(0, probe, sizeof(probe));
            eviction_reader->read_at(block, probe, sizeof(probe));
            eviction_reader->read_at(3 * block, probe, sizeof(probe));
            eviction_reader->cancel_and_drain();
            CHECK(eviction_reader->metrics().read_bytes >= 3 * block);
            bool cancelled_verify = false;
            try { (void) eviction_reader->verify_all(); }
            catch (const std::exception &) { cancelled_verify = true; }
            CHECK(cancelled_verify);
        }
        CHECK(fs::exists(obsolete_private_pack)); // Active pin denies collection.
        std::vector<unsigned char> pinned_bytes(a_state.size());
        old_reader_pin->read_at(0, pinned_bytes.data(), pinned_bytes.size());
        CHECK(pinned_bytes == a_state);
        old_reader_pin.reset();

        auto collection_trigger = writer::create(root.u8string(), branch_a, "branch-a", a3_node.node_id, a3_node.node_id,
                std::string(64, 'e'), std::string(64, 'f'), a3_state.size(), opt);
        CHECK(!fs::exists(obsolete_private_pack));
        CHECK(fs::exists(c_private_pack)); // Same Merkle ID, another private chat.
        CHECK(!fs::exists(a_node_path));
        collection_trigger.reset();

        // Malformed hash-named foreign metadata disables collection and is
        // preserved verbatim rather than treated as an owned node.
        const fs::path foreign_node = scope / "nodes" / (std::string(64, 'f') + ".json");
        {
            std::ofstream foreign(foreign_node, std::ios::binary | std::ios::trunc);
            foreign << "foreign-data";
            CHECK(bool(foreign));
        }
        auto foreign_trigger = writer::create(root.u8string(), branch_a, "branch-a", a3_node.node_id, a3_node.node_id,
                std::string(64, 'e'), std::string(64, '1'), a3_state.size(), opt);
        CHECK(fs::exists(foreign_node));
        foreign_trigger.reset();

        // The chain owns content-addressed framed packs. Corrupt a branch-local
        // pack and require that no logical bytes are delivered from it.
        const fs::path b_node_path = scope / "nodes" / (b_node.node_id + ".json");
        std::ifstream node_input(b_node_path, std::ios::binary);
        const json node_json = json::parse(std::string(std::istreambuf_iterator<char>(node_input), {}));
        fs::path private_pack;
        for (const auto & pack : node_json.at("packs")) {
            if (pack.at("owner_conversation") == branch_b.conversation_id) {
                private_pack = scope / fs::u8path(pack.at("relative_path").get<std::string>());
            }
        }
        CHECK(!private_pack.empty() && fs::exists(private_pack));
        {
            std::fstream file(private_pack, std::ios::binary | std::ios::in | std::ios::out);
            CHECK(bool(file));
            char byte = 0;
            file.read(&byte, 1);
            byte ^= 0x5a;
            file.seekp(0);
            file.write(&byte, 1);
            file.flush();
            CHECK(bool(file));
        }
        bool delivered = false;
        refused = false;
        try {
            auto corrupt = reader::open_head(root.u8string(), branch_b, "branch-b", opt);
            corrupt->visit_verified(0, block, [&](uint64_t, const unsigned char *, size_t) { delivered = true; });
        } catch (const std::exception &) { refused = true; }
        CHECK(refused && !delivered);

        // 1263 - versioned setup-prefix compression. The legacy format still
        // reads; a compressed node round-trips byte-exactly; the prefix
        // identity is identical in both formats; and a corrupt or truncated
        // compressed payload is refused cleanly.
        {
            const fs::path compression_root = root / "compression";
            CHECK(fs::create_directory(compression_root));
            const identity compression_identity{"profile-compress", "model-compress", "config-compress", "chat-compress"};
            const std::string compression_prefix = h1;
            std::vector<unsigned char> compressible(2 * block + block / 2);
            static constexpr char pattern[] = "RDNA2 compressed setup prefix; ";
            for (size_t i = 0; i < compressible.size(); ++i)
                compressible[i] = static_cast<unsigned char>(pattern[i % (sizeof(pattern) - 1)]);
            options plain_opt = opt;
            plain_opt.maximum_logical_bytes = 4 * block;
            options compressed_opt = plain_opt;
            compressed_opt.compress_blocks = true;
            auto read_back = [&](const std::string & branch, const std::string & node_id, const options & read_opt) {
                auto view = reader::open(compression_root.u8string(), compression_identity, branch, node_id, read_opt);
                std::vector<unsigned char> actual(compressible.size());
                view->read_at(0, actual.data(), actual.size());
                CHECK(actual == compressible);
                CHECK(view->info().prefix_hash == compression_prefix);
                view->verify_all();
                view->cancel_and_drain();
            };
            auto header_of = [&](const std::string & node_id) {
                fs::path node_path;
                for (const auto & entry : fs::recursive_directory_iterator(compression_root))
                    if (entry.path().filename().u8string() == node_id + ".json") node_path = entry.path();
                CHECK(!node_path.empty());
                std::ifstream input(node_path, std::ios::binary);
                return json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
            };
            const std::string plain_branch = "branch-plain";
            const std::string compressed_branch = "branch-compressed";
            // (a) The legacy format written without the option loads unchanged.
            std::string plain_node;
            {
                auto out = writer::create(compression_root.u8string(), compression_identity, plain_branch,
                        "", "", "", compression_prefix, compressible.size(), plain_opt);
                append_split(*out, compressible);
                plain_node = out->finish_and_publish().node_id;
            }
            CHECK(header_of(plain_node).at("schema") == 1);
            read_back(plain_branch, plain_node, plain_opt);
            // (b)/(c) The same logical prefix written with the option enabled
            // round-trips byte-exactly and keeps the same prefix hash.
            std::string compressed_node;
            {
                auto out = writer::create(compression_root.u8string(), compression_identity, compressed_branch,
                        "", "", "", compression_prefix, compressible.size(), compressed_opt);
                append_split(*out, compressible);
                compressed_node = out->finish_and_publish().node_id;
            }
            // A reader that never enabled the option still reads it.
            read_back(compressed_branch, compressed_node, plain_opt);
            const auto compressed_header = header_of(compressed_node);
            CHECK(compressed_header.at("schema") == 3 && compressed_header.at("compression_version") == 1);
            bool any_compressed = false;
            for (const auto & ref : compressed_header.at("blocks"))
                if (ref.contains("stored_bytes") && ref.at("stored_bytes").get<uint64_t>() < ref.at("bytes").get<uint64_t>())
                    any_compressed = true;
            CHECK(any_compressed);
            // A compressed-format writer reuses an uncompressed parent by exact
            // prefix hash: the representation never changes the identity.
            std::string mixed_node;
            {
                auto out = writer::create(compression_root.u8string(), compression_identity, plain_branch,
                        plain_node, plain_node, compression_prefix, compression_prefix,
                        compressible.size(), compressed_opt);
                append_split(*out, compressible);
                mixed_node = out->finish_and_publish().node_id;
            }
            read_back(plain_branch, mixed_node, compressed_opt);
            // (d) A corrupt or truncated compressed payload is refused cleanly.
            const fs::path compressed_pack = [&] {
                const auto header = header_of(compressed_node);
                return fs::path(header.at("packs").at(0).at("relative_path").get<std::string>());
            }();
            const fs::path compressed_pack_full = [&] {
                for (const auto & entry : fs::recursive_directory_iterator(compression_root))
                    if (entry.path().filename() == compressed_pack.filename()) return entry.path();
                return fs::path{};
            }();
            CHECK(!compressed_pack_full.empty() && fs::exists(compressed_pack_full));
            std::string original_pack;
            {
                std::ifstream input(compressed_pack_full, std::ios::binary);
                original_pack.assign(std::istreambuf_iterator<char>(input), {});
            }
            CHECK(original_pack.size() > 64);
            auto expect_refused = [&] {
                bool refused = false;
                try {
                    auto view = reader::open(compression_root.u8string(), compression_identity,
                            compressed_branch, compressed_node, plain_opt);
                    view->verify_all();
                } catch (const std::exception &) { refused = true; }
                CHECK(refused);
            };
            {
                std::fstream pack(compressed_pack_full, std::ios::binary | std::ios::in | std::ios::out);
                CHECK(bool(pack));
                const auto position = std::streamoff(original_pack.size() / 4);
                pack.seekg(position);
                char byte = 0;
                pack.read(&byte, 1);
                CHECK(bool(pack));
                byte ^= 0x5a;
                pack.seekp(position);
                pack.write(&byte, 1);
                pack.flush();
                CHECK(bool(pack));
            }
            expect_refused();
            {
                std::ofstream restore(compressed_pack_full, std::ios::binary | std::ios::trunc);
                restore.write(original_pack.data(), std::streamsize(original_pack.size()));
            }
            read_back(compressed_branch, compressed_node, plain_opt);
            {
                const size_t keep = original_pack.size() > 4096 ? original_pack.size() - 4096 : original_pack.size() / 2;
                std::ofstream truncate(compressed_pack_full, std::ios::binary | std::ios::trunc);
                truncate.write(original_pack.data(), std::streamsize(keep));
            }
            expect_refused();
            {
                std::ofstream restore(compressed_pack_full, std::ios::binary | std::ios::trunc);
                restore.write(original_pack.data(), std::streamsize(original_pack.size()));
            }
            read_back(compressed_branch, compressed_node, plain_opt);
        }

        std::printf("PASS: %u chain storage checks\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
#endif
}
