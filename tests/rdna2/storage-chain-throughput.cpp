#include "llama-storage-chain.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using clock_type = std::chrono::steady_clock;
using llama_storage_chain::identity;
using llama_storage_chain::options;
using chain_reader = llama_storage_chain::reader;
using chain_writer = llama_storage_chain::writer;
using llama_storage::stream_reader;
using llama_storage::stream_writer;

namespace {
constexpr uint64_t mib = 1024ull * 1024;
constexpr uint64_t snapshot_bytes = 512ull * mib;
constexpr uint64_t block_bytes = 8ull * mib;

struct owned_tree {
    fs::path root;
    bool owned = false;
    ~owned_tree() {
        if (owned) {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    }
};

double elapsed_ms(clock_type::time_point begin) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - begin).count();
}

unsigned char expected_byte(uint64_t offset, bool delta) {
    const bool changed = delta && (offset < block_bytes || offset >= snapshot_bytes - block_bytes);
    const uint64_t state = changed ? 1 : 0;
    return static_cast<unsigned char>(((offset * 29ull) ^ ((offset >> 14) * 7ull) ^
            (offset >> 23) ^ (state * 0x5bull)) & 0xffu);
}

void fill(unsigned char * out, uint64_t offset, size_t bytes, bool delta) {
    for (size_t i = 0; i < bytes; ++i) out[i] = expected_byte(offset + i, delta);
}

template<class Sink>
struct write_times {
    double acquire_ms = 0;
    double fill_ms = 0;
    double commit_ms = 0;
    uint64_t input_bytes = 0;
};

template<class Sink>
write_times<Sink> feed(Sink & sink, bool delta) {
    write_times<Sink> out;
    while (out.input_bytes < snapshot_bytes) {
        auto begin = clock_type::now();
        const auto target = sink.acquire_buffer();
        out.acquire_ms += elapsed_ms(begin);
        const size_t count = static_cast<size_t>(std::min<uint64_t>(target.capacity,
                snapshot_bytes - out.input_bytes));
        if (!count || !target.data) throw std::runtime_error("benchmark sink returned an empty buffer");
        begin = clock_type::now();
        fill(target.data, out.input_bytes, count, delta);
        out.fill_ms += elapsed_ms(begin);
        begin = clock_type::now();
        sink.commit_buffer(count);
        out.commit_ms += elapsed_ms(begin);
        out.input_bytes += count;
    }
    return out;
}

template<class Reader>
double visit_and_compare(Reader & source, bool delta, uint64_t & bytes) {
    bytes = 0;
    const auto begin = clock_type::now();
    source.visit_verified_sequential(0, snapshot_bytes, 0, snapshot_bytes,
            [&](uint64_t offset, const unsigned char * data, size_t count) {
                for (size_t i = 0; i < count; ++i) {
                    if (data[i] != expected_byte(offset + i, delta))
                        throw std::runtime_error("restored snapshot differs from synthetic source");
                }
                bytes += count;
            });
    if (bytes != snapshot_bytes) throw std::runtime_error("verified reader returned an incomplete snapshot");
    return elapsed_ms(begin);
}

}

int main() {
#if !defined(_WIN32)
    std::puts("Storage-chain throughput probe is Windows-only");
    return 77;
#else
    try {
        // This is a unique owned payload fixture. The stream profile root is
        // stable and separate so first-use device calibration is comparable.
        const fs::path work = fs::absolute("D:/Codex/work/RDNA2-16GB-Runtime/work");
        const fs::path root = work / ("storage-chain-throughput-" +
                std::to_string(clock_type::now().time_since_epoch().count()));
        if (root.root_name() != L"D:" || root.parent_path() != work || fs::exists(root) ||
                !fs::create_directory(root)) throw std::runtime_error("could not safely create benchmark fixture");
        owned_tree tree{root, true};

        const fs::path stable_profile = work;

        llama_storage::stream_options stream_options;
        stream_options.cache_root = stable_profile.u8string();
        stream_options.logical_bytes = snapshot_bytes;
        stream_options.maximum_logical_bytes = snapshot_bytes;
        stream_options.integrity_chunk_bytes = block_bytes;

        const fs::path contiguous_path = root / "contiguous-generation.bin";
        const auto contiguous_total_begin = clock_type::now();
        auto contiguous = stream_writer::create(contiguous_path.u8string() + ".new", stream_options);
        const auto contiguous_write = feed(*contiguous, false);
        const auto contiguous_finish_begin = clock_type::now();
        const auto contiguous_result = contiguous->finish();
        const double contiguous_finish_ms = elapsed_ms(contiguous_finish_begin);
        contiguous->publish_as(contiguous_path.u8string());
        contiguous.reset();
        const double contiguous_total_write_ms = elapsed_ms(contiguous_total_begin);

        llama_storage_chain::identity owner{"cpu-benchmark-profile", "synthetic-512m", "config-v1", "conversation-throughput"};
        options chain_options;
        chain_options.stream = stream_options;
        chain_options.block_bytes = block_bytes;
        chain_options.maximum_logical_bytes = snapshot_bytes;
        chain_options.maximum_storage_bytes = 2ull * 1024 * 1024 * 1024;
        const fs::path chain_root = root / "chain-store";
        const std::string prefix0(64, 'a'), prefix1(64, 'b');

        const auto first_total_begin = clock_type::now();
        auto first = chain_writer::create(chain_root.u8string(), owner, "branch", "", "", "", prefix0,
                snapshot_bytes, chain_options);
        const auto first_write = feed(*first, false);
        const auto first_finish_begin = clock_type::now();
        const auto first_info = first->finish_and_publish();
        const double first_finish_ms = elapsed_ms(first_finish_begin);
        first.reset();
        const double first_total_write_ms = elapsed_ms(first_total_begin);

        const auto delta_total_begin = clock_type::now();
        auto delta = chain_writer::create(chain_root.u8string(), owner, "branch", first_info.node_id,
                first_info.node_id, prefix0, prefix1, snapshot_bytes, chain_options);
        const auto delta_write = feed(*delta, true);
        const auto delta_finish_begin = clock_type::now();
        const auto delta_info = delta->finish_and_publish();
        const double delta_finish_ms = elapsed_ms(delta_finish_begin);
        delta.reset();
        const double delta_total_write_ms = elapsed_ms(delta_total_begin);

        uint64_t contiguous_read_bytes = 0;
        auto contiguous_reader = stream_reader::open(contiguous_path.u8string(), contiguous_result, stream_options);
        const double contiguous_full_visit_ms = visit_and_compare(*contiguous_reader, false, contiguous_read_bytes);
        const auto contiguous_verify_begin = clock_type::now();
        (void) contiguous_reader->verify_all();
        const double contiguous_verify_all_ms = elapsed_ms(contiguous_verify_begin);
        const auto contiguous_metrics = contiguous_reader->metrics();
        contiguous_reader->cancel_and_drain();
        contiguous_reader.reset();

        uint64_t chain_read_bytes = 0;
        auto chain_source = chain_reader::open_head(chain_root.u8string(), owner, "branch", chain_options);
        unsigned char probe[4]{};
        const auto before_probes = chain_source->metrics().read_bytes;
        const auto cold_begin = clock_type::now();
        chain_source->read_at(0, probe, sizeof(probe));
        const double probe_first_cold_ms = elapsed_ms(cold_begin);
        const auto after_cold_probe = chain_source->metrics().read_bytes;
        const auto hot_begin = clock_type::now();
        for (uint64_t i = 1; i < 64; ++i) {
            const uint64_t at = (i * (block_bytes - sizeof(probe))) / 64;
            chain_source->read_at(at, probe, sizeof(probe));
        }
        const double probe_next63_ms = elapsed_ms(hot_begin);
        const auto after_probes = chain_source->metrics().read_bytes;
        const uint64_t probe_read_bytes = after_probes - before_probes;
        const uint64_t probe_cold_bytes = after_cold_probe - before_probes;
        const uint64_t probe_next63_bytes = after_probes - after_cold_probe;
        const double chain_full_visit_ms = visit_and_compare(*chain_source, true, chain_read_bytes);
        const auto chain_verify_begin = clock_type::now();
        (void) chain_source->verify_all();
        const double chain_verify_all_ms = elapsed_ms(chain_verify_begin);
        const auto chain_metrics = chain_source->metrics();
        chain_source->cancel_and_drain();
        chain_source.reset();

        const auto workspace = llama_storage::shared_workspace().snapshot();
        std::printf("probe_bytes=%llu block_bytes=%llu iterations=1 models=0\n",
                static_cast<unsigned long long>(snapshot_bytes), static_cast<unsigned long long>(block_bytes));
        std::printf("contiguous_total_write_ms=%.3f contiguous_acquire_ms=%.3f contiguous_fill_ms=%.3f contiguous_commit_ms=%.3f contiguous_finish_ms=%.3f contiguous_physical_bytes=%llu contiguous_hash_cpu_ms=%.3f contiguous_full_visit_compare_ms=%.3f contiguous_verify_all_ms=%.3f contiguous_read_bytes=%llu\n",
                contiguous_total_write_ms, contiguous_write.acquire_ms, contiguous_write.fill_ms, contiguous_write.commit_ms, contiguous_finish_ms,
                static_cast<unsigned long long>(contiguous_result.physical_bytes),
                contiguous_result.metrics.hash_cpu_ms, contiguous_full_visit_ms, contiguous_verify_all_ms,
                static_cast<unsigned long long>(contiguous_read_bytes));
        std::printf("chain_first_total_write_ms=%.3f chain_first_acquire_ms=%.3f chain_first_fill_ms=%.3f chain_first_commit_ms=%.3f chain_first_finish_ms=%.3f chain_first_new_pack_bytes=%llu chain_first_reachable_pack_bytes=%llu chain_first_pack_hash_cpu_ms=%.3f\n",
                first_total_write_ms, first_write.acquire_ms, first_write.fill_ms, first_write.commit_ms, first_finish_ms,
                static_cast<unsigned long long>(first_info.new_pack_bytes),
                static_cast<unsigned long long>(first_info.reachable_pack_bytes), first_info.pack_metrics.hash_cpu_ms);
        std::printf("chain_delta_total_write_ms=%.3f chain_delta_acquire_ms=%.3f chain_delta_fill_ms=%.3f chain_delta_commit_ms=%.3f chain_delta_finish_ms=%.3f chain_delta_input_bytes=%llu chain_delta_new_pack_bytes=%llu chain_delta_reachable_pack_bytes=%llu chain_delta_pack_hash_cpu_ms=%.3f chain_probe_first_cold_ms=%.3f chain_probe_next63_ms=%.3f chain_probe_cold_bytes=%llu chain_probe_next63_bytes=%llu chain_probe_total_bytes=%llu chain_full_visit_compare_ms=%.3f chain_verify_all_ms=%.3f chain_read_bytes=%llu\n",
                delta_total_write_ms, delta_write.acquire_ms, delta_write.fill_ms, delta_write.commit_ms, delta_finish_ms,
                static_cast<unsigned long long>(delta_write.input_bytes),
                static_cast<unsigned long long>(delta_info.new_pack_bytes),
                static_cast<unsigned long long>(delta_info.reachable_pack_bytes), delta_info.pack_metrics.hash_cpu_ms,
                probe_first_cold_ms, probe_next63_ms, static_cast<unsigned long long>(probe_cold_bytes),
                static_cast<unsigned long long>(probe_next63_bytes), static_cast<unsigned long long>(probe_read_bytes),
                chain_full_visit_ms, chain_verify_all_ms, static_cast<unsigned long long>(chain_read_bytes));
        std::printf("contiguous_reader_read_bytes=%llu chain_reader_read_bytes=%llu shared_workspace_peak_bytes=%llu shared_workspace_reserved_after=%llu\n",
                static_cast<unsigned long long>(contiguous_metrics.read_bytes),
                static_cast<unsigned long long>(chain_metrics.read_bytes),
                static_cast<unsigned long long>(workspace.peak_reserved_bytes),
                static_cast<unsigned long long>(workspace.reserved_bytes));
        std::puts("timing_note=total_write_includes_create_GC_acquire_fill_commit_finish_publish; chain_commit_includes_synchronous_block_sha256; pack_hash_cpu_is_stream_engine_metric; full_visit_compare_includes_CPU_content_check; verify_all_is_a_separate_second_integrity_pass; no PCIe/device-throughput claim");
        return contiguous_read_bytes == snapshot_bytes && chain_read_bytes == snapshot_bytes ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
#endif
}
