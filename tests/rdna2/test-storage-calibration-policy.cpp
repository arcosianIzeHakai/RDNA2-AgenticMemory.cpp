#include "llama-storage-calibration-policy.h"

#include <stdexcept>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static llama_storage_tuning tuning(uint32_t mode, uint32_t block, uint32_t depth, double rate) {
    llama_storage_tuning value = {};
    value.mode = mode;
    value.block_bytes = block;
    value.queue_depth = depth;
    value.bytes_per_second = rate;
    return value;
}

int main() {
    try {
    using namespace llama_storage_calibration_policy;
    const std::vector<llama_storage_tuning> candidates = {
        tuning(LLAMA_STORAGE_UNBUFFERED, 256 * 1024, 8, 3.141e9),
        tuning(LLAMA_STORAGE_BUFFERED,   256 * 1024, 8, 3.077e9),
        tuning(LLAMA_STORAGE_UNBUFFERED, 1024 * 1024, 4, 3.087e9),
        tuning(LLAMA_STORAGE_UNBUFFERED, 1024 * 1024, 8, 3.000e9),
        tuning(LLAMA_STORAGE_BUFFERED,   1024 * 1024, 8, 2.980e9),
        tuning(LLAMA_STORAGE_UNBUFFERED,  64 * 1024, 1, 1.000e9),
    };
    const auto finalists = read_finalists(candidates);
    CHECK(finalists.size() <= 7);
    CHECK(finalists.size() == 5);
    CHECK(std::any_of(finalists.begin(), finalists.end(), [](const auto & t) {
        return t.mode == LLAMA_STORAGE_UNBUFFERED && t.block_bytes == 1024 * 1024 && t.queue_depth == 8;
    })); // The maximum read block/depth endpoint survives the top-three cutoff.
    CHECK(std::any_of(finalists.begin(), finalists.end(), [](const auto & t) {
        return t.mode == LLAMA_STORAGE_BUFFERED && t.block_bytes == 256 * 1024 && t.queue_depth == 8;
    }));
    CHECK(std::any_of(finalists.begin(), finalists.end(), [](const auto & t) {
        return t.mode == LLAMA_STORAGE_BUFFERED && t.block_bytes == 1024 * 1024 && t.queue_depth == 8;
    }));

    const std::vector<llama_storage_tuning> near_tie = {
        tuning(LLAMA_STORAGE_BUFFERED, 256 * 1024, 8, 3.077e9),
        tuning(LLAMA_STORAGE_UNBUFFERED, 1024 * 1024, 4, 3.000e9),
        tuning(LLAMA_STORAGE_UNBUFFERED, 1024 * 1024, 8, 2.990e9),
    };
    const auto * selected = choose_read_median(near_tie);
    CHECK(selected != nullptr);
    CHECK(selected->mode == LLAMA_STORAGE_UNBUFFERED);
    CHECK(selected->queue_depth == 8); // Mode preference, then queue depth.

    const std::vector<llama_storage_tuning> faster_buffered = {
        tuning(LLAMA_STORAGE_UNBUFFERED, 1024 * 1024, 8, 3.000e9),
        tuning(LLAMA_STORAGE_BUFFERED, 256 * 1024, 8, 3.100e9),
    };
    selected = choose_read_median(faster_buffered);
    CHECK(selected != nullptr);
    CHECK(selected->mode == LLAMA_STORAGE_BUFFERED); // >3% wins on measured median.
    CHECK(choose_read_median({}) == nullptr);
    const std::vector<llama_storage_tuning> sparse_grid = {
        tuning(LLAMA_STORAGE_UNBUFFERED, 1024 * 1024, 4, 3.2e9),
        tuning(LLAMA_STORAGE_UNBUFFERED, 256 * 1024, 8, 2.8e9),
        tuning(LLAMA_STORAGE_BUFFERED, 64 * 1024, 1, 3.1e9),
        tuning(LLAMA_STORAGE_BUFFERED, 256 * 1024, 4, 3.0e9),
    };
    const auto endpoints=read_finalists(sparse_grid);
    CHECK(std::any_of(endpoints.begin(),endpoints.end(),[](const auto&t){return t.mode==LLAMA_STORAGE_UNBUFFERED && t.queue_depth==8;}));
    const std::vector<llama_storage_tuning> invalid_rate = {
        tuning(LLAMA_STORAGE_UNBUFFERED,1024*1024,8,std::numeric_limits<double>::quiet_NaN()),
        tuning(LLAMA_STORAGE_BUFFERED,256*1024,8,3.0e9),
    };
    CHECK(read_finalists(invalid_rate).size()==1);
    selected=choose_read_median(invalid_rate);
    CHECK(selected && selected->mode==LLAMA_STORAGE_BUFFERED);

    std::printf("calibration policy: %u checks PASS\n",checks);
    return 0;
    }catch(const std::exception &error){std::fprintf(stderr,"%s\n",error.what());return 1;}
}
