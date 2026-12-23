#include "server-weight-scrubber.h"

#include "hash/hash.h"

#include <chrono>
#include <limits>

namespace server_weight_scrubber {

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

} // namespace

const char * kind_name(region_kind kind) {
    return kind == region_kind::idle_snapshot ? "idle_snapshot" : "resident_weight";
}

nlohmann::json region_view::to_json() const {
    return {
        {"id", id},
        {"name", name},
        {"kind", kind_name(kind)},
        {"generation", generation},
        {"bytes", bytes},
        {"expected_sha256", expected_sha256},
        {"corrupted", corrupted},
        {"checks", checks},
        {"failures", failures},
        {"last_checked_unix_ms", last_checked_unix_ms},
    };
}

nlohmann::json scrub_report::to_json() const {
    return {
        {"generation", generation},
        {"regions_checked", regions_checked},
        {"corrupted", corrupted},
        {"bytes_verified", bytes_verified},
        {"corrupted_regions", corrupted_regions},
    };
}

uint64_t scrubber::begin_generation() {
    std::lock_guard<std::mutex> lock(mu_);
    return ++generation_;
}

uint64_t scrubber::current_generation() const {
    std::lock_guard<std::mutex> lock(mu_);
    return generation_;
}

uint64_t scrubber::register_region(const std::string & name, region_kind kind,
        const void * data, size_t len) {
    if (!data || len == 0 || name.empty() || name.size() > MAX_NAME_BYTES || len > std::numeric_limits<uint32_t>::max()) {
        return 0;
    }
    const std::string expected = hash_sha256_hex(data, len);
    std::lock_guard<std::mutex> lock(mu_);
    if (regions_.size() >= MAX_REGIONS) return 0;
    region value;
    value.id = next_id_++;
    value.name = name;
    value.kind = kind;
    value.generation = generation_;
    value.data = data;
    value.len = len;
    value.expected_sha256 = expected;
    const uint64_t id = value.id;
    regions_.emplace(id, std::move(value));
    return id;
}

bool scrubber::drop_region(uint64_t id) {
    std::lock_guard<std::mutex> lock(mu_);
    return regions_.erase(id) != 0;
}

size_t scrubber::retire_generation(uint64_t generation) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t removed = 0;
    for (auto it = regions_.begin(); it != regions_.end();) {
        if (it->second.generation == generation) {
            it = regions_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    return removed;
}

scrub_report scrubber::scrub(size_t max_regions) {
    scrub_report report;
    std::lock_guard<std::mutex> lock(mu_);
    report.generation = generation_;
    if (max_regions == 0 || regions_.empty()) return report;

    auto it = regions_.lower_bound(cursor_ + 1);
    size_t visited = 0;
    const size_t total = regions_.size();
    while (report.regions_checked < max_regions && visited < total) {
        if (it == regions_.end()) it = regions_.begin();
        region & value = it->second;
        const server_speculative_ext::ScrubResult result =
                server_speculative_ext::BitRotScrubber::scrub_memory_slice(
                        value.data, value.len, value.expected_sha256);
        ++value.checks;
        value.last_checked_unix_ms = now_ms();
        ++total_checks_;
        if (!result.passed) {
            ++value.failures;
            value.corrupted = true;
            ++total_corrupted_;
            report.corrupted_regions.push_back(value.name);
        }
        report.bytes_verified += result.bytes_verified;
        ++report.regions_checked;
        cursor_ = value.id;
        ++it;
        ++visited;
    }
    report.corrupted = report.corrupted_regions.size();
    return report;
}

scrub_report scrubber::scrub_idle(bool idle, size_t max_regions) {
    if (!idle) return scrub_report{};
    return scrub(max_regions);
}

std::vector<region_view> scrubber::regions() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<region_view> out;
    out.reserve(regions_.size());
    for (const auto & entry : regions_) {
        const region & value = entry.second;
        region_view view;
        view.id = value.id;
        view.name = value.name;
        view.kind = value.kind;
        view.generation = value.generation;
        view.bytes = value.len;
        view.expected_sha256 = value.expected_sha256;
        view.corrupted = value.corrupted;
        view.checks = value.checks;
        view.failures = value.failures;
        view.last_checked_unix_ms = value.last_checked_unix_ms;
        out.push_back(std::move(view));
    }
    return out;
}

nlohmann::json scrubber::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    size_t corrupted = 0;
    uint64_t bytes = 0;
    for (const auto & entry : regions_) {
        if (entry.second.corrupted) ++corrupted;
        bytes += entry.second.len;
    }
    return {
        {"generation", generation_},
        {"regions", regions_.size()},
        {"resident_bytes", bytes},
        {"corrupted_regions", corrupted},
        {"total_checks", total_checks_},
        {"total_corrupted", total_corrupted_},
    };
}

} // namespace server_weight_scrubber
