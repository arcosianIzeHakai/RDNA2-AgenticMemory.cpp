#include "server-log-service.h"

#include <algorithm>
#include <cctype>
#include <chrono>

namespace server_log_service {

namespace {

thread_local std::string t_feature;

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

// Token-bounded match: "hip" matches "hip:" or "[hip]" but not
// "relationship", "chip" or "shipping".
bool contains_token(const std::string & text, const char * token) {
    const std::string needle(token);
    size_t at = 0;
    while ((at = text.find(needle, at)) != std::string::npos) {
        const bool left = at == 0 || !std::isalnum(static_cast<unsigned char>(text[at - 1]));
        const size_t end = at + needle.size();
        const bool right = end >= text.size() || !std::isalnum(static_cast<unsigned char>(text[end]));
        if (left && right) return true;
        at = end;
    }
    return false;
}

// Appends one valid UTF-8 sequence from `input` at `at`; an invalid sequence
// becomes U+FFFD and consumes one byte. Returns the input bytes consumed.
size_t append_utf8(std::string & out, const std::string & input, size_t at) {
    const auto byte = [&](size_t i) { return static_cast<unsigned char>(input[i]); };
    const unsigned char lead = byte(at);
    if (lead < 0x80) {
        out += char(lead);
        return 1;
    }
    size_t length = 0;
    if (lead >= 0xC2 && lead <= 0xDF) length = 2;
    else if (lead >= 0xE0 && lead <= 0xEF) length = 3;
    else if (lead >= 0xF0 && lead <= 0xF4) length = 4;
    else {
        out += "\xEF\xBF\xBD";
        return 1;
    }
    if (at + length > input.size()) {
        out += "\xEF\xBF\xBD";
        return 1;
    }
    for (size_t i = 1; i < length; ++i) {
        if ((byte(at + i) & 0xC0) != 0x80) {
            out += "\xEF\xBF\xBD";
            return 1;
        }
    }
    const unsigned char second = byte(at + 1);
    if ((lead == 0xE0 && second < 0xA0) || (lead == 0xED && second > 0x9F) ||
            (lead == 0xF0 && second < 0x90) || (lead == 0xF4 && second > 0x8F)) {
        out += "\xEF\xBF\xBD";
        return 1;
    }
    out.append(input, at, length);
    return length;
}

// Log text is not guaranteed valid UTF-8 (token pieces, split multi-byte
// characters, non-UTF-8 path bytes) and nlohmann::json::dump() throws on it.
// Sanitize once at ingestion and cap on a UTF-8 boundary.
std::string sanitize_utf8(const std::string & input, size_t max_bytes) {
    std::string out;
    out.reserve(std::min(input.size(), max_bytes));
    size_t at = 0;
    while (at < input.size()) {
        const size_t before = out.size();
        const size_t consumed = append_utf8(out, input, at);
        if (out.size() > max_bytes) {
            out.resize(before);
            break;
        }
        at += consumed;
    }
    return out;
}

} // namespace

const char * level_name(level value) {
    switch (value) {
        case level::trace: return "trace";
        case level::debug: return "debug";
        case level::info:  return "info";
        case level::warn:  return "warn";
        case level::error: return "error";
    }
    return "info";
}

bool parse_level(const std::string & text, level & out) {
    for (const level candidate : { level::trace, level::debug, level::info, level::warn, level::error }) {
        if (text == level_name(candidate)) { out = candidate; return true; }
    }
    return false;
}

const std::vector<std::string> & feature_names() {
    static const std::vector<std::string> names = {
        "ssd", "kv", "kvarn", "spec", "moe", "computer-use", "storage", "server", "hip", "model", "media"};
    return names;
}

bool known_feature(const std::string & name) {
    const auto & names = feature_names();
    return std::find(names.begin(), names.end(), name) != names.end();
}

const std::string & current_feature() {
    return t_feature;
}

scope::scope(const char * feature) : previous(t_feature) {
    t_feature = feature ? feature : "";
}

scope::~scope() {
    t_feature = previous;
}

std::string infer_feature(const std::string & text) {
    // The server macros render "srv  <fn>:" and "slot <fn>:"; the model
    // library renders "llama_<area>:" / "llm_<area>:"; the HIP backend renders
    // "ggml_cuda:<fn>:" (same source for HIP). "hip" is matched as a token so
    // ordinary words (relationship, chip, shipping) stay out of that bucket.
    if (contains(text, "ggml_cuda") || contains(text, "rocblas") || contains_token(text, "hip")) return "hip";
    if (contains(text, "rdna2-media-worker") || contains(text, "rdna2-audio-worker") ||
            contains(text, "media-gen") || contains(text, "media_job") || contains(text, "media-profiles")) return "media";
    if (contains(text, "srv  ")) return "server";
    // "slot " is the slot macro only at the start of a line; a KV line that
    // merely mentions a slot is not the server macro.
    if (text.rfind("slot ", 0) == 0 || text.find("\nslot ") != std::string::npos) return "server";
    if (contains_token(text, "kvarn")) return "kvarn";
    if (contains_token(text, "kv")) return "kv";
    if (contains(text, "llama_") || contains(text, "llm_") || contains(text, "common_")) return "model";
    return "server";
}

ring_buffer::ring_buffer(size_t max_entries, size_t max_bytes)
    : max_entries_(std::max<size_t>(1, max_entries)), max_bytes_(std::max<size_t>(256, max_bytes)) {}

size_t ring_buffer::bytes_locked() const {
    return bytes_;
}

void ring_buffer::drop_oldest_locked() {
    if (entries_.empty()) return;
    const entry & front = entries_.front();
    bytes_ -= front.feature.size() + front.text.size() + sizeof(entry);
    entries_.pop_front();
    ++dropped_;
}

void ring_buffer::add(level lvl, const std::string & feature, const std::string & text) {
    // Sanitize before taking the lock: it is the expensive part and touches no
    // shared state.
    const std::string sanitized = sanitize_utf8(text, max_text_chars);
    std::lock_guard<std::mutex> lock(mu_);
    entry e;
    e.seq     = next_seq_++;
    e.ts_ms   = now_ms();
    e.lvl     = lvl;
    e.feature = feature;
    e.text    = sanitized;
    bytes_ += e.feature.size() + e.text.size() + sizeof(entry);
    entries_.push_back(std::move(e));
    while (!entries_.empty() &&
            (entries_.size() > max_entries_ || (entries_.size() > 1 && bytes_ > max_bytes_))) {
        drop_oldest_locked();
    }
}

query_result ring_buffer::query(const filter & f) const {
    std::lock_guard<std::mutex> lock(mu_);
    query_result out;
    out.dropped  = dropped_;
    out.next_seq = f.after_seq;
    const size_t limit = std::clamp<size_t>(f.limit, 1, 2000);
    for (const auto & e : entries_) {
        if (e.seq <= f.after_seq) continue;
        if (!f.features.empty() && f.features.count(e.feature) == 0) continue;
        if (static_cast<int>(e.lvl) < static_cast<int>(f.min_level)) continue;
        out.entries.push_back(e);
        out.next_seq = e.seq;
        if (out.entries.size() >= limit) break;
    }
    return out;
}

void ring_buffer::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    entries_.clear();
    bytes_ = 0;
    dropped_ = 0;
}

size_t ring_buffer::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

size_t ring_buffer::bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return bytes_;
}

uint64_t ring_buffer::dropped() const {
    std::lock_guard<std::mutex> lock(mu_);
    return dropped_;
}

uint64_t ring_buffer::last_seq() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.empty() ? 0 : entries_.back().seq;
}

ring_buffer & buffer() {
    static ring_buffer instance;
    return instance;
}

} // namespace server_log_service
