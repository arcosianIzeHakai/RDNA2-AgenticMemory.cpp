#pragma once

// Incremental extractor for ordinary string values in an archive JSON blob.
// Bytes delivered to the callback are provisional until the caller has also
// verified the enclosing archive blob's digest and Merkle framing. The caller
// must not publish/index callback output before those checks succeed.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace server_archive_text_stream {

enum class mode {
    all_strings,
    root_content_strings,
};

// A second, opt-in view of semantically useful root message fields. This is
// deliberately separate from the legacy all-strings projection.
enum class semantic_kind : uint8_t {
    content,
    tool_call,
};

struct limits {
    size_t max_depth = 128;
    size_t output_chunk_bytes = 4096;
};

using emit_fn = std::function<bool(std::string_view)>;
using scoped_emit_fn = std::function<bool(std::string_view, bool)>;
using semantic_emit_fn = std::function<bool(std::string_view, semantic_kind)>;

namespace detail {
inline scoped_emit_fn adapt_emit(emit_fn callback) {
    if (!callback) return {};
    return [callback = std::move(callback)](std::string_view text, bool) { return callback(text); };
}
} // namespace detail

// Objects are visited in wire order. Duplicate keys are treated as separate
// member events, including repeated root `content` keys. This matches the
// archive's serialized JSON representation and avoids buffering/spooling an
// object merely to reproduce a DOM library's duplicate-key policy.
class extractor {
public:
    // Returns a conservative upper bound for owned parser/container storage.
    // This is suitable for pre-admission to a shared workspace; it does not
    // include callback-owned memory, allocator metadata, or caller chunk data.
    static bool resident_bytes_bound(const limits & lim, size_t & bytes) noexcept {
        bytes = 0;
        if (lim.max_depth == 0 || lim.max_depth > hard_max_depth ||
                lim.output_chunk_bytes < 4 || lim.output_chunk_bytes > hard_max_output_chunk) return false;
        constexpr size_t per_frame = 2 * sizeof(frame); // spare capacity/allocator slack
        constexpr size_t fixed = sizeof(extractor) + 2048;
        if (lim.output_chunk_bytes > (std::numeric_limits<size_t>::max() - fixed) / 3) return false;
        const size_t buffers = 3 * lim.output_chunk_bytes;
        if (lim.max_depth > (std::numeric_limits<size_t>::max() - fixed - buffers) / per_frame) return false;
        bytes = sizeof(extractor) + lim.max_depth * per_frame + 3 * lim.output_chunk_bytes + 2048;
        return true;
    }

    extractor(mode extraction_mode, emit_fn emit, limits lim = {})
        : extractor(extraction_mode, detail::adapt_emit(std::move(emit)), lim) {}

    extractor(mode extraction_mode, scoped_emit_fn emit, limits lim = {})
        : extraction_mode_(extraction_mode), emit_(std::move(emit)), limits_(lim) {
        size_t ignored = 0;
        if (!emit_) throw std::invalid_argument("archive text stream callback is empty");
        if (!resident_bytes_bound(limits_, ignored)) throw std::invalid_argument("archive text stream limits are invalid");
        stack_.reserve(limits_.max_depth);
        output_.reserve(limits_.output_chunk_bytes);
    }

    // The optional semantic callback runs in the same parse pass as `emit_`.
    // It emits only bounded provisional chunks; the caller must stage them
    // until the enclosing payload digest and JSON document have been verified.
    extractor(mode extraction_mode, scoped_emit_fn emit, semantic_emit_fn semantic_emit, limits lim = {})
        : extraction_mode_(extraction_mode), emit_(std::move(emit)),
          semantic_emit_(std::move(semantic_emit)), limits_(lim) {
        size_t ignored = 0;
        if (!emit_) throw std::invalid_argument("archive text stream callback is empty");
        if (!resident_bytes_bound(limits_, ignored)) throw std::invalid_argument("archive text stream limits are invalid");
        stack_.reserve(limits_.max_depth);
        output_.reserve(limits_.output_chunk_bytes);
        if (semantic_emit_) semantic_output_.reserve(limits_.output_chunk_bytes);
    }

    extractor(const extractor &) = delete;
    extractor & operator=(const extractor &) = delete;

    void consume(const char * data, size_t size) {
        ensure_usable();
        try {
            if (size != 0 && data == nullptr) fail("null input chunk");
            size_t i = 0;
            while (i < size) {
                if (can_fast_ascii_value_run()) {
                    size_t run = i;
                    while (run < size && is_fast_ascii_value_byte(static_cast<unsigned char>(data[run]))) ++run;
                    if (run != i) {
                        const size_t count = run - i;
                        if (count > std::numeric_limits<uint64_t>::max() - input_bytes_)
                            fail("input byte counter overflow");
                        input_bytes_ += count;
                        if (string_included_ && string_data_decided_ && !value_data_prefix_)
                            emit_ascii_run(data + i, count);
                        if (string_semantic_path_ != semantic_path::none && string_data_decided_ && !value_data_prefix_) {
                            emit_semantic_scalar(data + i, count, semantic_kind_for(string_semantic_path_));
                            semantic_string_has_value_ = true;
                        }
                        i = run;
                        continue;
                    }
                }
                if (input_bytes_ == std::numeric_limits<uint64_t>::max()) fail("input byte counter overflow");
                ++input_bytes_;
                process(static_cast<unsigned char>(data[i++]));
            }
        } catch (...) {
            failed_ = true;
            output_.clear();
            semantic_output_.clear();
            throw;
        }
    }

    // Input chunks are consumed synchronously and may split any UTF-8 sequence
    // or JSON escape. Output views are likewise synchronous and provisional;
    // each view is valid only until its callback returns.
    void consume(std::string_view chunk) { consume(chunk.data(), chunk.size()); }

    void finish() {
        ensure_usable();
        try {
            if (lex_ == lex_state::number) {
                if (!number_terminated()) fail("incomplete JSON number");
                lex_ = lex_state::normal;
                finish_semantic_number();
                complete_value();
            }
            if (lex_ != lex_state::normal || !root_done_ || !stack_.empty()) fail("incomplete JSON document");
            flush_output();
            flush_semantic_output();
            finished_ = true;
        } catch (...) {
            failed_ = true;
            output_.clear();
            semantic_output_.clear();
            throw;
        }
    }

    uint64_t input_bytes() const noexcept { return input_bytes_; }
    uint64_t emitted_bytes() const noexcept { return emitted_bytes_; }
    bool has_root_content() const noexcept { return finished_ && root_content_found_; }
    bool has_root_tool_calls() const noexcept { return finished_ && root_tool_calls_found_; }

private:
    static constexpr size_t hard_max_depth = 4096;
    static constexpr size_t hard_max_output_chunk = 1024 * 1024;
    static constexpr size_t key_prefix_bytes = 64;

    enum class frame_kind : uint8_t { array, object };
    enum class semantic_path : uint8_t { none, content, tool_calls, tool_call_item, tool_function, tool_name, tool_arguments };
    enum class frame_state : uint8_t {
        array_value_or_end,
        array_value,
        array_comma_or_end,
        object_key_or_end,
        object_key,
        object_colon,
        object_value,
        object_comma_or_end,
    };
    struct frame {
        frame_kind kind = frame_kind::array;
        frame_state state = frame_state::array_value_or_end;
        bool include_subtree = false;
        bool root_content_subtree = false;
        bool is_root = false;
        bool current_key_media = false;
        bool current_key_content = false;
        bool current_key_tool_calls = false;
        bool current_key_function = false;
        bool current_key_name = false;
        bool current_key_arguments = false;
        bool current_key_semantic_ignored = false;
        semantic_path semantic = semantic_path::none;
    };
    enum class lex_state : uint8_t { normal, string, number, literal };
    enum class string_role : uint8_t { value, key };
    enum class number_state : uint8_t {
        minus,
        zero,
        integer,
        dot,
        fraction,
        exponent_mark,
        exponent_sign,
        exponent_digits,
    };

    mode extraction_mode_;
    scoped_emit_fn emit_;
    semantic_emit_fn semantic_emit_;
    limits limits_;
    std::vector<frame> stack_;
    std::string output_;
    std::string semantic_output_;
    lex_state lex_ = lex_state::normal;
    string_role string_role_ = string_role::value;
    bool string_included_ = false;
    bool string_in_root_content_ = false;
    semantic_path string_semantic_path_ = semantic_path::none;
    bool semantic_string_has_value_ = false;
    semantic_path semantic_number_path_ = semantic_path::none;
    semantic_path semantic_literal_path_ = semantic_path::none;
    bool value_data_prefix_ = false;
    bool string_data_decided_ = false;
    std::array<char, key_prefix_bytes> key_prefix_{};
    size_t key_size_ = 0;
    bool key_overlong_ = false;
    std::array<unsigned char, 4> raw_utf8_{};
    uint8_t raw_utf8_size_ = 0;
    uint8_t raw_utf8_need_ = 0;
    uint32_t raw_utf8_codepoint_ = 0;
    uint32_t raw_utf8_minimum_ = 0;
    uint16_t unicode_value_ = 0;
    uint8_t unicode_digits_ = 0;
    uint16_t pending_high_surrogate_ = 0;
    enum class escape_state : uint8_t { none, after_slash, unicode, low_slash, low_u, low_unicode };
    escape_state escape_ = escape_state::none;
    std::string pending_data_prefix_;
    number_state number_state_ = number_state::zero;
    const char * literal_expected_ = nullptr;
    uint8_t literal_position_ = 0;
    uint64_t input_bytes_ = 0;
    uint64_t emitted_bytes_ = 0;
    uint64_t semantic_emitted_bytes_ = 0;
    bool output_scope_known_ = false;
    bool output_in_root_content_ = false;
    bool semantic_scope_known_ = false;
    semantic_kind semantic_output_scope_ = semantic_kind::content;
    bool root_started_ = false;
    bool root_done_ = false;
    bool root_content_found_ = false;
    bool root_tool_calls_found_ = false;
    bool finished_ = false;
    bool failed_ = false;

    [[noreturn]] void fail(const char * message) {
        throw std::runtime_error(std::string("invalid archive JSON text stream: ") + message);
    }

    void ensure_usable() const {
        if (failed_) throw std::logic_error("archive text stream is failed");
        if (finished_) throw std::logic_error("archive text stream is already finished");
    }

    static bool is_ws(unsigned char c) noexcept { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
    static bool is_fast_ascii_value_byte(unsigned char c) noexcept {
        return c >= 0x20 && c < 0x80 && c != '"' && c != '\\';
    }
    static bool is_digit(unsigned char c) noexcept { return c >= '0' && c <= '9'; }
    static bool is_nonzero_digit(unsigned char c) noexcept { return c >= '1' && c <= '9'; }
    static int hex_value(unsigned char c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    static bool key_equals(const std::array<char, key_prefix_bytes> & key, size_t size,
            bool overlong, std::string_view expected) noexcept {
        return !overlong && size == expected.size() &&
                std::equal(expected.begin(), expected.end(), key.begin());
    }

    bool semantic_ignored_key(const frame & f) const noexcept {
        if (f.current_key_media) return true;
        return key_equals(key_prefix_, key_size_, key_overlong_, "role") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "id") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "tool_call_id") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "call_id") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "type") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "index") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "status") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "finish_reason") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "namespace") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "format") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "tool_calls") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "function") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "arguments") ||
                key_equals(key_prefix_, key_size_, key_overlong_, "name");
    }

    semantic_path child_semantic_path() const noexcept {
        if (stack_.empty()) return semantic_path::none;
        const frame & parent = stack_.back();
        if (parent.is_root && parent.kind == frame_kind::object) {
            if (parent.current_key_content) return semantic_path::content;
            if (parent.current_key_tool_calls) return semantic_path::tool_calls;
            return semantic_path::none;
        }
        switch (parent.semantic) {
            case semantic_path::content:
                return parent.kind == frame_kind::object && parent.current_key_semantic_ignored
                        ? semantic_path::none : semantic_path::content;
            case semantic_path::tool_calls:
                return parent.kind == frame_kind::array ? semantic_path::tool_call_item : semantic_path::none;
            case semantic_path::tool_call_item:
                return parent.kind == frame_kind::object && parent.current_key_function
                        ? semantic_path::tool_function : semantic_path::none;
            case semantic_path::tool_function:
                if (parent.kind != frame_kind::object) return semantic_path::none;
                if (parent.current_key_name) return semantic_path::tool_name;
                if (parent.current_key_arguments) return semantic_path::tool_arguments;
                return semantic_path::none;
            case semantic_path::tool_arguments:
                // Inside function.arguments these names are user-defined
                // parameter keys, not protocol metadata. Preserve their
                // scalar values while still excluding media/base64 payloads.
                return parent.kind == frame_kind::object && parent.current_key_media
                        ? semantic_path::none : semantic_path::tool_arguments;
            default:
                return semantic_path::none;
        }
    }

    static bool semantic_scalar_path(semantic_path path) noexcept {
        return path == semantic_path::content || path == semantic_path::tool_name ||
                path == semantic_path::tool_arguments;
    }

    static semantic_kind semantic_kind_for(semantic_path path) noexcept {
        return path == semantic_path::content ? semantic_kind::content : semantic_kind::tool_call;
    }

    bool media_key(const frame & f) const noexcept {
        return f.current_key_media;
    }

    bool child_is_included() const noexcept {
        if (stack_.empty()) return extraction_mode_ == mode::all_strings;
        const frame & parent = stack_.back();
        if (!parent.include_subtree) return false;
        if (parent.kind == frame_kind::array) return true;
        if (media_key(parent)) return false;
        if (parent.is_root && extraction_mode_ == mode::root_content_strings) return parent.current_key_content;
        return true;
    }

    bool child_is_in_root_content() const noexcept {
        if (stack_.empty()) return false;
        const frame & parent = stack_.back();
        if (parent.is_root && parent.kind == frame_kind::object) return parent.current_key_content;
        return parent.root_content_subtree;
    }

    bool can_fast_ascii_value_run() const noexcept {
        if (lex_ != lex_state::string || string_role_ != string_role::value ||
                escape_ != escape_state::none || raw_utf8_need_ != 0) return false;
        return (string_included_ || string_semantic_path_ != semantic_path::none) &&
                (value_data_prefix_ || string_data_decided_);
    }

    void emit_ascii_run(const char * data, size_t size) {
        ensure_output_scope();
        while (size != 0) {
            if (output_.size() == limits_.output_chunk_bytes) flush_output();
            const size_t room = limits_.output_chunk_bytes - output_.size();
            const size_t count = std::min(room, size);
            if (count > std::numeric_limits<uint64_t>::max() - emitted_bytes_)
                fail("emitted byte counter overflow");
            output_.append(data, count);
            emitted_bytes_ += count;
            data += count;
            size -= count;
            if (output_.size() == limits_.output_chunk_bytes) flush_output();
        }
    }

    void mark_value_started() {
        if (stack_.empty()) {
            if (root_started_ || root_done_) fail("multiple root values");
            root_started_ = true;
            return;
        }
        frame & parent = stack_.back();
        if (parent.kind == frame_kind::array) {
            if (parent.state != frame_state::array_value_or_end && parent.state != frame_state::array_value)
                fail("array value in wrong position");
            parent.state = frame_state::array_comma_or_end;
        } else {
            if (parent.state != frame_state::object_value) fail("object value in wrong position");
            parent.state = frame_state::object_comma_or_end;
        }
    }

    void begin_value(unsigned char c) {
        const bool included = child_is_included();
        const bool in_root_content = child_is_in_root_content();
        semantic_path semantic = semantic_emit_ ? child_semantic_path() : semantic_path::none;
        if (semantic == semantic_path::tool_name && c != '"') semantic = semantic_path::none;
        mark_value_started();
        switch (c) {
            case '"': begin_string(string_role::value, included, in_root_content, semantic); return;
            case '{': push_container(frame_kind::object, included, in_root_content, semantic); return;
            case '[': push_container(frame_kind::array, included, in_root_content, semantic); return;
            case 't': begin_literal("true", semantic); return;
            case 'f': begin_literal("false", semantic); return;
            case 'n': begin_literal("null", semantic); return;
            case '-':
                lex_ = lex_state::number;
                number_state_ = number_state::minus;
                semantic_number_path_ = semantic_scalar_path(semantic) ? semantic : semantic_path::none;
                if (semantic_number_path_ != semantic_path::none) emit_semantic_scalar("-", 1, semantic_kind_for(semantic));
                return;
            default:
                if (c == '0') {
                    lex_ = lex_state::number;
                    number_state_ = number_state::zero;
                    semantic_number_path_ = semantic_scalar_path(semantic) ? semantic : semantic_path::none;
                    if (semantic_number_path_ != semantic_path::none) emit_semantic_scalar("0", 1, semantic_kind_for(semantic));
                    return;
                }
                if (is_nonzero_digit(c)) {
                    lex_ = lex_state::number;
                    number_state_ = number_state::integer;
                    semantic_number_path_ = semantic_scalar_path(semantic) ? semantic : semantic_path::none;
                    if (semantic_number_path_ != semantic_path::none) {
                        const char digit = static_cast<char>(c);
                        emit_semantic_scalar(&digit, 1, semantic_kind_for(semantic));
                    }
                    return;
                }
                fail("expected JSON value");
        }
    }

    void push_container(frame_kind kind, bool included, bool in_root_content, semantic_path semantic) {
        if (stack_.size() >= limits_.max_depth) fail("maximum nesting depth exceeded");
        frame f;
        f.kind = kind;
        f.state = kind == frame_kind::array ? frame_state::array_value_or_end : frame_state::object_key_or_end;
        f.include_subtree = included;
        f.root_content_subtree = in_root_content;
        f.is_root = stack_.empty();
        f.semantic = semantic;
        // In root-content mode only the root object's content member is selected.
        if (f.is_root && extraction_mode_ == mode::root_content_strings)
            f.include_subtree = kind == frame_kind::object;
        stack_.push_back(f);
    }

    void close_container(frame_kind expected) {
        if (stack_.empty() || stack_.back().kind != expected) fail("mismatched container close");
        const frame_state s = stack_.back().state;
        if (expected == frame_kind::array) {
            if (s != frame_state::array_value_or_end && s != frame_state::array_comma_or_end)
                fail("array closed before a value");
        } else {
            if (s != frame_state::object_key_or_end && s != frame_state::object_comma_or_end)
                fail("object closed before a member completed");
        }
        stack_.pop_back();
        if (stack_.empty()) root_done_ = true;
    }

    void begin_string(string_role role, bool included = false, bool in_root_content = false,
            semantic_path semantic = semantic_path::none) {
        lex_ = lex_state::string;
        string_role_ = role;
        string_included_ = included;
        string_in_root_content_ = in_root_content;
        string_semantic_path_ = role == string_role::value && semantic_scalar_path(semantic)
                ? semantic : semantic_path::none;
        semantic_string_has_value_ = false;
        value_data_prefix_ = false;
        string_data_decided_ = false;
        pending_data_prefix_.clear();
        key_size_ = 0;
        key_overlong_ = false;
        raw_utf8_size_ = raw_utf8_need_ = 0;
        raw_utf8_codepoint_ = raw_utf8_minimum_ = 0;
        unicode_value_ = 0;
        unicode_digits_ = 0;
        pending_high_surrogate_ = 0;
        escape_ = escape_state::none;
    }

    void start_object_key() {
        begin_string(string_role::key);
    }

    void end_string() {
        if (raw_utf8_need_ != 0 || escape_ != escape_state::none || pending_high_surrogate_ != 0)
            fail("incomplete UTF-8 or string escape");
        if (string_role_ == string_role::key) {
            if (stack_.empty() || stack_.back().kind != frame_kind::object) fail("object key outside object");
            frame & f = stack_.back();
            f.current_key_media = key_equals(key_prefix_, key_size_, key_overlong_, "data") ||
                    key_equals(key_prefix_, key_size_, key_overlong_, "image_url") ||
                    key_equals(key_prefix_, key_size_, key_overlong_, "audio") ||
                    key_equals(key_prefix_, key_size_, key_overlong_, "video") ||
                    key_equals(key_prefix_, key_size_, key_overlong_, "base64");
            f.current_key_content = key_equals(key_prefix_, key_size_, key_overlong_, "content");
            f.current_key_tool_calls = key_equals(key_prefix_, key_size_, key_overlong_, "tool_calls");
            f.current_key_function = key_equals(key_prefix_, key_size_, key_overlong_, "function");
            f.current_key_name = key_equals(key_prefix_, key_size_, key_overlong_, "name");
            f.current_key_arguments = key_equals(key_prefix_, key_size_, key_overlong_, "arguments");
            f.current_key_semantic_ignored = semantic_ignored_key(f);
            if (f.is_root) {
                if (f.current_key_content) root_content_found_ = true;
                if (f.current_key_tool_calls) root_tool_calls_found_ = true;
            }
            f.state = frame_state::object_colon;
        } else if (string_included_) {
            if (!value_data_prefix_) {
                emit_data_pending();
                emit_scalar("\n", 1);
                flush_if_full();
            }
            complete_value();
        } else {
            complete_value();
        }
        if (string_semantic_path_ != semantic_path::none && !value_data_prefix_ && semantic_string_has_value_) {
            const char separator = '\n';
            emit_semantic_scalar(&separator, 1, semantic_kind_for(string_semantic_path_));
        }
        string_semantic_path_ = semantic_path::none;
        semantic_string_has_value_ = false;
        lex_ = lex_state::normal;
    }

    void append_key_bytes(const char * data, size_t size) {
        if (key_overlong_) return;
        const size_t room = key_prefix_bytes - key_size_;
        const size_t keep = std::min(room, size);
        if (keep) std::memcpy(key_prefix_.data() + key_size_, data, keep);
        key_size_ += keep;
        if (keep != size) key_overlong_ = true;
    }

    void decoded_scalar(const char * data, size_t size) {
        if (string_role_ == string_role::key) {
            append_key_bytes(data, size);
            return;
        }
        if ((!string_included_ && string_semantic_path_ == semantic_path::none) || value_data_prefix_) return;
        if (string_data_decided_) {
            if (string_included_) {
                emit_scalar(data, size);
                flush_if_full();
            }
            if (string_semantic_path_ != semantic_path::none) {
                emit_semantic_scalar(data, size, semantic_kind_for(string_semantic_path_));
                semantic_string_has_value_ = true;
            }
            return;
        }
        static constexpr std::string_view data_prefix = "data:";
        bool remains_prefix = pending_data_prefix_.size() + size <= data_prefix.size();
        if (remains_prefix) {
            for (size_t i = 0; i < pending_data_prefix_.size(); ++i) {
                if (pending_data_prefix_[i] != data_prefix[i]) { remains_prefix = false; break; }
            }
        }
        if (remains_prefix) {
            for (size_t i = 0; i < size; ++i) {
                if (data[i] != data_prefix[pending_data_prefix_.size() + i]) { remains_prefix = false; break; }
            }
        }
        if (!remains_prefix) {
            emit_data_pending();
            string_data_decided_ = true;
            if (string_included_) {
                emit_scalar(data, size);
                flush_if_full();
            }
            if (string_semantic_path_ != semantic_path::none) {
                emit_semantic_scalar(data, size, semantic_kind_for(string_semantic_path_));
                semantic_string_has_value_ = true;
            }
            return;
        }
        pending_data_prefix_.append(data, size);
        if (pending_data_prefix_.size() == data_prefix.size()) {
            value_data_prefix_ = true;
            pending_data_prefix_.clear();
        }
    }

    void emit_data_pending() {
        if (!pending_data_prefix_.empty()) {
            if (string_included_) emit_scalar(pending_data_prefix_.data(), pending_data_prefix_.size());
            if (string_semantic_path_ != semantic_path::none) {
                emit_semantic_scalar(pending_data_prefix_.data(), pending_data_prefix_.size(),
                        semantic_kind_for(string_semantic_path_));
                semantic_string_has_value_ = true;
            }
            pending_data_prefix_.clear();
            if (string_included_) flush_if_full();
        }
    }

    void emit_scalar(const char * data, size_t size) {
        if (size == 0) return;
        if (size > limits_.output_chunk_bytes) fail("decoded scalar exceeds output chunk size");
        if (size > std::numeric_limits<uint64_t>::max() - emitted_bytes_) fail("emitted byte counter overflow");
        ensure_output_scope();
        if (output_.size() + size > limits_.output_chunk_bytes) flush_output();
        output_.append(data, size);
        emitted_bytes_ += size;
    }

    void flush_if_full() {
        if (output_.size() >= limits_.output_chunk_bytes) flush_output();
    }

    void emit_semantic_scalar(const char * data, size_t size, semantic_kind kind) {
        if (!semantic_emit_ || size == 0) return;
        if (size > std::numeric_limits<uint64_t>::max() - semantic_emitted_bytes_) fail("semantic emitted byte counter overflow");
        if (semantic_scope_known_ && semantic_output_scope_ != kind) flush_semantic_output();
        semantic_output_scope_ = kind;
        semantic_scope_known_ = true;
        if (size <= limits_.output_chunk_bytes) {
            if (semantic_output_.size() + size > limits_.output_chunk_bytes) flush_semantic_output();
            semantic_output_.append(data, size);
            semantic_emitted_bytes_ += size;
            return;
        }
        while (size != 0) {
            if (semantic_output_.size() == limits_.output_chunk_bytes) flush_semantic_output();
            const size_t room = limits_.output_chunk_bytes - semantic_output_.size();
            const size_t count = std::min(room, size);
            semantic_output_.append(data, count);
            semantic_emitted_bytes_ += count;
            data += count;
            size -= count;
            if (semantic_output_.size() == limits_.output_chunk_bytes) flush_semantic_output();
        }
    }

    void flush_semantic_output() {
        if (semantic_output_.empty()) return;
        const std::string_view view(semantic_output_.data(), semantic_output_.size());
        if (!semantic_emit_(view, semantic_output_scope_)) fail("semantic text callback rejected output");
        semantic_output_.clear();
    }

    void flush_output() {
        if (output_.empty()) return;
        const std::string_view view(output_.data(), output_.size());
        if (!emit_(view, output_in_root_content_)) fail("text callback rejected output");
        output_.clear();
    }

    void ensure_output_scope() {
        if (!output_.empty() && output_scope_known_ && output_in_root_content_ != string_in_root_content_)
            flush_output();
        output_in_root_content_ = string_in_root_content_;
        output_scope_known_ = true;
    }

    void complete_value() {
        if (stack_.empty()) root_done_ = true;
    }

    void begin_literal(const char * literal, semantic_path semantic) {
        lex_ = lex_state::literal;
        literal_expected_ = literal;
        literal_position_ = 1;
        semantic_literal_path_ = semantic_scalar_path(semantic) ? semantic : semantic_path::none;
    }

    void finish_semantic_number() {
        if (semantic_number_path_ == semantic_path::none) return;
        const char separator = '\n';
        emit_semantic_scalar(&separator, 1, semantic_kind_for(semantic_number_path_));
        semantic_number_path_ = semantic_path::none;
    }

    bool number_terminated() const noexcept {
        return number_state_ == number_state::zero || number_state_ == number_state::integer ||
                number_state_ == number_state::fraction || number_state_ == number_state::exponent_digits;
    }

    bool is_value_delimiter(unsigned char c) const noexcept {
        return is_ws(c) || c == ',' || c == ']' || c == '}';
    }

    void process(unsigned char c) {
        bool again = true;
        while (again) {
            again = false;
            if (lex_ == lex_state::string) {
                process_string(c);
                return;
            }
            if (lex_ == lex_state::literal) {
                if (literal_expected_[literal_position_] != static_cast<char>(c)) fail("invalid JSON literal");
                ++literal_position_;
                if (literal_expected_[literal_position_] == '\0') {
                    if ((literal_expected_[0] == 't' || literal_expected_[0] == 'f') &&
                            semantic_literal_path_ != semantic_path::none) {
                        emit_semantic_scalar(literal_expected_, literal_expected_[0] == 't' ? 4 : 5,
                                semantic_kind_for(semantic_literal_path_));
                        const char separator = '\n';
                        emit_semantic_scalar(&separator, 1, semantic_kind_for(semantic_literal_path_));
                    }
                    semantic_literal_path_ = semantic_path::none;
                    lex_ = lex_state::normal;
                    complete_value();
                }
                return;
            }
            if (lex_ == lex_state::number) {
                if (process_number(c)) {
                    again = true;
                    continue;
                }
                return;
            }
            process_normal(c);
        }
    }

    bool process_number(unsigned char c) {
        const bool delimiter = is_value_delimiter(c);
        if (delimiter) {
            if (!number_terminated()) fail("invalid or incomplete JSON number");
            finish_semantic_number();
            lex_ = lex_state::normal;
            complete_value();
            return true;
        }
        switch (number_state_) {
            case number_state::minus:
                if (c == '0') number_state_ = number_state::zero;
                else if (is_nonzero_digit(c)) number_state_ = number_state::integer;
                else fail("invalid JSON number after minus");
                break;
            case number_state::zero:
                if (c == '.') number_state_ = number_state::dot;
                else if (c == 'e' || c == 'E') number_state_ = number_state::exponent_mark;
                else fail("leading zero or invalid JSON number character");
                break;
            case number_state::integer:
                if (is_digit(c)) break;
                if (c == '.') number_state_ = number_state::dot;
                else if (c == 'e' || c == 'E') number_state_ = number_state::exponent_mark;
                else fail("invalid JSON number character");
                break;
            case number_state::dot:
                if (!is_digit(c)) fail("fraction requires a digit");
                number_state_ = number_state::fraction;
                break;
            case number_state::fraction:
                if (is_digit(c)) break;
                if (c == 'e' || c == 'E') number_state_ = number_state::exponent_mark;
                else fail("invalid JSON fraction character");
                break;
            case number_state::exponent_mark:
                if (c == '+' || c == '-') number_state_ = number_state::exponent_sign;
                else if (is_digit(c)) number_state_ = number_state::exponent_digits;
                else fail("exponent requires a digit");
                break;
            case number_state::exponent_sign:
                if (!is_digit(c)) fail("exponent sign requires a digit");
                number_state_ = number_state::exponent_digits;
                break;
            case number_state::exponent_digits:
                if (!is_digit(c)) fail("invalid JSON exponent character");
                break;
        }
        if (semantic_number_path_ != semantic_path::none) {
            const char byte = static_cast<char>(c);
            emit_semantic_scalar(&byte, 1, semantic_kind_for(semantic_number_path_));
        }
        return false;
    }

    void process_normal(unsigned char c) {
        if (is_ws(c)) return;
        if (root_done_) fail("trailing non-whitespace after root value");
        if (stack_.empty()) {
            if (!root_started_) begin_value(c);
            else fail("invalid data after root value");
            return;
        }
        frame & f = stack_.back();
        switch (f.state) {
            case frame_state::array_value_or_end:
                if (c == ']') close_container(frame_kind::array);
                else begin_value(c);
                return;
            case frame_state::array_value:
                if (c == ']') fail("trailing comma in array");
                begin_value(c);
                return;
            case frame_state::array_comma_or_end:
                if (c == ',') f.state = frame_state::array_value;
                else if (c == ']') close_container(frame_kind::array);
                else fail("expected comma or array end");
                return;
            case frame_state::object_key_or_end:
                if (c == '}') close_container(frame_kind::object);
                else if (c == '"') start_object_key();
                else fail("expected object key or end");
                return;
            case frame_state::object_key:
                if (c == '"') start_object_key();
                else fail("expected object key after comma");
                return;
            case frame_state::object_colon:
                if (c == ':') f.state = frame_state::object_value;
                else fail("expected colon after object key");
                return;
            case frame_state::object_value:
                begin_value(c);
                return;
            case frame_state::object_comma_or_end:
                if (c == ',') f.state = frame_state::object_key;
                else if (c == '}') close_container(frame_kind::object);
                else fail("expected comma or object end");
                return;
        }
    }

    void process_string(unsigned char c) {
        if (escape_ == escape_state::none) {
            if (c == '"') {
                end_string();
                return;
            }
            if (c == '\\') {
                if (raw_utf8_need_ != 0) fail("escape inside incomplete UTF-8 sequence");
                escape_ = escape_state::after_slash;
                return;
            }
            if (c < 0x20) fail("unescaped control character in string");
            consume_raw_utf8(c);
            return;
        }
        switch (escape_) {
            case escape_state::after_slash:
                switch (c) {
                    case '"': decoded_scalar("\"", 1); escape_ = escape_state::none; return;
                    case '\\': decoded_scalar("\\", 1); escape_ = escape_state::none; return;
                    case '/': decoded_scalar("/", 1); escape_ = escape_state::none; return;
                    case 'b': decoded_scalar("\b", 1); escape_ = escape_state::none; return;
                    case 'f': decoded_scalar("\f", 1); escape_ = escape_state::none; return;
                    case 'n': decoded_scalar("\n", 1); escape_ = escape_state::none; return;
                    case 'r': decoded_scalar("\r", 1); escape_ = escape_state::none; return;
                    case 't': decoded_scalar("\t", 1); escape_ = escape_state::none; return;
                    case 'u': unicode_value_ = 0; unicode_digits_ = 0; escape_ = escape_state::unicode; return;
                    default: fail("invalid JSON string escape");
                }
            case escape_state::unicode:
                read_unicode_digit(c, false);
                return;
            case escape_state::low_slash:
                if (c != '\\') fail("high surrogate is not followed by a low surrogate");
                escape_ = escape_state::low_u;
                return;
            case escape_state::low_u:
                if (c != 'u') fail("high surrogate is not followed by a Unicode escape");
                unicode_value_ = 0;
                unicode_digits_ = 0;
                escape_ = escape_state::low_unicode;
                return;
            case escape_state::low_unicode:
                read_unicode_digit(c, true);
                return;
            case escape_state::none:
                break;
        }
    }

    void read_unicode_digit(unsigned char c, bool low) {
        const int h = hex_value(c);
        if (h < 0) fail("invalid hexadecimal digit in Unicode escape");
        unicode_value_ = static_cast<uint16_t>((unicode_value_ << 4) | h);
        if (++unicode_digits_ != 4) return;
        const uint16_t unit = unicode_value_;
        if (low) {
            if (unit < 0xdc00 || unit > 0xdfff) fail("invalid low surrogate");
            const uint32_t cp = 0x10000 + ((uint32_t(pending_high_surrogate_ - 0xd800) << 10) | (unit - 0xdc00));
            pending_high_surrogate_ = 0;
            encode_scalar(cp);
            escape_ = escape_state::none;
        } else if (unit >= 0xd800 && unit <= 0xdbff) {
            pending_high_surrogate_ = unit;
            escape_ = escape_state::low_slash;
        } else if (unit >= 0xdc00 && unit <= 0xdfff) {
            fail("unpaired low surrogate");
        } else {
            encode_scalar(unit);
            escape_ = escape_state::none;
        }
    }

    void encode_scalar(uint32_t cp) {
        char bytes[4];
        size_t n = 0;
        if (cp <= 0x7f) bytes[n++] = static_cast<char>(cp);
        else if (cp <= 0x7ff) {
            bytes[n++] = static_cast<char>(0xc0 | (cp >> 6));
            bytes[n++] = static_cast<char>(0x80 | (cp & 0x3f));
        } else if (cp <= 0xffff) {
            if (cp >= 0xd800 && cp <= 0xdfff) fail("invalid Unicode scalar");
            bytes[n++] = static_cast<char>(0xe0 | (cp >> 12));
            bytes[n++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            bytes[n++] = static_cast<char>(0x80 | (cp & 0x3f));
        } else if (cp <= 0x10ffff) {
            bytes[n++] = static_cast<char>(0xf0 | (cp >> 18));
            bytes[n++] = static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
            bytes[n++] = static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            bytes[n++] = static_cast<char>(0x80 | (cp & 0x3f));
        } else fail("Unicode scalar out of range");
        decoded_scalar(bytes, n);
    }

    void consume_raw_utf8(unsigned char c) {
        if (raw_utf8_need_ == 0) {
            if (c <= 0x7f) {
                const char byte = static_cast<char>(c);
                decoded_scalar(&byte, 1);
                return;
            }
            raw_utf8_[0] = c;
            raw_utf8_size_ = 1;
            if (c >= 0xc2 && c <= 0xdf) {
                raw_utf8_need_ = 1; raw_utf8_codepoint_ = c & 0x1f; raw_utf8_minimum_ = 0x80;
            } else if (c >= 0xe0 && c <= 0xef) {
                raw_utf8_need_ = 2; raw_utf8_codepoint_ = c & 0x0f; raw_utf8_minimum_ = 0x800;
            } else if (c >= 0xf0 && c <= 0xf4) {
                raw_utf8_need_ = 3; raw_utf8_codepoint_ = c & 0x07; raw_utf8_minimum_ = 0x10000;
            } else fail("invalid UTF-8 leading byte");
            return;
        }
        if ((c & 0xc0) != 0x80) fail("invalid UTF-8 continuation byte");
        raw_utf8_[raw_utf8_size_++] = c;
        raw_utf8_codepoint_ = (raw_utf8_codepoint_ << 6) | (c & 0x3f);
        if (--raw_utf8_need_ == 0) {
            if (raw_utf8_codepoint_ < raw_utf8_minimum_ || raw_utf8_codepoint_ > 0x10ffff ||
                    (raw_utf8_codepoint_ >= 0xd800 && raw_utf8_codepoint_ <= 0xdfff))
                fail("invalid UTF-8 scalar");
            decoded_scalar(reinterpret_cast<const char *>(raw_utf8_.data()), raw_utf8_size_);
            raw_utf8_size_ = 0;
        }
    }
};

} // namespace server_archive_text_stream
