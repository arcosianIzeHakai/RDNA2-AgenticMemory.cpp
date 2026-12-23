#include "server-replay-memo.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

extern "C" {
#include "hash/sha256/sha256.h"
}

namespace {

using server_memory_archive::archive;
using server_memory_archive::identity;
using server_memory_archive::json;
using server_memory_archive::source_metadata;

constexpr size_t           FIXED_WORKSPACE_ESTIMATE = 8192;

class fingerprint_builder {
public:
    explicit fingerprint_builder(std::string_view domain) {
        sha256_init(&ctx);
        add_string("format", "server-replay-memo-fingerprint-v1");
        add_string("domain", domain);
    }
    void add_string(std::string_view name, std::string_view value) {
        add_field(name, reinterpret_cast<const unsigned char *>(value.data()), value.size());
    }
    void add_u64(std::string_view name, uint64_t value) {
        unsigned char bytes[8];
        for (unsigned i = 0; i < 8; ++i) bytes[i] = static_cast<unsigned char>(value >> (8 * i));
        add_field(name, bytes, sizeof(bytes));
    }
    void add_i64(std::string_view name, int64_t value) { add_u64(name, static_cast<uint64_t>(value)); }
    void add_bool(std::string_view name, bool value) {
        const unsigned char byte = value ? 1 : 0;
        add_field(name, &byte, 1);
    }
    void add_float(std::string_view name, float value) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value), "expected binary32 sampling parameters");
        std::memcpy(&bits, &value, sizeof(bits));
        add_u64(name, bits);
    }
    void add_token(std::string_view name, llama_token token) { add_i64(name, token); }
    void add_enum(std::string_view name, int value) { add_i64(name, value); }
    std::string finish() {
        unsigned char digest[SHA256_DIGEST_SIZE];
        sha256_final(&ctx, digest);
        static constexpr char digits[] = "0123456789abcdef";
        std::string out;
        out.reserve(SHA256_DIGEST_SIZE * 2);
        for (unsigned char byte : digest) {
            out.push_back(digits[byte >> 4]);
            out.push_back(digits[byte & 0x0f]);
        }
        return out;
    }
private:
    sha256_t ctx{};
    void update_length(uint64_t size) {
        unsigned char bytes[8];
        for (unsigned i = 0; i < 8; ++i) bytes[i] = static_cast<unsigned char>(size >> (8 * i));
        sha256_update(&ctx, bytes, sizeof(bytes));
    }
    void add_field(std::string_view name, const unsigned char * bytes, size_t size) {
        update_length(name.size());
        sha256_update(&ctx, reinterpret_cast<const unsigned char *>(name.data()), name.size());
        update_length(size);
        if (size) sha256_update(&ctx, bytes, size);
    }
};

std::string sampler_config_sha256(const common_params_sampling & p) {
    fingerprint_builder h("sampler-config-v1");
    h.add_u64("seed", p.seed);
    h.add_i64("n_prev", p.n_prev); h.add_i64("n_probs", p.n_probs); h.add_i64("min_keep", p.min_keep);
    h.add_i64("top_k", p.top_k); h.add_float("top_h", p.top_h); h.add_float("top_p", p.top_p); h.add_float("min_p", p.min_p);
    h.add_float("xtc_probability", p.xtc_probability); h.add_float("xtc_threshold", p.xtc_threshold);
    h.add_float("typ_p", p.typ_p); h.add_float("temp", p.temp); h.add_float("dynatemp_range", p.dynatemp_range);
    h.add_float("dynatemp_exponent", p.dynatemp_exponent);
    h.add_i64("penalty_last_n", p.penalty_last_n); h.add_float("penalty_repeat", p.penalty_repeat);
    h.add_float("penalty_freq", p.penalty_freq); h.add_float("penalty_present", p.penalty_present);
    h.add_float("dry_multiplier", p.dry_multiplier); h.add_float("dry_base", p.dry_base);
    h.add_i64("dry_allowed_length", p.dry_allowed_length); h.add_i64("dry_penalty_last_n", p.dry_penalty_last_n);
    h.add_float("adaptive_target", p.adaptive_target); h.add_float("adaptive_decay", p.adaptive_decay);
    h.add_i64("mirostat", p.mirostat); h.add_float("top_n_sigma", p.top_n_sigma);
    h.add_float("mirostat_tau", p.mirostat_tau); h.add_float("mirostat_eta", p.mirostat_eta);
    h.add_bool("ignore_eos", p.ignore_eos); h.add_bool("no_perf", p.no_perf);
    h.add_bool("timing_per_token", p.timing_per_token); h.add_u64("user_sampling_config", p.user_sampling_config);
    h.add_u64("samplers_count", p.samplers.size());
    for (auto sampler : p.samplers) h.add_enum("sampler", int(sampler));
    h.add_u64("dry_breakers_count", p.dry_sequence_breakers.size());
    for (const auto & breaker : p.dry_sequence_breakers) h.add_string("dry_breaker", breaker);
    h.add_u64("preserved_tokens_count", p.preserved_tokens.size());
    for (auto token : p.preserved_tokens) h.add_token("preserved_token", token);
    auto add_biases = [&](std::string_view name, const std::vector<llama_logit_bias> & biases) {
        h.add_u64(std::string(name) + "_count", biases.size());
        for (const auto & bias : biases) {
            h.add_token(std::string(name) + "_token", bias.token);
            h.add_float(std::string(name) + "_bias", bias.bias);
        }
    };
    add_biases("logit_bias", p.logit_bias);
    add_biases("logit_bias_eog", p.logit_bias_eog);
    h.add_bool("backend_sampling", p.backend_sampling);
    return h.finish();
}

std::string grammar_config_sha256(const common_params_sampling & p) {
    fingerprint_builder h("grammar-config-v1");
    h.add_enum("grammar_type", int(p.grammar.type));
    h.add_string("grammar", p.grammar.grammar);
    h.add_bool("grammar_lazy", p.grammar_lazy);
    h.add_u64("grammar_triggers_count", p.grammar_triggers.size());
    for (const auto & trigger : p.grammar_triggers) {
        h.add_enum("trigger_type", int(trigger.type));
        h.add_string("trigger_value", trigger.value);
        h.add_token("trigger_token", trigger.token);
    }
    h.add_string("json_schema", p.json_schema);
    h.add_string("generation_prompt", p.generation_prompt);
    h.add_i64("reasoning_budget_tokens", p.reasoning_budget_tokens);
    h.add_bool("reasoning_budget_tracking", p.reasoning_budget_tracking);
    h.add_bool("reasoning_control", p.reasoning_control);
    auto add_tokens = [&](std::string_view name, const std::vector<llama_token> & tokens) {
        h.add_u64(std::string(name) + "_count", tokens.size());
        for (llama_token token : tokens) h.add_token(name, token);
    };
    add_tokens("reasoning_budget_start", p.reasoning_budget_start);
    add_tokens("reasoning_budget_forced", p.reasoning_budget_forced);
    h.add_u64("reasoning_budget_end_count", p.reasoning_budget_end.size());
    for (const auto & end : p.reasoning_budget_end) add_tokens("reasoning_budget_end_tokens", end);
    h.add_string("reasoning_budget_message", p.reasoning_budget_message);
    return h.finish();
}

std::string prefix_sha256(const llama_tokens & tokens, uint32_t n_vocab) {
    fingerprint_builder h("token-prefix-v1");
    h.add_u64("n_vocab", n_vocab);
    h.add_u64("token_count", tokens.size());
    for (llama_token token : tokens) h.add_token("token", token);
    return h.finish();
}

std::string live_generation_sha256(const common_speculative_replay_scope & scope) {
    fingerprint_builder h("native_live_generation_identity_v1");
    h.add_string("request_id", scope.request_id);
    h.add_u64("request_epoch", scope.request_epoch);
    h.add_string("sampler_config", scope.sampler_sha256);
    h.add_string("grammar_config", scope.grammar_sha256);
    h.add_string("prefix_sha256", scope.prefix_sha256);
    h.add_u64("prefix_position", scope.prefix_position);
    return h.finish();
}

bool valid_id(const std::string & value) {
    return !value.empty() && value.size() <= 512 &&
        std::none_of(value.begin(), value.end(), [](unsigned char c) { return c == 0 || c < 0x20; });
}

bool valid_sha256(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

bool valid_kind(common_speculative_replay_kind kind) {
    return kind == common_speculative_replay_kind::completion_replay ||
        kind == common_speculative_replay_kind::decision_memo;
}

const char * kind_name(common_speculative_replay_kind kind) {
    return kind == common_speculative_replay_kind::completion_replay ? "completion_replay" : "decision_memo";
}

std::string memo_event_kind(common_speculative_replay_kind kind, const std::string & relevant_state_sha256) {
    const std::string prefix = std::string("speculative_replay_memo_v1_") + kind_name(kind);
    // Completion records are selected by latest on the explicit prior branch;
    // decision records remain discoverable by their exact state namespace.
    return kind == common_speculative_replay_kind::completion_replay ? prefix : prefix + "_" + relevant_state_sha256;
}

std::string memo_dedupe_key(common_speculative_replay_kind kind, const std::string & source_id) {
    return kind == common_speculative_replay_kind::completion_replay ?
        std::string("source:") + source_id : std::string("proposal");
}

bool parse_kind(const json & value, common_speculative_replay_kind & kind) {
    if (!value.is_string()) return false;
    const std::string name = value.get<std::string>();
    if (name == "completion_replay") kind = common_speculative_replay_kind::completion_replay;
    else if (name == "decision_memo") kind = common_speculative_replay_kind::decision_memo;
    else return false;
    return true;
}

bool valid_scope(const common_speculative_replay_scope & scope) {
    return valid_id(scope.request_id) && valid_sha256(scope.model_sha256) &&
        valid_sha256(scope.tokenizer_sha256) && scope.n_vocab > 0 &&
        valid_id(scope.profile_id) && valid_id(scope.conversation_id) && valid_id(scope.branch_id) &&
        valid_sha256(scope.source_revision_sha256) && valid_sha256(scope.prefix_sha256) &&
        valid_sha256(scope.sampler_sha256) && valid_sha256(scope.sampler_state_sha256) &&
        valid_sha256(scope.grammar_sha256) && valid_sha256(scope.grammar_state_sha256) &&
        valid_sha256(scope.relevant_state_sha256);
}

bool checked_add(size_t a, size_t b, size_t & out) {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool checked_mul(size_t a, size_t b, size_t & out) {
    if (a && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool workspace_estimate(size_t token_count, const common_speculative_replay_scope & scope, size_t & bytes) {
    // Includes the JSON token nodes, serialized decimal tokens, two transient
    // payload copies in archive append, and the fixed scope metadata. This is
    // an admission estimate for one operation, not a persistent archive cap.
    size_t token_bytes = 0;
    size_t scope_bytes = 0;
    for (const auto * field : {&scope.request_id, &scope.model_sha256, &scope.tokenizer_sha256,
            &scope.profile_id, &scope.conversation_id, &scope.branch_id, &scope.source_revision_sha256,
            &scope.prefix_sha256, &scope.sampler_sha256, &scope.sampler_state_sha256,
            &scope.grammar_sha256, &scope.grammar_state_sha256, &scope.relevant_state_sha256}) {
        if (!checked_add(scope_bytes, field->size(), scope_bytes)) return false;
    }
    if (!checked_mul(token_count, size_t(256), token_bytes) ||
            !checked_add(FIXED_WORKSPACE_ESTIMATE, scope_bytes, bytes) ||
            !checked_add(bytes, token_bytes, bytes)) return false;
    return true;
}

bool eligible_assistant_source(const source_metadata & source) {
    if (source.role != "assistant") return false;
    if (source.kind == "assistant_output") {
        // `unknown` is the normal transcript-visible terminal assistant event.
        return source.status == "unknown" || source.status == "completed";
    }
    if (source.kind == "runtime_model_output_v1") return source.status == "completed";
    return false;
}

bool identity_matches_scope(const identity & id, const common_speculative_replay_scope & scope) {
    return id.profile_id == scope.profile_id && id.conversation_id == scope.conversation_id &&
        id.branch_id == scope.branch_id;
}

bool source_verified(archive & db, const identity & id, const std::string & source_id,
        const common_speculative_replay_scope & scope,
        source_metadata & metadata, std::string & error) {
    auto scan = db.open_source_scan(id, id.branch_id, error);
    if (!scan) return false;
    if (scan->source_revision_identity() != scope.source_revision_sha256) {
        error = "replay memo source branch revision changed";
        return false;
    }
    bool found = false;
    if (!scan->find(source_id, metadata, found, error)) return false;
    if (!found || metadata.source_id != source_id || !eligible_assistant_source(metadata) ||
            !valid_sha256(metadata.payload_sha256) || metadata.raw_bytes == 0) {
        error = "replay memo origin is absent or ineligible";
        return false;
    }
    server_memory_archive::source_text_sink verifier;
    verifier.stage = [](std::string_view, bool) { return true; };
    verifier.commit = [](const source_metadata &, bool) { return true; };
    verifier.abort = []() {};
    return db.visit_source_text_staged(*scan, metadata, verifier, {}, error);
}

json encode_scope(const common_speculative_replay_scope & s) {
    return json{
        {"request_id", s.request_id}, {"request_epoch", std::to_string(s.request_epoch)},
        {"model_sha256", s.model_sha256}, {"tokenizer_sha256", s.tokenizer_sha256},
        {"n_vocab", s.n_vocab}, {"profile_id", s.profile_id}, {"conversation_id", s.conversation_id},
        {"branch_id", s.branch_id}, {"transcript_revision", std::to_string(s.transcript_revision)},
        {"source_revision_sha256", s.source_revision_sha256},
        {"prefix_position", std::to_string(s.prefix_position)}, {"prefix_sha256", s.prefix_sha256},
        {"sampler_sha256", s.sampler_sha256}, {"sampler_state_sha256", s.sampler_state_sha256},
        {"grammar_sha256", s.grammar_sha256}, {"grammar_state_sha256", s.grammar_state_sha256},
        {"relevant_state_sha256", s.relevant_state_sha256}
    };
}

bool get_string(const json & value, const char * key, size_t max_bytes, std::string & out) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_string()) return false;
    out = value.at(key).get<std::string>();
    return out.size() <= max_bytes;
}

bool get_u64_string(const json & value, const char * key, uint64_t & out) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_string()) return false;
    const std::string text = value.at(key).get<std::string>();
    if (text.empty()) return false;
    uint64_t parsed = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) return false;
    out = parsed;
    return true;
}

bool decode_scope(const json & value, common_speculative_replay_scope & s) {
    if (!value.is_object()) return false;
    uint64_t vocab = 0;
    if (!get_string(value,"request_id",512,s.request_id) ||
            !get_u64_string(value,"request_epoch",s.request_epoch) ||
            !get_string(value,"model_sha256",64,s.model_sha256) ||
            !get_string(value,"tokenizer_sha256",64,s.tokenizer_sha256) ||
            !value.contains("n_vocab") || !value.at("n_vocab").is_number_integer() ||
            !get_string(value,"profile_id",512,s.profile_id) ||
            !get_string(value,"conversation_id",512,s.conversation_id) ||
            !get_string(value,"branch_id",512,s.branch_id) ||
            !get_u64_string(value,"transcript_revision",s.transcript_revision) ||
            !get_string(value,"source_revision_sha256",64,s.source_revision_sha256) ||
            !get_u64_string(value,"prefix_position",s.prefix_position) ||
            !get_string(value,"prefix_sha256",64,s.prefix_sha256) ||
            !get_string(value,"sampler_sha256",64,s.sampler_sha256) ||
            !get_string(value,"sampler_state_sha256",64,s.sampler_state_sha256) ||
            !get_string(value,"grammar_sha256",64,s.grammar_sha256) ||
            !get_string(value,"grammar_state_sha256",64,s.grammar_state_sha256) ||
            !get_string(value,"relevant_state_sha256",64,s.relevant_state_sha256)) return false;
    const int64_t signed_vocab = value.at("n_vocab").get<int64_t>();
    if (signed_vocab <= 0 || uint64_t(signed_vocab) > std::numeric_limits<uint32_t>::max()) return false;
    vocab = uint64_t(signed_vocab);
    s.n_vocab = uint32_t(vocab);
    return valid_scope(s);
}

bool compatible_scopes(common_speculative_replay_kind kind,
        const common_speculative_replay_scope & source,
        const common_speculative_replay_scope & current) {
    if (source.profile_id != current.profile_id || source.conversation_id != current.conversation_id ||
            source.model_sha256 != current.model_sha256 || source.tokenizer_sha256 != current.tokenizer_sha256 ||
            source.n_vocab != current.n_vocab) return false;
    if (kind == common_speculative_replay_kind::completion_replay) return true;
    return source.relevant_state_sha256 == current.relevant_state_sha256 &&
        source.sampler_sha256 == current.sampler_sha256 &&
        source.grammar_sha256 == current.grammar_sha256;
}

bool exact_tokens(const json & value, uint32_t n_vocab, size_t budget_bytes, llama_tokens & out) {
    out.clear();
    if (!value.is_array()) return false;
    const size_t count = value.size();
    size_t estimate = 0;
    if (!checked_mul(count, sizeof(llama_token) + size_t(32), estimate) || estimate > budget_bytes) return false;
    out.reserve(count);
    for (const auto & item : value) {
        if (!item.is_number_integer()) { out.clear(); return false; }
        const int64_t token = item.get<int64_t>();
        if (token < 0 || uint64_t(token) >= n_vocab) { out.clear(); return false; }
        out.push_back(llama_token(token));
    }
    return !out.empty();
}

} // namespace

namespace server_replay_memo {

bool workspace_required(const common_speculative_replay_scope & scope,
        size_t token_count, size_t & required_bytes) {
    required_bytes = 0;
    return valid_scope(scope) && token_count > 0 && workspace_estimate(token_count, scope, required_bytes);
}

bool make_scope(archive & db, const identity & id, const std::string & request_id,
        uint64_t request_epoch, const std::string & model_sha256,
        const std::string & tokenizer_sha256, uint32_t n_vocab,
        uint64_t transcript_revision, const llama_tokens & prefix_tokens,
        const std::string & relevant_state_sha256,
        const common_params_sampling & sampling,
        common_speculative_replay_scope & out, std::string & error) {
    out = {};
    error.clear();
    if (!id || !valid_id(request_id) || !valid_sha256(model_sha256) ||
            !valid_sha256(tokenizer_sha256) || n_vocab == 0 ||
            (!relevant_state_sha256.empty() && !valid_sha256(relevant_state_sha256)) ||
            std::any_of(prefix_tokens.begin(), prefix_tokens.end(), [&](llama_token token) {
                return token < 0 || uint32_t(token) >= n_vocab;
            })) {
        error = "invalid native replay memo scope input";
        return false;
    }
    try {
        auto scan = db.open_source_scan(id, id.branch_id, error);
        if (!scan) return false;
        out.request_id = request_id;
        out.request_epoch = request_epoch;
        out.model_sha256 = model_sha256;
        out.tokenizer_sha256 = tokenizer_sha256;
        out.n_vocab = n_vocab;
        out.profile_id = id.profile_id;
        out.conversation_id = id.conversation_id;
        out.branch_id = id.branch_id;
        out.transcript_revision = transcript_revision;
        out.source_revision_sha256 = scan->source_revision_identity();
        out.prefix_position = prefix_tokens.size();
        out.prefix_sha256 = prefix_sha256(prefix_tokens, n_vocab);
        out.sampler_sha256 = sampler_config_sha256(sampling);
        out.grammar_sha256 = grammar_config_sha256(sampling);
        out.relevant_state_sha256 = relevant_state_sha256.empty() ?
            out.prefix_sha256 : relevant_state_sha256;
        const std::string live_identity = live_generation_sha256(out);
        out.sampler_state_sha256 = live_identity;
        out.grammar_state_sha256 = live_identity;
        if (!valid_scope(out)) {
            out = {};
            error = "native replay memo scope fingerprints are invalid";
            return false;
        }
        return true;
    } catch (const std::exception & e) {
        out = {};
        error = e.what();
        return false;
    } catch (...) {
        out = {};
        error = "native replay memo scope construction failed";
        return false;
    }
}

capture_status capture(archive & db, const identity & origin_identity,
        common_speculative_replay_kind kind, const common_speculative_replay_scope & scope,
        const std::string & origin_source_id, const llama_tokens & sampled_tokens,
        const limits & budget, result & out, std::string & error) {
    out = {};
    error.clear();
    if (!valid_kind(kind) || !origin_identity || !identity_matches_scope(origin_identity, scope) ||
            !valid_scope(scope) || !valid_id(origin_source_id) || sampled_tokens.empty() ||
            sampled_tokens.size() > std::numeric_limits<uint32_t>::max() ||
            std::any_of(sampled_tokens.begin(), sampled_tokens.end(), [&](llama_token t) {
                return t < 0 || uint32_t(t) >= scope.n_vocab;
            })) {
        error = "invalid native replay memo capture input";
        return capture_status::invalid_input;
    }
    size_t estimate = 0;
    if (budget.workspace_bytes == 0 || !workspace_required(scope, sampled_tokens.size(), estimate) ||
            estimate > budget.workspace_bytes) {
        error = "optional replay memo skipped by workspace admission";
        return capture_status::skipped;
    }
    try {
        source_metadata source;
        if (!source_verified(db, origin_identity, origin_source_id, scope, source, error)) {
            return capture_status::skipped;
        }

        json token_array = json::array();
        for (llama_token token : sampled_tokens) token_array.push_back(int32_t(token));
        json origin = json::object();
        origin["profile_id"] = origin_identity.profile_id;
        origin["conversation_id"] = origin_identity.conversation_id;
        origin["branch_id"] = origin_identity.branch_id;
        origin["source_id"] = source.source_id;
        origin["payload_sha256"] = source.payload_sha256;
        origin["role"] = source.role;
        origin["kind"] = source.kind;
        origin["status"] = source.status;
        json payload = json::object();
        payload["schema"] = 1;
        payload["memo_kind"] = kind_name(kind);
        payload["scope"] = encode_scope(scope);
        payload["origin"] = std::move(origin);
        payload["tokens"] = std::move(token_array);
        std::string memo_source_id;
        const std::string event_kind = memo_event_kind(kind, scope.relevant_state_sha256);
        const std::string dedupe = memo_dedupe_key(kind, source.source_id);
        if (event_kind.size() > 128 || !db.append_auxiliary_event(origin_identity, origin_identity.branch_id,
                "runtime", event_kind, "available", dedupe, payload, memo_source_id, error)) {
            return capture_status::skipped;
        }
        out.token_count = sampled_tokens.size();
        out.memo_source_id = std::move(memo_source_id);
        out.origin_source_id = source.source_id;
        out.origin_payload_sha256 = source.payload_sha256;
        out.origin_branch_id = origin_identity.branch_id;
        return capture_status::stored;
    } catch (const std::exception & e) {
        error = e.what();
        return capture_status::skipped;
    } catch (...) {
        error = "optional replay memo capture failed";
        return capture_status::skipped;
    }
}

restore_status restore(archive & db, const identity & current_identity,
        const identity & origin_identity, common_speculative_replay_kind kind,
        const common_speculative_replay_scope & current_scope,
        const limits & budget, common_speculative_replay_cache & cache, result & out, std::string & error) {
    out = {};
    error.clear();
    if (!valid_kind(kind) || !current_identity || !origin_identity || !valid_scope(current_scope) ||
            current_identity.profile_id != current_scope.profile_id ||
            current_identity.conversation_id != current_scope.conversation_id ||
            current_identity.branch_id != current_scope.branch_id ||
            origin_identity.profile_id != current_identity.profile_id ||
            origin_identity.conversation_id != current_identity.conversation_id) {
        error = "invalid replay memo restore scope";
        return restore_status::invalid_memo;
    }
    if (budget.workspace_bytes == 0) {
        error = "optional replay memo skipped by workspace admission";
        return restore_status::skipped;
    }
    const size_t memo_read_limit = budget.workspace_bytes / 16;
    if (memo_read_limit == 0) {
        error = "optional replay memo skipped by workspace admission";
        return restore_status::skipped;
    }
    try {
        json payload;
        std::string memo_source_id;
        const std::string event_kind = memo_event_kind(kind, current_scope.relevant_state_sha256);
        const bool have_memo = kind == common_speculative_replay_kind::completion_replay ?
            db.get_latest_auxiliary_event_bounded(origin_identity, origin_identity.branch_id,
                event_kind, memo_read_limit, payload, memo_source_id, error) :
            db.get_auxiliary_event_bounded(origin_identity, origin_identity.branch_id,
                event_kind, "proposal", memo_read_limit, payload, memo_source_id, error);
        if (!have_memo) {
            return error.empty() ? restore_status::miss : restore_status::skipped;
        }

        auto memo_scan = db.open_source_scan(origin_identity, origin_identity.branch_id, error);
        if (!memo_scan) return restore_status::skipped;
        source_metadata memo_metadata;
        bool memo_found = false;
        if (!memo_scan->find(memo_source_id, memo_metadata, memo_found, error) || !memo_found ||
                memo_metadata.role != "runtime" || memo_metadata.kind != event_kind ||
                memo_metadata.status != "available") {
            error = "replay memo auxiliary source metadata is invalid";
            return restore_status::invalid_memo;
        }

        if (!payload.is_object() || !payload.contains("schema") || !payload.at("schema").is_number_integer() ||
                payload.at("schema").get<int64_t>() != 1 || !payload.contains("memo_kind")) {
            error = "replay memo payload schema is invalid";
            return restore_status::invalid_memo;
        }
        common_speculative_replay_kind stored_kind{};
        if (!parse_kind(payload.at("memo_kind"), stored_kind) || stored_kind != kind ||
                !payload.contains("scope") || !payload.contains("origin") || !payload.contains("tokens")) {
            error = "replay memo kind or required fields are invalid";
            return restore_status::invalid_memo;
        }
        common_speculative_replay_scope source_scope;
        if (!decode_scope(payload.at("scope"), source_scope) ||
                source_scope.profile_id != origin_identity.profile_id ||
                source_scope.conversation_id != origin_identity.conversation_id ||
                source_scope.branch_id != origin_identity.branch_id ||
                !payload.at("origin").is_object()) {
            error = "replay memo source scope is invalid";
            return restore_status::invalid_memo;
        }
        const json & origin = payload.at("origin");
        std::string origin_profile, origin_chat, origin_branch, stored_source_id, stored_hash;
        if (!get_string(origin,"profile_id",512,origin_profile) ||
                !get_string(origin,"conversation_id",512,origin_chat) ||
                !get_string(origin,"branch_id",512,origin_branch) ||
                !get_string(origin,"source_id",512,stored_source_id) ||
                !get_string(origin,"payload_sha256",64,stored_hash) ||
                !valid_sha256(stored_hash) || origin_profile != origin_identity.profile_id ||
                origin_chat != origin_identity.conversation_id || origin_branch != origin_identity.branch_id ||
                origin_branch != source_scope.branch_id || !valid_id(stored_source_id)) {
            error = "replay memo origin identity is invalid";
            return restore_status::invalid_memo;
        }
        std::string role, origin_event_kind, status;
        if (!get_string(origin,"role",64,role) || !get_string(origin,"kind",128,origin_event_kind) ||
                !get_string(origin,"status",64,status)) {
            error = "replay memo origin event fields are invalid";
            return restore_status::invalid_memo;
        }
        llama_tokens tokens;
        if (!exact_tokens(payload.at("tokens"), source_scope.n_vocab, budget.workspace_bytes / 2, tokens)) {
            error = "replay memo token vector is invalid or exceeds workspace admission";
            return restore_status::invalid_memo;
        }
        size_t estimate = 0;
        if (!workspace_required(source_scope, tokens.size(), estimate) || estimate > budget.workspace_bytes) {
            error = "optional replay memo skipped by workspace admission";
            return restore_status::skipped;
        }
        if (!eligible_assistant_source(source_metadata{stored_source_id, role, origin_event_kind, status, stored_hash, 1})) {
            error = "replay memo origin event is not an eligible assistant completion";
            return restore_status::invalid_memo;
        }
        if (!compatible_scopes(kind, source_scope, current_scope)) {
            error = "replay memo state does not match the current request";
            return restore_status::miss;
        }
        source_metadata checked_source;
        if (!source_verified(db, origin_identity, stored_source_id, source_scope,
                checked_source, error) ||
                checked_source.payload_sha256 != stored_hash || checked_source.role != role ||
                checked_source.kind != origin_event_kind || checked_source.status != status) {
            error = "replay memo origin source failed current archive verification";
            return restore_status::skipped;
        }
        auto current_scan = db.open_source_scan(current_identity, current_identity.branch_id, error);
        if (!current_scan) return restore_status::skipped;
        if (current_scan->source_revision_identity() != current_scope.source_revision_sha256) {
            error = "current replay memo branch revision changed";
            return restore_status::miss;
        }
        common_speculative_replay_scope cache_source_scope = source_scope;
        common_speculative_replay_scope bound_scope = current_scope;
        if (kind == common_speculative_replay_kind::completion_replay) {
            // Scope-complete draft binding uses current request fields. Only
            // the cache reuse key is normalized to the authenticated original
            // memo's selection hash; the original source state is not rewritten.
            bound_scope.relevant_state_sha256 = source_scope.relevant_state_sha256;
        }
        if (!cache.remember(kind, cache_source_scope, stored_source_id, stored_hash, tokens) ||
                !cache.offer(kind, bound_scope)) {
            error = "replay memo could not fit the in-memory proposal cache";
            return restore_status::skipped;
        }
        out.token_count = tokens.size();
        out.memo_source_id = std::move(memo_source_id);
        out.origin_source_id = stored_source_id;
        out.origin_payload_sha256 = stored_hash;
        out.origin_branch_id = origin_branch;
        out.bound_scope = std::move(bound_scope);
        return restore_status::restored;
    } catch (const std::exception & e) {
        error = e.what();
        return restore_status::skipped;
    } catch (...) {
        error = "optional replay memo restore failed";
        return restore_status::skipped;
    }
}

} // namespace server_replay_memo
