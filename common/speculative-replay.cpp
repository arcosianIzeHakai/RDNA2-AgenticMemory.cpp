#include "speculative-replay.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <utility>
extern "C" {
#include "../vendor/hash/sha256/sha256.h"
}

namespace {

bool valid_id(const std::string & value) {
    return !value.empty() && value.size() <= 512 &&
        std::none_of(value.begin(), value.end(), [](unsigned char c) { return c == 0 || c < 0x20; });
}

bool valid_sha256(const std::string & value) {
    return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

bool valid_scope(const common_speculative_replay_scope & scope) {
    return valid_id(scope.request_id) && valid_sha256(scope.model_sha256) &&
        valid_sha256(scope.tokenizer_sha256) && scope.n_vocab > 0 &&
        valid_id(scope.profile_id) && valid_id(scope.conversation_id) && valid_id(scope.branch_id) &&
        valid_sha256(scope.source_revision_sha256) &&
        valid_sha256(scope.prefix_sha256) && valid_sha256(scope.sampler_sha256) &&
        valid_sha256(scope.sampler_state_sha256) && valid_sha256(scope.grammar_sha256) &&
        valid_sha256(scope.grammar_state_sha256) && valid_sha256(scope.relevant_state_sha256);
}

bool same_scope(const common_speculative_replay_scope & a,
        const common_speculative_replay_scope & b) {
    return a.request_id == b.request_id && a.request_epoch == b.request_epoch &&
        a.model_sha256 == b.model_sha256 && a.tokenizer_sha256 == b.tokenizer_sha256 &&
        a.n_vocab == b.n_vocab && a.profile_id == b.profile_id && a.conversation_id == b.conversation_id &&
        a.branch_id == b.branch_id && a.transcript_revision == b.transcript_revision &&
        a.source_revision_sha256 == b.source_revision_sha256 && a.prefix_position == b.prefix_position &&
        a.prefix_sha256 == b.prefix_sha256 && a.sampler_sha256 == b.sampler_sha256 &&
        a.sampler_state_sha256 == b.sampler_state_sha256 && a.grammar_sha256 == b.grammar_sha256 &&
        a.grammar_state_sha256 == b.grammar_state_sha256 &&
        a.relevant_state_sha256 == b.relevant_state_sha256;
}

bool same_reuse_key(common_speculative_replay_kind kind_a,
        const common_speculative_replay_scope & a,
        common_speculative_replay_kind kind_b,
        const common_speculative_replay_scope & b) {
    if (kind_a != kind_b || a.profile_id != b.profile_id || a.conversation_id != b.conversation_id ||
            a.model_sha256 != b.model_sha256 || a.tokenizer_sha256 != b.tokenizer_sha256 ||
            a.n_vocab != b.n_vocab || a.relevant_state_sha256 != b.relevant_state_sha256) return false;
    // Completion tokens are untrusted proposals. A historical sampler/RNG or
    // grammar state must not disable reuse after edits; the current request's
    // exact sampler/grammar binding is still enforced by same_scope() at take,
    // and the target verifier remains authoritative. Decision memos are much
    // narrower and stay bound to the historical decision configuration and
    // exact semantic input fingerprint. Historical branch/prefix and live
    // sampler/grammar state hashes are not reuse keys: state hashes can encode
    // request-local RNG instances and cannot be replayed across requests. The
    // current offer still binds every live field through same_scope().
    return kind_a == common_speculative_replay_kind::completion_replay ||
        (a.sampler_sha256 == b.sampler_sha256 && a.grammar_sha256 == b.grammar_sha256);
}

bool valid_kind(common_speculative_replay_kind kind) {
    return kind == common_speculative_replay_kind::completion_replay ||
        kind == common_speculative_replay_kind::decision_memo;
}

} // namespace

struct common_speculative_replay_cache::impl {
    struct entry {
        common_speculative_replay_kind kind;
        common_speculative_replay_origin origin;
        llama_tokens tokens;
        bool retired = false;
    };
    struct active_offer {
        common_speculative_replay_scope scope;
        common_speculative_replay_kind kind;
        std::shared_ptr<const entry> value;
    };

    explicit impl(size_t entry_limit, size_t token_limit)
        : max_entries(entry_limit), max_tokens(token_limit) {}

    const size_t max_entries;
    const size_t max_tokens;
    mutable std::mutex mutex;
    size_t token_count = 0;
    std::vector<std::shared_ptr<entry>> entries;
    std::vector<active_offer> active;

    void prune_retired() {
        for (auto it=entries.begin();it!=entries.end();) {
            if ((*it)->retired && it->use_count()==1) {
                token_count-=(*it)->tokens.size();
                it=entries.erase(it);
            } else ++it;
        }
    }

    void retire(std::vector<std::shared_ptr<entry>>::iterator & it) {
        const auto & value=*it;
        if (value.use_count()>1) {
            value->retired=true;
            ++it;
        } else {
            token_count-=value->tokens.size();
            it=entries.erase(it);
        }
    }
};

common_speculative_replay_cache::common_speculative_replay_cache(size_t max_entries, size_t max_cached_tokens)
    : pimpl(std::make_unique<impl>(max_entries, max_cached_tokens)) {}

common_speculative_replay_cache::~common_speculative_replay_cache() = default;

bool common_speculative_replay_cache::remember(common_speculative_replay_kind kind,
        const common_speculative_replay_scope & source_scope,
        const std::string & source_id,
        const std::string & source_payload_sha256,
        const llama_tokens & tokens) {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->prune_retired();

    auto erase_key = [&]() {
        pimpl->active.erase(std::remove_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
            return same_reuse_key(offer.value->kind, offer.value->origin.source_scope, kind, source_scope);
        }), pimpl->active.end());
        for (auto it = pimpl->entries.begin(); it != pimpl->entries.end();) {
            const auto & old = **it;
            if (same_reuse_key(old.kind, old.origin.source_scope, kind, source_scope)) {
                pimpl->retire(it);
            } else {
                ++it;
            }
        }
        pimpl->prune_retired();
    };
    auto erase_kind = [&]() {
        pimpl->active.erase(std::remove_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
            return offer.kind == kind;
        }), pimpl->active.end());
        for (auto it=pimpl->entries.begin();it!=pimpl->entries.end();) {
            if ((*it)->kind==kind) pimpl->retire(it);
            else ++it;
        }
        pimpl->prune_retired();
    };

    if (!valid_kind(kind) || !valid_scope(source_scope) ||
            !valid_id(source_id) || !valid_sha256(source_payload_sha256) || tokens.empty()) {
        if (valid_kind(kind)) {
            if (valid_scope(source_scope)) erase_key();
            else erase_kind();
        }
        return false;
    }
    if (tokens.size() > pimpl->max_tokens || tokens.size() > std::numeric_limits<size_t>::max() - pimpl->token_count ||
            std::any_of(tokens.begin(), tokens.end(), [&](llama_token token) {
                return token < 0 || static_cast<uint32_t>(token) >= source_scope.n_vocab;
            })) {
        erase_key();
        return false;
    }

    erase_key();
    if (pimpl->max_entries == 0 || pimpl->max_tokens == 0) return false;

    auto evict_one_unoffered = [&]() {
        const auto victim = std::find_if(pimpl->entries.begin(), pimpl->entries.end(), [&](const auto & candidate) {
            return !candidate->retired && candidate.use_count()==1 &&
                std::none_of(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & active) {
                return active.value == candidate;
            });
        });
        if (victim == pimpl->entries.end()) return false;
        pimpl->token_count -= (*victim)->tokens.size();
        pimpl->entries.erase(victim);
        return true;
    };
    while (pimpl->entries.size() >= pimpl->max_entries ||
            tokens.size() > pimpl->max_tokens - pimpl->token_count) {
        if (!evict_one_unoffered()) return false;
    }

    // Release enough unoffered storage before copying the new token vector so
    // peak retained token payload stays within max_cached_tokens.
    try {
        auto value = std::make_shared<impl::entry>();
        value->kind = kind;
        value->origin.source_scope = source_scope;
        value->origin.source_id = source_id;
        value->origin.source_payload_sha256 = source_payload_sha256;
        value->tokens = tokens;
        pimpl->entries.push_back(std::move(value));
        pimpl->token_count += tokens.size();
    } catch (...) {
        return false;
    }
    return true;
}

bool common_speculative_replay_cache::offer(common_speculative_replay_kind kind,
        const common_speculative_replay_scope & current_scope) {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->prune_retired();

    pimpl->active.erase(std::remove_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
        return offer.scope.request_id == current_scope.request_id &&
            offer.scope.request_epoch == current_scope.request_epoch;
    }), pimpl->active.end());

    if (!valid_kind(kind) || !valid_scope(current_scope) || pimpl->active.size() >= pimpl->max_entries) return false;

    for (auto it = pimpl->entries.rbegin(); it != pimpl->entries.rend(); ++it) {
        const auto & entry = **it;
        if (entry.retired) continue;
        if (!same_reuse_key(entry.kind, entry.origin.source_scope, kind, current_scope)) continue;
        pimpl->active.push_back({ current_scope, kind, *it });
        return true;
    }
    return false;
}

bool common_speculative_replay_cache::take(const common_speculative_replay_scope & current_scope,
        size_t max_tokens, llama_tokens & tokens,
        common_speculative_replay_origin & origin) {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    tokens.clear();
    origin = {};

    auto it = std::find_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
        return offer.scope.request_id == current_scope.request_id &&
            offer.scope.request_epoch == current_scope.request_epoch;
    });
    if (it == pimpl->active.end()) return false;

    const auto value = it->value;
    const bool matches = valid_scope(current_scope) && same_scope(it->scope, current_scope) &&
        same_reuse_key(it->kind, it->scope, value->kind, value->origin.source_scope);
    pimpl->active.erase(it);
    if (!matches || max_tokens == 0) return false;

    const size_t count = std::min(max_tokens, value->tokens.size());
    tokens.assign(value->tokens.begin(), value->tokens.begin() + count);
    origin = value->origin;
    return !tokens.empty();
}

bool common_speculative_replay_cache::take_shared(const common_speculative_replay_scope & current_scope,
        size_t max_tokens, std::shared_ptr<const llama_tokens> & tokens,
        common_speculative_replay_origin & origin) {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->prune_retired();
    tokens.reset();
    origin = {};

    auto it = std::find_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
        return offer.scope.request_id == current_scope.request_id &&
            offer.scope.request_epoch == current_scope.request_epoch;
    });
    if (it == pimpl->active.end()) return false;

    const auto value = it->value;
    const bool matches = valid_scope(current_scope) && same_scope(it->scope, current_scope) &&
        same_reuse_key(it->kind, it->scope, value->kind, value->origin.source_scope);
    pimpl->active.erase(it);
    if (!matches || max_tokens == 0 || value->tokens.empty() || value->tokens.size() > max_tokens) return false;

    // This alias shares the entry control block, so the complete immutable
    // vector remains budget-charged by the cache until the provider releases it.
    tokens = std::shared_ptr<const llama_tokens>(value, &value->tokens);
    origin = value->origin;
    return true;
}

void common_speculative_replay_cache::clear_request(const std::string & request_id, uint64_t request_epoch) {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->active.erase(std::remove_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
        return offer.scope.request_id == request_id && offer.scope.request_epoch == request_epoch;
    }), pimpl->active.end());
}

void common_speculative_replay_cache::invalidate_source_branch(const std::string & profile_id,
        const std::string & conversation_id, const std::string & branch_id,
        const std::string & current_source_revision_sha256) {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->prune_retired();
    const auto matches_branch = [&](const common_speculative_replay_scope & scope) {
        return scope.profile_id == profile_id && scope.conversation_id == conversation_id &&
            scope.branch_id == branch_id && scope.source_revision_sha256 != current_source_revision_sha256;
    };
    pimpl->active.erase(std::remove_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
        return matches_branch(offer.value->origin.source_scope);
    }), pimpl->active.end());
    for (auto it = pimpl->entries.begin(); it != pimpl->entries.end();) {
        if (matches_branch((*it)->origin.source_scope)) {
            pimpl->retire(it);
        } else {
            ++it;
        }
    }
    pimpl->prune_retired();
}

void common_speculative_replay_cache::clear_source_branch(const std::string & profile_id,
        const std::string & conversation_id, const std::string & branch_id) {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->prune_retired();
    const auto matches_branch = [&](const common_speculative_replay_scope & scope) {
        return scope.profile_id == profile_id && scope.conversation_id == conversation_id &&
            scope.branch_id == branch_id;
    };
    pimpl->active.erase(std::remove_if(pimpl->active.begin(), pimpl->active.end(), [&](const impl::active_offer & offer) {
        return matches_branch(offer.value->origin.source_scope);
    }), pimpl->active.end());
    for (auto it = pimpl->entries.begin(); it != pimpl->entries.end();) {
        if (matches_branch((*it)->origin.source_scope)) {
            pimpl->retire(it);
        } else {
            ++it;
        }
    }
    pimpl->prune_retired();
}

void common_speculative_replay_cache::clear() {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->active.clear();
    for (auto it=pimpl->entries.begin();it!=pimpl->entries.end();) pimpl->retire(it);
    pimpl->prune_retired();
}

size_t common_speculative_replay_cache::entry_count() const {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->prune_retired();
    return pimpl->entries.size();
}

size_t common_speculative_replay_cache::cached_token_count() const {
    std::lock_guard<std::mutex> lock(pimpl->mutex);
    pimpl->prune_retired();
    return pimpl->token_count;
}

std::string common_speculative_replay_scope_key(const common_speculative_replay_scope & scope) {
    if (!valid_scope(scope)) return {};
    sha256_t state; sha256_init(&state);
    auto number=[&](uint64_t value) {
        unsigned char bytes[8];
        for (unsigned i=0;i<8;++i) bytes[i]=static_cast<unsigned char>(value>>(8*i));
        sha256_update(&state,bytes,sizeof(bytes));
    };
    auto field=[&](const std::string & value) {
        number(value.size());
        if (!value.empty()) sha256_update(&state,
                reinterpret_cast<const unsigned char *>(value.data()),value.size());
    };
    field(scope.request_id); number(scope.request_epoch);
    field(scope.model_sha256); field(scope.tokenizer_sha256); number(scope.n_vocab);
    field(scope.profile_id); field(scope.conversation_id); field(scope.branch_id);
    number(scope.transcript_revision); field(scope.source_revision_sha256);
    number(scope.prefix_position); field(scope.prefix_sha256);
    field(scope.sampler_sha256); field(scope.sampler_state_sha256);
    field(scope.grammar_sha256); field(scope.grammar_state_sha256);
    field(scope.relevant_state_sha256);
    unsigned char digest[SHA256_DIGEST_SIZE]; sha256_final(&state,digest);
    static constexpr char hex[]="0123456789abcdef";
    std::string key(SHA256_DIGEST_SIZE*2,'0');
    for (size_t i=0;i<SHA256_DIGEST_SIZE;++i) {
        key[2*i]=hex[digest[i]>>4]; key[2*i+1]=hex[digest[i]&15];
    }
    return key;
}

