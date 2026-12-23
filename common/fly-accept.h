#pragma once

// FLy: Training-Free Loosely Speculative Decoding (arXiv 2511.22972).
//
// The two-tier gate of the paper:
//
//   1. Entropy-level gate: a draft-target mismatch is only considered when the
//      target distribution is soft enough that several continuations are
//      plausible. A nearly deterministic step never loose-accepts.
//   2. Token-level deferred window: a loose accept is *provisional*. If the
//      target re-converges on the same token within W positions the accept is
//      confirmed; otherwise the provisional tokens are rolled back and normal
//      exact verification resumes.
//
// A mismatch is loose-accepted only when
//     dlogP = logP_target(top1) - logP_target(draft) < tau
// and the token is not control-sensitive (chat markers, EOS, ...).
// tau = 0 reduces the gate to exact-match decoding. The gate is lossy and is
// off by default.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fly_accept {

struct config {
    bool     enabled           = false;
    double   tau               = 0.30;
    uint32_t deferred_window   = 6;
    double   entropy_gate_nats = 1.0; // minimum target entropy for a loose accept
};

struct position {
    int32_t draft_token         = 0;
    int32_t target_top1         = 0;
    double  logprob_target_top1 = 0.0;
    double  logprob_draft       = 0.0;
    double  entropy_nats        = 0.0;
    bool    is_protected        = false;
};

enum class verdict : uint8_t {
    Accept      = 0, // exact match
    LooseAccept = 1, // provisional, subject to the deferred window
    Reject      = 2,
};

struct decision {
    verdict     result            = verdict::Reject;
    double      delta_logp        = 0.0;
    bool        entropy_gate_open = false;
    bool        deferred          = false;
    std::string reason;
};

class gate {
public:
    explicit gate(config cfg = {});

    bool is_enabled() const noexcept { return cfg_.enabled; }

    decision evaluate(const position & pos);

    // Feeds the next target top-1 token. Returns the number of provisional
    // tokens that must be rolled back now (0 while the window is open or after
    // a confirmation).
    uint32_t observe_following(int32_t target_top1);

    size_t loose_accepts() const noexcept { return loose_accepts_; }
    size_t confirms() const noexcept { return confirms_; }
    size_t rollbacks() const noexcept { return rollbacks_; }
    size_t pending() const noexcept { return pending_.size(); }

    void reset();

private:
    config cfg_;
    std::vector<int32_t> pending_; // provisional loose-accepted tokens
    uint32_t steps_since_loose_ = 0;
    size_t   loose_accepts_ = 0;
    size_t   confirms_ = 0;
    size_t   rollbacks_ = 0;
};

} // namespace fly_accept
