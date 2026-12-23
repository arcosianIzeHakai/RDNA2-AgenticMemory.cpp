#include "fly-accept.h"

#include <algorithm>

namespace fly_accept {

gate::gate(config cfg) : cfg_(cfg) {
    cfg_.tau = std::max(0.0, cfg_.tau);
    if (cfg_.deferred_window == 0) {
        cfg_.deferred_window = 1;
    }
}

void gate::reset() {
    pending_.clear();
    steps_since_loose_ = 0;
}

decision gate::evaluate(const position & pos) {
    decision out;
    out.delta_logp = pos.logprob_target_top1 - pos.logprob_draft;

    // Exact match is always accepted.
    if (pos.draft_token == pos.target_top1) {
        out.result = verdict::Accept;
        out.reason = "exact match";
        return out;
    }

    if (!cfg_.enabled) {
        out.result = verdict::Reject;
        out.reason = "disabled";
        return out;
    }

    // Control-sensitive tokens are never loosely accepted.
    if (pos.is_protected) {
        out.result = verdict::Reject;
        out.reason = "control-sensitive token";
        return out;
    }

    // Tier 1: entropy gate. A nearly deterministic step has no plausible
    // alternative, so a mismatch there is a genuine error.
    out.entropy_gate_open = pos.entropy_nats >= cfg_.entropy_gate_nats;
    if (!out.entropy_gate_open) {
        out.result = verdict::Reject;
        out.reason = "entropy gate closed";
        return out;
    }

    // Tier 2: dlogP threshold.
    if (out.delta_logp >= cfg_.tau) {
        out.result = verdict::Reject;
        out.reason = "delta logP above tau";
        return out;
    }

    // Provisional accept, tracked by the deferred window.
    out.result   = verdict::LooseAccept;
    out.deferred = true;
    out.reason   = "provisional loose accept";
    pending_.push_back(pos.draft_token);
    steps_since_loose_ = 0;
    ++loose_accepts_;
    return out;
}

uint32_t gate::observe_following(int32_t target_top1) {
    if (pending_.empty()) {
        return 0;
    }
    ++steps_since_loose_;

    // The target re-converged on the same token: the provisional accept holds.
    if (target_top1 == pending_.front()) {
        pending_.erase(pending_.begin());
        steps_since_loose_ = 0;
        ++confirms_;
        return 0;
    }

    // The deferred window expired without re-convergence: roll back.
    if (steps_since_loose_ >= cfg_.deferred_window) {
        const uint32_t rolled = static_cast<uint32_t>(pending_.size());
        pending_.clear();
        steps_since_loose_ = 0;
        rollbacks_ += rolled;
        return rolled;
    }
    return 0;
}

} // namespace fly_accept
