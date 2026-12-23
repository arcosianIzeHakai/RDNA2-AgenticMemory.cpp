#pragma once

#include "sampling.h"

// Only the chosen branch advances this clone. Its owner must remain unchanged
// and exclusively held until commit; no external callbacks may mutate it.
// Discarding the transaction leaves the live grammar, reasoning, history,
// distribution RNG and sampling-chain state untouched.
class common_draft_tree_sampler_transaction {
    common_sampler * source_;
    common_sampler_ptr staged_;
public:
    explicit common_draft_tree_sampler_transaction(common_sampler * source) :
        source_(source), staged_(source ? common_sampler_clone(source) : nullptr) {}

    common_sampler * get() const { return staged_.get(); }
    explicit operator bool() const { return bool(staged_); }
    bool can_commit(const common_sampler_ptr & owner) const noexcept {
        return source_ && staged_ && owner.get() == source_;
    }
    bool commit(common_sampler_ptr & owner) noexcept {
        if (!can_commit(owner)) return false;
        owner.swap(staged_);
        source_ = nullptr;
        return true;
    }
};
