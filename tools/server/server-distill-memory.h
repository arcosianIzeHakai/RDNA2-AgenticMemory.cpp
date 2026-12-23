#pragma once
// 1192 TT-Distill second slice - the O(1) ring wired to a real llama memory.
//
// Each physical ring slot owns one llama sequence id. The ring permutation
// decides which sequence a logical slot names, so a swap only exchanges two
// indices: no KV bytes move, no graph is rebuilt, and no allocation happens.
// Saving, restoring and evicting a slot go through llama_memory_seq_cp /
// llama_memory_seq_rm after the memory's own per-sequence capability
// preflights; a memory type that does not support the operation fails closed
// instead of silently degrading.

#include "llama.h"
#include "server-distill-ring.h"

#include <string>
#include <vector>

namespace server_distill {

class memory_ring {
public:
    // `slots` logical contexts use sequence ids [first_seq, first_seq+slots).
    // `live_seq` is the sequence the caller's batch carries and must be one of
    // them. Refuses a memory that cannot remove a whole sequence.
    static bool create(llama_memory_t memory, size_t slots, llama_seq_id first_seq,
            llama_seq_id live_seq, memory_ring & out, std::string & error);

    bool valid() const { return memory_ != nullptr; }
    size_t slots() const { return ring_.slots(); }
    uint64_t swaps() const { return ring_.swaps(); }
    llama_seq_id live_sequence() const { return live_; }

    // Sequence id the next batch must carry for this logical slot.
    llama_seq_id sequence(size_t logical) const { return seqs_.at(ring_.physical(logical)); }

    // O(1): exchanges the sequence ids of two logical slots. Both slots must
    // hold a saved context (checked through the real memory extents); no KV
    // data moves and the swap count is the receipt.
    bool swap(size_t a, size_t b, std::string & error);

    // Copies the live sequence into a logical slot (llama_memory_seq_cp) after
    // the memory's save/restore preflights. The slot's old contents are dropped.
    bool save(size_t logical, std::string & error);
    // Clears the live sequence and copies a logical slot into it.
    bool restore(size_t logical, std::string & error);
    // Drops a logical slot's whole sequence (llama_memory_seq_rm).
    bool evict(size_t logical, std::string & error);

    llama_pos pos_min(size_t logical) const { return llama_memory_seq_pos_min(memory_, sequence(logical)); }
    llama_pos pos_max(size_t logical) const { return llama_memory_seq_pos_max(memory_, sequence(logical)); }

private:
    llama_memory_t memory_ = nullptr;
    context_ring ring_{2, 1};
    std::vector<llama_seq_id> seqs_;
    llama_seq_id live_ = 0;
};

} // namespace server_distill
