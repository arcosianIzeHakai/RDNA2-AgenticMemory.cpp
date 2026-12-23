#include "server-distill-memory.h"

#include <utility>

namespace server_distill {
namespace {

bool fail(std::string & error, const std::string & reason) {
    error = reason;
    return false;
}

} // namespace

bool memory_ring::create(llama_memory_t memory, size_t slots, llama_seq_id first_seq,
        llama_seq_id live_seq, memory_ring & out, std::string & error) {
    error.clear();
    if (memory == nullptr) {
        return fail(error, "memory ring needs a real llama memory");
    }
    if (slots < 2 || slots > 64) {
        return fail(error, "memory ring needs 2..64 slots");
    }
    if (first_seq < 0 || live_seq < first_seq || live_seq >= first_seq + (llama_seq_id) slots) {
        return fail(error, "live sequence is outside the ring");
    }
    if (!llama_memory_get_seq_rm_capability(memory).full_clear) {
        return fail(error, "memory type cannot remove a whole sequence");
    }
    memory_ring ring;
    ring.memory_ = memory;
    ring.ring_ = context_ring(slots, 1);
    ring.seqs_.resize(slots);
    for (size_t i = 0; i < slots; ++i) {
        ring.seqs_[i] = first_seq + (llama_seq_id) i;
    }
    ring.live_ = live_seq;
    out = std::move(ring);
    return true;
}

bool memory_ring::swap(size_t a, size_t b, std::string & error) {
    error.clear();
    if (memory_ == nullptr) {
        return fail(error, "memory ring is not bound");
    }
    try {
        if (pos_max(a) < 0 || pos_max(b) < 0) {
            return fail(error, "cannot swap an empty context slot");
        }
        ring_.swap(a, b);
    } catch (const std::exception & ex) {
        return fail(error, ex.what());
    }
    return true;
}

bool memory_ring::save(size_t logical, std::string & error) {
    error.clear();
    if (memory_ == nullptr) {
        return fail(error, "memory ring is not bound");
    }
    llama_seq_id target = 0;
    try {
        target = sequence(logical);
    } catch (const std::exception & ex) {
        return fail(error, ex.what());
    }
    if (target == live_) {
        return fail(error, "cannot save the live sequence onto itself");
    }
    if (!llama_memory_state_seq_can_save(memory_, live_)) {
        return fail(error, "memory cannot save the live sequence");
    }
    if (!llama_memory_state_seq_can_restore(memory_, target)) {
        return fail(error, "memory cannot restore into the target slot");
    }
    if (!llama_memory_seq_rm(memory_, target, -1, -1)) {
        return fail(error, "memory refused to drop the target slot");
    }
    llama_memory_seq_cp(memory_, live_, target, -1, -1);
    if (llama_memory_seq_pos_max(memory_, target) != llama_memory_seq_pos_max(memory_, live_)) {
        return fail(error, "copied sequence extent differs from the live one");
    }
    return true;
}

bool memory_ring::restore(size_t logical, std::string & error) {
    error.clear();
    if (memory_ == nullptr) {
        return fail(error, "memory ring is not bound");
    }
    llama_seq_id source = 0;
    try {
        source = sequence(logical);
    } catch (const std::exception & ex) {
        return fail(error, ex.what());
    }
    if (source == live_) {
        return true; // the slot is already the live sequence: nothing to move
    }
    if (!llama_memory_state_seq_can_save(memory_, source)) {
        return fail(error, "memory cannot save the slot sequence");
    }
    if (!llama_memory_state_seq_can_restore(memory_, live_)) {
        return fail(error, "memory cannot restore into the live sequence");
    }
    if (!llama_memory_seq_rm(memory_, live_, -1, -1)) {
        return fail(error, "memory refused to drop the live sequence");
    }
    llama_memory_seq_cp(memory_, source, live_, -1, -1);
    if (llama_memory_seq_pos_max(memory_, live_) != llama_memory_seq_pos_max(memory_, source)) {
        return fail(error, "restored sequence extent differs from the slot");
    }
    return true;
}

bool memory_ring::evict(size_t logical, std::string & error) {
    error.clear();
    if (memory_ == nullptr) {
        return fail(error, "memory ring is not bound");
    }
    llama_seq_id target = 0;
    try {
        target = sequence(logical);
    } catch (const std::exception & ex) {
        return fail(error, ex.what());
    }
    if (target == live_) {
        return fail(error, "cannot evict the live sequence");
    }
    if (!llama_memory_seq_rm(memory_, target, -1, -1)) {
        return fail(error, "memory refused to remove the slot sequence");
    }
    return true;
}

} // namespace server_distill
