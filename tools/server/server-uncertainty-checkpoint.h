#pragma once

#include <cstddef>
#include <cstdint>

// Snapshot output and guard state at the same causal boundary as native state.
template<class Guard, class Event>
struct server_uncertainty_checkpoint_accounting {
    Guard guard;
    Event event;
    int32_t interventions = 0;
    int32_t reasoning_tokens = 0;
    int32_t visible_tokens = 0;
    size_t output_bytes = 0;
    size_t output_tokens = 0;
    size_t output_probs = 0;
    size_t suffix_tokens = 0;
    int32_t generated_count = 0;

    void capture(const Guard & g, const Event & e, int32_t i, int32_t r, int32_t v,
                 size_t bytes, size_t tokens, size_t probs, size_t suffix, int32_t generated) {
        guard = g;
        event = e;
        interventions = i;
        reasoning_tokens = r;
        visible_tokens = v;
        output_bytes = bytes;
        output_tokens = tokens;
        output_probs = probs;
        suffix_tokens = suffix;
        generated_count = generated;
    }

    void restore(Guard & g, Event & e, int32_t & i, int32_t & r, int32_t & v) const {
        g = guard;
        e = event;
        i = interventions;
        r = reasoning_tokens;
        v = visible_tokens;
    }
};
