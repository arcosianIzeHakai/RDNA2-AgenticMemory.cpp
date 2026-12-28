#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

// Presentation is not proof of evaluation. Only the model completion path may
// acknowledge an image, with its exact input-content and loaded encoder IDs.
namespace server_visual_consumption {
struct scope {
    std::string profile, conversation, branch;
};
struct state {
    bool presented = true;
    bool consumed = false;
    bool retained_reference = false;
    // True only when this exact scope/image/encoder was already presented
    // by an earlier call and has not been consumed since. First
    // presentation and consumed/retained presentations are not duplicates.
    bool duplicate_context_append = false;
    std::string encoder_id;
};
class tracker {
public:
    state present(const scope & owner, const std::string & observation_id,
                  const std::string & frame_hash, const std::string & image_hash,
                  uint64_t generation) {
        std::lock_guard<std::mutex> lock(mu_);
        // Preserve the existing bounded RAM tier. Eviction forgets an
        // acknowledgement; it can never invent consumption or remove SSD data.
        if (entries_.size() >= 128 && entries_.find(key(owner)) == entries_.end())
            entries_.erase(entries_.begin());
        auto & e = entries_[key(owner)];
        if (e.observation_id != observation_id || e.frame_hash != frame_hash ||
                e.image_hash != image_hash || e.generation != generation) {
            e = {observation_id, frame_hash, image_hash, generation, {}, 0};
        }
        const bool consumed = !e.encoder_id.empty();
        const bool duplicate = e.presentations > 0 && !consumed;
        ++e.presentations;
        return {!consumed, consumed, consumed, duplicate, e.encoder_id};
    }
    bool complete(const scope & owner, const std::vector<std::string> & image_ids,
                  const std::string & encoder_id, uint64_t generation) {
        if (encoder_id.empty()) return false;
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = entries_.find(key(owner));
        if (it == entries_.end() || generation < it->second.generation ||
                it->second.image_hash.empty()) return false;
        it->second.generation = generation;
        it->second.encoder_id.clear();
        for (const auto & id : image_ids) {
            if (id == it->second.image_hash) {
                it->second.encoder_id = encoder_id;
                return true;
            }
        }
        return false;
    }
private:
    using owner_key = std::tuple<std::string, std::string, std::string>;
    static owner_key key(const scope & s) { return {s.profile, s.conversation, s.branch}; }
    struct entry {
        std::string observation_id, frame_hash, image_hash;
        uint64_t generation = 0;
        std::string encoder_id;
        uint64_t presentations = 0;
    };
    std::mutex mu_;
    std::map<owner_key, entry> entries_;
};
} // namespace server_visual_consumption
