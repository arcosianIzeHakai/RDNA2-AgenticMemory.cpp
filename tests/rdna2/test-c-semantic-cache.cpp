#include "semantic-cache.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
    throw std::runtime_error("check failed"); } } while (0)

using clock_type = std::chrono::system_clock;
using std::chrono::seconds;

static common_semantic_cache_request knowledge(std::string prompt) {
    common_semantic_cache_request request;
    request.pure_knowledge = true;
    request.deterministic  = true;
    request.prompt         = std::move(prompt);
    return request;
}

static bool close(float a, float b, float epsilon = 1e-5f) {
    return std::fabs(a - b) <= epsilon;
}

int main() {
    try {
        const clock_type::time_point now(seconds(1000));

        // Policy gate: only narrow, deterministic pure-knowledge requests.
        {
            common_semantic_cache cache;
            auto request = knowledge("What is the capital of France?");
            CHECK(cache.should_cache(request));

            request.agent_work = true;        CHECK(!cache.should_cache(request)); request.agent_work = false;
            request.has_tools = true;         CHECK(!cache.should_cache(request)); request.has_tools = false;
            request.has_side_effects = true;  CHECK(!cache.should_cache(request)); request.has_side_effects = false;
            request.requires_freshness = true; CHECK(!cache.should_cache(request)); request.requires_freshness = false;
            request.deterministic = false;    CHECK(!cache.should_cache(request)); request.deterministic = true;
            request.prompt.clear();           CHECK(!cache.should_cache(request)); request.prompt = "x";
            request.pure_knowledge = false;   CHECK(!cache.should_cache(request));
        }

        // Cosine helper.
        {
            CHECK(close(common_semantic_cache::cosine_similarity({1, 0}, {1, 0}), 1.0f));
            CHECK(close(common_semantic_cache::cosine_similarity({1, 0}, {0, 1}), 0.0f));
            CHECK(close(common_semantic_cache::cosine_similarity({1, 2}, {1, 2}), 1.0f));
            CHECK(common_semantic_cache::cosine_similarity({1, 0}, {1, 0, 0}) < 0.0f);
            CHECK(common_semantic_cache::cosine_similarity({0, 0}, {1, 0}) < 0.0f);
            CHECK(common_semantic_cache::cosine_similarity({}, {}) < 0.0f);
            const float nan = std::nanf("");
            CHECK(common_semantic_cache::cosine_similarity({nan, 1}, {1, 1}) < 0.0f);
        }

        // Store, exact lookup, near lookup and below-threshold miss.
        {
            common_semantic_cache_policy policy;
            policy.min_similarity = 0.95f;
            common_semantic_cache cache(policy);
            const auto request = knowledge("What is the capital of France?");
            const std::vector<float> embedding = {0.8f, 0.6f};
            CHECK(cache.store(request, embedding, "Paris", seconds(60), now));

            const auto hit = cache.lookup(embedding, now);
            CHECK(hit.has_value());
            CHECK(hit->response == "Paris");
            CHECK(hit->prompt == request.prompt);
            CHECK(close(hit->similarity, 1.0f));

            // 0.8*0.6 + 0.6*0.8 = 0.96 cosine with the normalized vector
            const auto near = cache.lookup({0.6f, 0.8f}, now);
            CHECK(near.has_value());

            CHECK(!cache.lookup({1.0f, 0.0f}, now).has_value()); // 0.8 similarity
            CHECK(!cache.lookup({1.0f, 0.0f, 0.0f}, now).has_value()); // dimension mismatch
            CHECK(cache.stats().hits == 2);
        }

        // TTL expiry is time-injected.
        {
            common_semantic_cache cache;
            CHECK(cache.store(knowledge("q"), {1, 0}, "a", seconds(10), now));
            CHECK(cache.lookup({1, 0}, now + seconds(9)).has_value());
            CHECK(!cache.lookup({1, 0}, now + seconds(10)).has_value());
            CHECK(cache.stats().expired >= 1);
        }

        // Expiry tags retire entries and poison late stores.
        {
            common_semantic_cache cache;
            auto request = knowledge("q");
            request.expiry_tags = {"model:m1", "date:2026-12-15"};
            CHECK(cache.store(request, {1, 0}, "a", seconds(60), now));
            CHECK(cache.lookup({1, 0}, now).has_value());
            CHECK(!cache.tag_retired("model:m1"));
            cache.retire_tag("model:m1");
            CHECK(cache.tag_retired("model:m1"));
            CHECK(!cache.lookup({1, 0}, now).has_value());
            CHECK(cache.stats().tag_invalidations == 1);

            CHECK(!cache.store(request, {1, 0}, "a", seconds(60), now));
            CHECK(cache.stats().rejected_stores >= 1);

            auto fresh = knowledge("q2");
            fresh.expiry_tags = {"date:2026-12-16"};
            CHECK(cache.store(fresh, {1, 0}, "b", seconds(60), now));
        }

        // LRU eviction is bounded by max_entries.
        {
            common_semantic_cache_policy policy;
            policy.max_entries = 2;
            common_semantic_cache cache(policy);
            CHECK(cache.store(knowledge("a"), {1, 0}, "a", seconds(60), now));
            CHECK(cache.store(knowledge("b"), {0, 1}, "b", seconds(60), now));
            CHECK(cache.lookup({1, 0}, now).has_value()); // a becomes most recent
            CHECK(cache.store(knowledge("c"), {-1, 0}, "c", seconds(60), now));
            CHECK(cache.size() == 2);
            CHECK(cache.stats().evictions == 1);
            CHECK(cache.lookup({0, 1}, now).has_value() == false); // b was evicted
            CHECK(cache.lookup({1, 0}, now).has_value());          // a survived
        }

        // Rejected stores: agent request, oversized response, invalid embedding.
        {
            common_semantic_cache_policy policy;
            policy.max_response_bytes = 4;
            common_semantic_cache cache(policy);

            auto agent = knowledge("q");
            agent.agent_work = true;
            CHECK(!cache.store(agent, {1, 0}, "a", seconds(60), now));
            CHECK(!cache.store(knowledge("q"), {1, 0}, "toolong", seconds(60), now));
            CHECK(!cache.store(knowledge("q"), {}, "a", seconds(60), now));
            CHECK(!cache.store(knowledge("q"), {0, 0}, "a", seconds(60), now));
            const float nan = std::nanf("");
            CHECK(!cache.store(knowledge("q"), {nan, 1}, "a", seconds(60), now));
            CHECK(cache.stats().rejected_stores >= 5);
            CHECK(cache.size() == 0);
        }

        // Identical prompt/scope is replaced, not duplicated.
        {
            common_semantic_cache cache;
            auto request = knowledge("same");
            CHECK(cache.store(request, {1, 0}, "first", seconds(60), now));
            CHECK(cache.store(request, {1, 0}, "second", seconds(60), now));
            CHECK(cache.size() == 1);
            const auto hit = cache.lookup({1, 0}, now);
            CHECK(hit.has_value() && hit->response == "second");
        }

        // clear() drops entries and retired tags.
        {
            common_semantic_cache cache;
            auto request = knowledge("q");
            request.expiry_tags = {"t"};
            CHECK(cache.store(request, {1, 0}, "a", seconds(60), now));
            cache.retire_tag("t");
            cache.clear();
            CHECK(cache.size() == 0);
            CHECK(!cache.tag_retired("t"));
        }

        std::printf("semantic cache checks=%u\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "semantic cache test: %s\n", e.what());
        return 1;
    }
}
