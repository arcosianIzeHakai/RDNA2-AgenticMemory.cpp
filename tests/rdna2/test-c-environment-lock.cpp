#include "environment-lock.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
    throw std::runtime_error("check failed"); } } while (0)

static bool contains(const std::vector<std::string> & values, const std::string & value) {
    for (const auto & item : values) {
        if (item == value) {
            return true;
        }
    }
    return false;
}

static bool is_hex64(const std::string & value) {
    if (value.size() != 64) {
        return false;
    }
    for (const char c : value) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

static common_environment_manifest base_manifest() {
    common_environment_manifest manifest;
    manifest.model         = "model:sha256:1111";
    manifest.chat_template = "template:sha256:2222";
    manifest.tool_manifest = "tools:sha256:3333";
    manifest.adapters      = {"adapter:sha256:4444", "adapter:sha256:5555"};
    manifest.runtime       = "runtime:build:6666";
    manifest.extras        = {{"media_cache", "media:7"}, {"hardware", "gfx1030"}};
    return manifest;
}

int main() {
    try {
        const common_environment_manifest base = base_manifest();
        const std::string key = common_environment_lock_key(base);

        CHECK(is_hex64(key));
        CHECK(common_environment_lock_key(base) == key);

        // extras are ordered by name, insertion order is irrelevant
        {
            auto a = base;
            a.extras.clear();
            a.extras["media_cache"] = "media:7";
            a.extras["hardware"]    = "gfx1030";
            auto b = base;
            b.extras.clear();
            b.extras["hardware"]    = "gfx1030";
            b.extras["media_cache"] = "media:7";
            CHECK(common_environment_lock_key(a) == common_environment_lock_key(b));
        }

        // every component participates
        {
            auto changed = base;
            changed.model = "model:sha256:9999";
            CHECK(common_environment_lock_key(changed) != key);
        }
        {
            auto changed = base;
            changed.chat_template = "template:sha256:9999";
            CHECK(common_environment_lock_key(changed) != key);
        }
        {
            auto changed = base;
            changed.tool_manifest = "tools:sha256:9999";
            CHECK(common_environment_lock_key(changed) != key);
        }
        {
            auto changed = base;
            changed.runtime = "runtime:build:9999";
            CHECK(common_environment_lock_key(changed) != key);
        }
        {
            auto changed = base;
            changed.extras["media_cache"] = "media:8";
            CHECK(common_environment_lock_key(changed) != key);
        }
        {
            auto changed = base;
            changed.adapters.pop_back();
            CHECK(common_environment_lock_key(changed) != key);
        }

        // adapter order matters, and "none" differs from "one empty"
        {
            auto a = base;
            a.adapters = {"x", "y"};
            auto b = base;
            b.adapters = {"y", "x"};
            CHECK(common_environment_lock_key(a) != common_environment_lock_key(b));

            common_environment_manifest none = base;
            none.adapters.clear();
            common_environment_manifest empty = base;
            empty.adapters = {""};
            CHECK(common_environment_lock_key(none) != common_environment_lock_key(empty));
        }

        // explicit lengths: moving bytes between adjacent components differs
        {
            auto a = base;
            a.adapters = {"ab", "c"};
            auto b = base;
            b.adapters = {"a", "bc"};
            CHECK(common_environment_lock_key(a) != common_environment_lock_key(b));
        }

        // an adapter-bearing manifest round-trips through the lock serialization
        {
            common_environment_manifest with_adapters = base;
            with_adapters.adapters = {"D:/models/head.gguf@1", "D:/models/tone.gguf@0.25"};
            const common_environment_lock round{with_adapters, common_environment_lock_key(with_adapters)};
            CHECK(round.valid());
            const auto parsed = common_environment_lock::from_json(round.to_json());
            CHECK(parsed.manifest.adapters == with_adapters.adapters);
            CHECK(parsed.key == round.key);
            CHECK(parsed.compatible_with(round));
        }

        // a foreign-format adapters value (object instead of the array) is
        // rejected, never accepted
        {
            const common_environment_lock good{base, common_environment_lock_key(base)};
            auto foreign = good.to_json();
            foreign["components"]["adapters"] = common_json::object();
            bool threw = false;
            try {
                (void) common_environment_lock::from_json(foreign);
            } catch (const common_json_error &) {
                threw = true;
            }
            CHECK(threw);
        }

        // an adapter set or scale change makes a snapshot's environment lock
        // incompatible: the restore is a miss, never a wrong reuse
        {
            common_environment_manifest a = base;
            a.adapters = {"D:/models/head.gguf@1"};
            const common_environment_lock snap{a, common_environment_lock_key(a)};
            common_environment_manifest b = a;
            b.adapters = {"D:/models/head.gguf@0.5"};
            const common_environment_lock now{b, common_environment_lock_key(b)};
            CHECK(snap.valid());
            CHECK(now.valid());
            CHECK(!now.compatible_with(snap));
            const auto diff = common_environment_lock_compare(a, b);
            CHECK(!diff.compatible);
            CHECK(contains(diff.changed, "adapters"));
        }

        // lock validity and snapshot compatibility
        common_environment_lock lock{base, key};
        CHECK(lock.valid());
        CHECK(lock.compatible_with(lock));

        auto stale = lock;
        stale.manifest.model = "model:sha256:9999";
        stale.key = common_environment_lock_key(stale.manifest);
        CHECK(stale.valid());
        CHECK(!lock.compatible_with(stale));

        // a lock with a stale key is invalid, never compatible
        auto forged = lock;
        forged.key = std::string(64, '0');
        CHECK(!forged.valid());
        CHECK(!forged.compatible_with(lock));

        // JSON round trip
        {
            const auto parsed = common_environment_lock::from_json(lock.to_json());
            CHECK(parsed.key == lock.key);
            CHECK(parsed.manifest.model == base.model);
            CHECK(parsed.manifest.chat_template == base.chat_template);
            CHECK(parsed.manifest.tool_manifest == base.tool_manifest);
            CHECK(parsed.manifest.runtime == base.runtime);
            CHECK(parsed.manifest.adapters == base.adapters);
            CHECK(parsed.manifest.extras == base.extras);
            CHECK(parsed.valid());
        }

        // tampering with the key is rejected on parse
        {
            auto tampered = lock.to_json();
            tampered["key"] = std::string(64, 'a');
            bool threw = false;
            try {
                common_environment_lock::from_json(tampered);
            } catch (const common_json_error &) {
                threw = true;
            }
            CHECK(threw);
        }

        // unknown fields and bad schema are rejected
        {
            auto unknown = lock.to_json();
            unknown["future"] = 1;
            bool threw = false;
            try {
                common_environment_lock::from_json(unknown);
            } catch (const common_json_error &) {
                threw = true;
            }
            CHECK(threw);
        }
        {
            auto bad_schema = lock.to_json();
            bad_schema["schema"] = 99;
            bool threw = false;
            try {
                common_environment_lock::from_json(bad_schema);
            } catch (const common_json_error &) {
                threw = true;
            }
            CHECK(threw);
        }

        // mismatch diagnostics name the changed component
        {
            auto actual = base;
            actual.model = "model:sha256:9999";
            actual.extras.erase("hardware");
            actual.extras["media_cache"] = "media:8";
            actual.extras["new"] = "x";
            const auto diff = common_environment_lock_compare(base, actual);
            CHECK(!diff.compatible);
            CHECK(contains(diff.changed, "model"));
            CHECK(contains(diff.changed, "extra:media_cache"));
            CHECK(contains(diff.only_expected, "extra:hardware"));
            CHECK(contains(diff.only_actual, "extra:new"));
            CHECK(!contains(diff.changed, "runtime"));
        }

        {
            const auto diff = common_environment_lock_compare(base, base);
            CHECK(diff.compatible);
            CHECK(diff.changed.empty());
            CHECK(diff.only_expected.empty());
            CHECK(diff.only_actual.empty());
        }

        // Component identities are deterministic and domain-separated.
        CHECK(is_hex64(common_environment_identity("model", "abc")));
        CHECK(common_environment_identity("model", "abc") == common_environment_identity("model", "abc"));
        CHECK(common_environment_identity("model", "abc") != common_environment_identity("template", "abc"));
        CHECK(common_environment_identity("model", "abc") != common_environment_identity("model", "abd"));

        // Stable across runs and builds: a fixed manifest has a fixed key.
        CHECK(key == "8ec0322180648b7701204a088e44ae266566174bfd83a917a54fbfba13725096");

        std::printf("environment lock checks=%u key=%s\n", checks, key.c_str());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "environment lock test: %s\n", e.what());
        return 1;
    }
}
