// 1183 PIA first slice: layered identity profile, provider abstraction,
// coherence check and durable serialization. No model, no GPU.
#include "server-identity-profile.h"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace server_identity;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        profile_store store;
        std::string error;
        CHECK(store.set("identity", "name", "rdna2-runtime", &error));
        CHECK(store.set("identity", "schema_version", "1", &error));
        CHECK(store.set("semantic", "owner", "nahsh", &error));
        CHECK(store.set("episodic", "session-1", "wired 1226 subagent slot", &error));
        CHECK(store.set("coherence", "axiom_root", "sha256:abc", &error));
        CHECK(store.get("identity", "name") == "rdna2-runtime");
        CHECK(store.size() == 5);

        // Unknown layers, empty values and duplicates beyond the bound refuse.
        CHECK(!store.set("made-up", "k", "v", &error));
        CHECK(!store.set("semantic", "empty", "", &error));
        CHECK(!store.set("semantic", "", "v", &error));
        CHECK(store.set("semantic", "owner", "nahsh-2", &error)); // upsert
        CHECK(store.get("semantic", "owner") == "nahsh-2");
        CHECK(store.erase("semantic", "owner"));
        CHECK(!store.erase("semantic", "owner"));

        // Coherence: complete here, broken when identity name disappears.
        CHECK(store.check().ok);
        CHECK(store.erase("identity", "name"));
        const auto broken = store.check();
        CHECK(!broken.ok);
        CHECK(!broken.problems.empty());
        CHECK(store.set("identity", "name", "rdna2-runtime", &error));

        // Provider change never touches the identity.
        store.set_provider("local-rocm", "B1-9B");
        const auto before = store.snapshot();
        store.set_provider("remote-cuda", "Qwen3.5-9B");
        CHECK(store.snapshot() == before);
        CHECK(store.provider_id() == "remote-cuda");

        // Durable round-trip preserves layers, entries and provider.
        const std::string bytes = store.serialize();
        profile_store loaded;
        CHECK(loaded.parse(bytes, &error));
        CHECK(loaded.snapshot() == store.snapshot());
        CHECK(loaded.provider_id() == "remote-cuda");
        CHECK(loaded.model_id() == "Qwen3.5-9B");

        // Malformed input is refused and leaves the target untouched.
        profile_store intact;
        CHECK(intact.parse(bytes, &error));
        const auto intact_snapshot = intact.snapshot();
        CHECK(!intact.parse("{not json", &error));
        CHECK(intact.snapshot() == intact_snapshot);
        CHECK(!intact.parse("{\"schema\":\"other\"}", &error));

        std::printf("PASS identity_profile checks=%u entries=%zu no_GPU=true\n", checks, store.size());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL identity_profile checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
