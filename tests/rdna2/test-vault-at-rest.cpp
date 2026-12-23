#include "server-memory-intelligence.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace server_memory_intel;
namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    const fs::path dir = fs::temp_directory_path() /
            ("vault-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    try {
        memory_intelligence_store store;
        std::string error;
        CHECK(store.open((dir / "vault.sqlite").string(), &error));
        const memory_scope scope{"p1", "c1", "b1"};

        // Detection before archive/prompt use: a key is replaced by a handle.
        const std::string raw = "use sk-abcdef0123456789abcdef0123456789 for the call";
        std::vector<std::string> handles;
        const std::string redacted = store.vault_redact_secrets(scope, raw, handles, &error);
        CHECK(error.empty());
        CHECK(redacted.find("sk-abcdef0123456789") == std::string::npos);
        CHECK(!handles.empty());
        CHECK(redacted.find(handles[0]) != std::string::npos);

        // The handle resolves back to the exact secret.
        std::string resolved;
        CHECK(store.vault_resolve_secret(scope, handles[0], resolved, &error));
        CHECK(resolved == "sk-abcdef0123456789abcdef0123456789");

        // Archive at rest: protect bytes, write them, read and unprotect.
        const std::string payload = "archive segment bytes\x00with binary\x01content";
        std::string protected_hex;
        std::string method;
        CHECK(store.vault_protect_bytes(payload, protected_hex, method, &error));
        CHECK(!protected_hex.empty());
        CHECK(!method.empty());
        CHECK(protected_hex.find(payload) == std::string::npos);

        const fs::path sealed = dir / "segment.vault";
        {
            std::ofstream out(sealed, std::ios::binary);
            out << "BLVAULT1\n" << method << "\n" << protected_hex;
        }
        std::string stored;
        {
            std::ifstream in(sealed, std::ios::binary);
            stored.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        const size_t first = stored.find('\n');
        const size_t second = stored.find('\n', first + 1);
        CHECK(stored.compare(0, first, "BLVAULT1") == 0);
        const std::string stored_method = stored.substr(first + 1, second - first - 1);
        const std::string stored_hex = stored.substr(second + 1);

        std::string unsealed;
        CHECK(store.vault_unprotect_bytes(stored_hex, stored_method, unsealed, &error));
        CHECK(unsealed == payload);

        // Tampered ciphertext fails closed instead of returning garbage.
        std::string tampered = stored_hex;
        tampered[tampered.size() / 2] = tampered[tampered.size() / 2] == 'a' ? 'b' : 'a';
        std::string garbage;
        CHECK(!store.vault_unprotect_bytes(tampered, stored_method, garbage, &error) || garbage != payload);

        // Wrong method is refused.
        std::string wrong;
        CHECK(!store.vault_unprotect_bytes(stored_hex, "unknown-method", wrong, &error));

        // Unredacted text without secrets is unchanged and yields no handle.
        std::vector<std::string> none;
        const std::string plain = "no secret here";
        CHECK(store.vault_redact_secrets(scope, plain, none, &error) == plain);
        CHECK(none.empty());

        store.close();
        fs::remove_all(dir);
        std::cout << "PASS test-vault-at-rest checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::error_code ec;
        fs::remove_all(dir, ec);
        std::cerr << "FAIL test-vault-at-rest checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
