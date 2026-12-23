// 1170 capability packs: signed, versioned manifests with rollback.
#include "server-capability-pack.h"
#include "hash/hash.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static void write_file(const fs::path & p, const std::string & data) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

static std::string sha(const std::string & s) { return hash_sha256_hex(s.data(), s.size()); }

int main() {
    try {
        const fs::path root = fs::temp_directory_path() /
                ("rdna2-cap-pack-" + std::to_string(
                        std::chrono::steady_clock::now().time_since_epoch().count()));
        const fs::path staged = root / "staged-v1";
        const fs::path packs = root / "packs";
        const std::string key = "operator-trust-key-1";

        write_file(staged / "skills" / "demo" / "SKILL.md", "# demo skill\n");
        write_file(staged / "grammars" / "demo.gbnf", "root ::= \"a\"\n");

        server_capability_pack::manifest m;
        m.name = "demo-pack";
        m.version = "1.0.0";
        m.created_at = "2026-12-16T00:00:00Z";
        auto add = [&](const char * path, const char * kind) {
            std::string bytes;
            std::ifstream in(staged / path, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            m.files.push_back({path, kind, sha(bytes), bytes.size()});
        };
        add("skills/demo/SKILL.md", "skill");
        add("grammars/demo.gbnf", "grammar");

        // Unsigned manifests are refused, at verification and at install.
        server_capability_pack::store store(packs.string(), key);
        std::string error;
        CHECK(!server_capability_pack::verify_manifest(m, key, &error));
        CHECK(error.find("unsigned") != std::string::npos);
        auto r = store.install(staged.string(), m);
        CHECK(!r.ok && r.error.find("unsigned") != std::string::npos);

        // A wrong key does not verify.
        server_capability_pack::manifest wrong = m;
        CHECK(server_capability_pack::sign_manifest(wrong, "other-key"));
        r = store.install(staged.string(), wrong);
        CHECK(!r.ok && r.error.find("signature") != std::string::npos);

        // Signed manifest installs and activates.
        CHECK(server_capability_pack::sign_manifest(m, key));
        CHECK(server_capability_pack::verify_manifest(m, key, &error));
        r = store.install(staged.string(), m);
        CHECK(r.ok);
        CHECK(store.active_version("demo-pack").empty());
        CHECK(store.activate("demo-pack", "1.0.0", &error));
        CHECK(store.active_version("demo-pack") == "1.0.0");
        CHECK(store.installed_versions("demo-pack").size() == 1);

        // Reinstalling the same version is refused.
        r = store.install(staged.string(), m);
        CHECK(!r.ok && r.error.find("already installed") != std::string::npos);

        // Tampered bytes are refused even with a valid signature.
        const fs::path staged_tampered = root / "staged-tampered";
        fs::copy(staged, staged_tampered, fs::copy_options::recursive);
        write_file(staged_tampered / "grammars" / "demo.gbnf", "root ::= \"b\"\n");
        server_capability_pack::manifest tampered = m;
        tampered.version = "1.0.1";
        CHECK(server_capability_pack::sign_manifest(tampered, key));
        r = store.install(staged_tampered.string(), tampered);
        CHECK(!r.ok && r.error.find("hash") != std::string::npos);

        // An undeclared file in the staged tree is refused.
        const fs::path staged_extra = root / "staged-extra";
        fs::copy(staged, staged_extra, fs::copy_options::recursive);
        write_file(staged_extra / "tool.exe", "MZ");
        server_capability_pack::manifest extra = m;
        extra.version = "1.0.2";
        CHECK(server_capability_pack::sign_manifest(extra, key));
        r = store.install(staged_extra.string(), extra);
        CHECK(!r.ok && r.error.find("undeclared") != std::string::npos);

        // A declared path that escapes the pack root is refused.
        server_capability_pack::manifest escape = m;
        escape.version = "1.0.3";
        escape.files.push_back({"../outside.txt", "tool", sha("x"), 1});
        CHECK(server_capability_pack::sign_manifest(escape, key));
        r = store.install(staged.string(), escape);
        CHECK(!r.ok && r.error.find("escapes") != std::string::npos);

        // v2 installs and activates; rollback restores v1.
        const fs::path staged2 = root / "staged-v2";
        fs::copy(staged, staged2, fs::copy_options::recursive);
        write_file(staged2 / "skills" / "demo" / "SKILL.md", "# demo skill v2\n");
        server_capability_pack::manifest m2 = m;
        m2.version = "2.0.0";
        m2.files.clear();
        for (const char * path : {"skills/demo/SKILL.md", "grammars/demo.gbnf"}) {
            std::string bytes;
            std::ifstream in(staged2 / path, std::ios::binary);
            bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
            m2.files.push_back({path, path == std::string("grammars/demo.gbnf") ? "grammar" : "skill", sha(bytes), bytes.size()});
        }
        CHECK(server_capability_pack::sign_manifest(m2, key));
        r = store.install(staged2.string(), m2);
        CHECK(r.ok);
        CHECK(store.activate("demo-pack", "2.0.0", &error));
        CHECK(store.active_version("demo-pack") == "2.0.0");

        // A downgrade install is refused: rollback is the only way back.
        r = store.install(staged.string(), m);
        CHECK(!r.ok);

        CHECK(store.rollback("demo-pack", &error));
        CHECK(store.active_version("demo-pack") == "1.0.0");
        CHECK(store.history("demo-pack").empty());
        CHECK(!store.rollback("demo-pack", &error));

        // The status view is derived from the installed state.
        const auto status = store.status();
        CHECK(status.at("trust_key_configured").get<bool>());
        CHECK(status.at("packs").size() == 1);
        CHECK(status.at("packs").at(0).at("active") == "1.0.0");
        CHECK(status.at("packs").at(0).at("installed").size() == 2);

        // Active-file view (the activation consumer's input): the active
        // version's declared files with absolute paths, manifest excluded.
        const auto active_files = store.active_files("demo-pack");
        CHECK(active_files.size() == 2);
        for (const auto & f : active_files) {
            CHECK(f.first.find("manifest.json") == std::string::npos);
            CHECK(fs::exists(f.second));
        }

        // Executor bounds from the feature config are enforced at install.
        store.set_limits(1, 1024);
        server_capability_pack::manifest m3 = m2;
        m3.version = "3.0.0";
        CHECK(server_capability_pack::sign_manifest(m3, key));
        r = store.install(staged2.string(), m3);
        CHECK(!r.ok && r.error.find("file limit") != std::string::npos);
        store.set_limits(4096, 8);
        r = store.install(staged2.string(), m3);
        CHECK(!r.ok && r.error.find("byte limit") != std::string::npos);
        store.set_limits(4096, 268435456);

        // A store without a trust key refuses everything.
        server_capability_pack::store untrusted(packs.string(), "");
        r = untrusted.install(staged.string(), m);
        CHECK(!r.ok && r.error.find("trust key") != std::string::npos);

        fs::remove_all(root);
        std::cout << "capability-pack OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
