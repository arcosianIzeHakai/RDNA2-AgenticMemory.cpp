#pragma once

// 1170 - capability packs.
//
// A pack bundles skills, tools, grammars and adapters under one signed,
// versioned manifest. Installation verifies the HMAC-SHA256 signature over the
// canonical manifest body, then every file's path and SHA-256 before anything
// becomes visible. Activation is a pointer; rollback restores the previously
// active version. Unsigned manifests are refused.
//
// Honest limit: the signature is symmetric (HMAC-SHA256 with an operator-held
// trust key) because the tree has no asymmetric signature primitive. Anyone who
// can read the key can sign a pack; the manifest protects integrity, not
// authorship against a key holder.

#include "nlohmann/json.hpp"

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace server_capability_pack {

struct pack_file {
    std::string path;   // relative, forward slashes
    std::string kind;   // skill | tool | grammar | adapter
    std::string sha256; // lowercase hex of the exact file bytes
    uint64_t    bytes = 0;
};

struct manifest {
    std::string              name;
    std::string              version; // MAJOR.MINOR.PATCH
    std::string              created_at;
    std::vector<pack_file>   files;
    std::string              signature; // hex HMAC-SHA256 over canonical_body()

    // Canonical unsigned payload: fixed key order, files sorted by path.
    std::string canonical_body() const;
    nlohmann::json to_json() const;
    static bool from_json(const nlohmann::json & j, manifest & out, std::string * error = nullptr);
};

// True when `version` is a plain MAJOR.MINOR.PATCH string.
bool parse_version(const std::string & version, int & major, int & minor, int & patch);
bool version_less(const std::string & a, const std::string & b);

// HMAC-SHA256 over the canonical body. The empty key refuses.
bool sign_manifest(manifest & m, const std::string & trust_key);
bool verify_manifest(const manifest & m, const std::string & trust_key, std::string * error = nullptr);

struct install_result {
    bool        ok = false;
    std::string error;
    std::string name;
    std::string version;
};

class store {
public:
    // packs_root receives one directory per pack name; trust_key is the
    // operator-held HMAC key. An empty key refuses every install.
    store(std::string packs_root, std::string trust_key);

    // Verifies and installs a staged directory. The manifest must be signed,
    // every declared file must exist inside `staged_dir` with the declared
    // hash and size, and no undeclared file may be present. Installing the
    // same version again is refused; a lower version is refused unless it is
    // a rollback target.
    install_result install(const std::string & staged_dir, const manifest & m);

    bool activate(const std::string & name, const std::string & version, std::string * error = nullptr);
    bool rollback(const std::string & name, std::string * error = nullptr);
    std::string active_version(const std::string & name) const;
    std::vector<std::string> installed_versions(const std::string & name) const;
    std::vector<std::string> history(const std::string & name) const;

    // Executor bounds from the capability_packs feature config. install()
    // refuses a pack that exceeds them.
    void set_limits(size_t max_files, uint64_t max_bytes);

    // Files of the active version as {relative path, absolute path}, sorted.
    // Empty when no version is active. The runtime's activation consumer uses
    // this to expose bundled skills; it never trusts a request-supplied path.
    std::vector<std::pair<std::string, std::string>> active_files(const std::string & name) const;

    nlohmann::json status() const;

private:
    std::string dir_for(const std::string & name, const std::string & version) const;
    std::string active_pointer(const std::string & name) const;
    std::string history_pointer(const std::string & name) const;

    mutable std::mutex mu_;
    std::string packs_root_;
    std::string trust_key_;
    size_t   max_files_ = 4096;
    uint64_t max_bytes_ = 256ull * 1024 * 1024;
};

} // namespace server_capability_pack
