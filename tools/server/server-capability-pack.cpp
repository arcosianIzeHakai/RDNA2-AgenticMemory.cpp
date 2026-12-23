#include "server-capability-pack.h"

#include "hash/hash.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace server_capability_pack {
namespace fs = std::filesystem;

namespace {

std::string hex_encode(const uint8_t * data, size_t len) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out.push_back(digits[data[i] >> 4]);
        out.push_back(digits[data[i] & 0x0f]);
    }
    return out;
}

std::string sha256_hex(const std::string & data) {
    return hash_sha256_hex(data.data(), data.size());
}

std::string hmac_sha256_hex(const std::string & key_in, const std::string & message) {
    constexpr size_t block = 64;
    std::string key = key_in;
    if (key.size() > block) {
        const auto digest = hash_sha256(key.data(), key.size());
        key.assign(reinterpret_cast<const char *>(digest.data()), digest.size());
    }
    key.resize(block, '\0');
    std::string inner(block, '\0');
    std::string outer(block, '\0');
    for (size_t i = 0; i < block; ++i) {
        inner[i] = static_cast<char>(static_cast<uint8_t>(key[i]) ^ 0x36);
        outer[i] = static_cast<char>(static_cast<uint8_t>(key[i]) ^ 0x5c);
    }
    const auto inner_digest = hash_sha256((inner + message).data(), inner.size() + message.size());
    const std::string inner_raw(reinterpret_cast<const char *>(inner_digest.data()), inner_digest.size());
    const auto outer_digest = hash_sha256((outer + inner_raw).data(), outer.size() + inner_raw.size());
    return hex_encode(outer_digest.data(), outer_digest.size());
}

bool read_all(const fs::path & p, std::string & out) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool write_all(const fs::path & p, const std::string & data) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

bool valid_name(const std::string & name) {
    if (name.empty() || name.size() > 128 || name == "." || name == "..") return false;
    for (char c : name) {
        const bool ok = std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.';
        if (!ok) return false;
    }
    return true;
}

// Rejects absolute paths, drive letters, backslashes and any component that
// walks upwards. The returned form uses forward slashes.
bool normalize_relative(const std::string & in, std::string & out) {
    if (in.empty()) return false;
    std::string path = in;
    std::replace(path.begin(), path.end(), '\\', '/');
    if (path.front() == '/' || (path.size() > 1 && path[1] == ':')) return false;
    std::vector<std::string> parts;
    std::stringstream ss(path);
    std::string part;
    while (std::getline(ss, part, '/')) {
        if (part.empty() || part == ".") continue;
        if (part == "..") return false;
        parts.push_back(part);
    }
    if (parts.empty()) return false;
    out.clear();
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out.push_back('/');
        out += parts[i];
    }
    return true;
}

bool parse_version_impl(const std::string & version, int & major, int & minor, int & patch) {
    major = minor = patch = 0;
    int * fields[3] = {&major, &minor, &patch};
    size_t start = 0;
    for (int i = 0; i < 3; ++i) {
        const size_t dot = i < 2 ? version.find('.', start) : version.size();
        if (dot == std::string::npos || dot == start) return false;
        const std::string part = version.substr(start, dot - start);
        if (part.size() > 9) return false;
        for (char c : part) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        }
        *fields[i] = std::stoi(part);
        start = dot + 1;
    }
    return true;
}

} // namespace

bool parse_version(const std::string & version, int & major, int & minor, int & patch) {
    return parse_version_impl(version, major, minor, patch);
}

bool version_less(const std::string & a, const std::string & b) {
    int amaj = 0, amin = 0, apat = 0, bmaj = 0, bmin = 0, bpat = 0;
    if (!parse_version_impl(a, amaj, amin, apat) || !parse_version_impl(b, bmaj, bmin, bpat)) {
        return a < b;
    }
    if (amaj != bmaj) return amaj < bmaj;
    if (amin != bmin) return amin < bmin;
    return apat < bpat;
}

std::string manifest::canonical_body() const {
    std::vector<pack_file> sorted = files;
    std::sort(sorted.begin(), sorted.end(), [](const pack_file & a, const pack_file & b) {
        return a.path < b.path;
    });
    nlohmann::json file_list = nlohmann::json::array();
    for (const auto & f : sorted) {
        file_list.push_back({{"path", f.path}, {"kind", f.kind}, {"sha256", f.sha256}, {"bytes", f.bytes}});
    }
    const nlohmann::json body = {
        {"schema", "rdna2.capability_pack.v1"},
        {"name", name},
        {"version", version},
        {"created_at", created_at},
        {"files", file_list},
    };
    return body.dump();
}

nlohmann::json manifest::to_json() const {
    nlohmann::json j = nlohmann::json::parse(canonical_body());
    j["signature"] = signature;
    return j;
}

bool manifest::from_json(const nlohmann::json & j, manifest & out, std::string * error) {
    if (!j.is_object()) {
        if (error) *error = "manifest must be an object";
        return false;
    }
    out.name = j.value("name", std::string());
    out.version = j.value("version", std::string());
    out.created_at = j.value("created_at", std::string());
    out.signature = j.value("signature", std::string());
    out.files.clear();
    if (j.contains("files")) {
        if (!j.at("files").is_array()) {
            if (error) *error = "manifest files must be an array";
            return false;
        }
        for (const auto & f : j.at("files")) {
            if (!f.is_object()) {
                if (error) *error = "manifest file entries must be objects";
                return false;
            }
            pack_file file;
            file.path = f.value("path", std::string());
            file.kind = f.value("kind", std::string());
            file.sha256 = f.value("sha256", std::string());
            file.bytes = f.value("bytes", uint64_t(0));
            out.files.push_back(std::move(file));
        }
    }
    return true;
}

bool sign_manifest(manifest & m, const std::string & trust_key) {
    if (trust_key.empty()) return false;
    m.signature = hmac_sha256_hex(trust_key, m.canonical_body());
    return true;
}

bool verify_manifest(const manifest & m, const std::string & trust_key, std::string * error) {
    if (m.signature.empty()) {
        if (error) *error = "unsigned capability pack refused";
        return false;
    }
    if (trust_key.empty()) {
        if (error) *error = "no capability pack trust key configured";
        return false;
    }
    const std::string expected = hmac_sha256_hex(trust_key, m.canonical_body());
    if (expected != m.signature) {
        if (error) *error = "capability pack signature does not verify";
        return false;
    }
    return true;
}

store::store(std::string packs_root, std::string trust_key)
    : packs_root_(std::move(packs_root)), trust_key_(std::move(trust_key)) {}

std::string store::dir_for(const std::string & name, const std::string & version) const {
    return (fs::path(packs_root_) / name / version).string();
}

std::string store::active_pointer(const std::string & name) const {
    return (fs::path(packs_root_) / name / "active").string();
}

std::string store::history_pointer(const std::string & name) const {
    return (fs::path(packs_root_) / name / "history").string();
}

install_result store::install(const std::string & staged_dir, const manifest & m) {
    install_result res;
    res.name = m.name;
    res.version = m.version;
    std::lock_guard<std::mutex> lock(mu_);

    if (!valid_name(m.name)) {
        res.error = "invalid pack name";
        return res;
    }
    int major = 0, minor = 0, patch = 0;
    if (!parse_version(m.version, major, minor, patch)) {
        res.error = "invalid pack version (expected MAJOR.MINOR.PATCH)";
        return res;
    }
    std::string verify_error;
    if (!verify_manifest(m, trust_key_, &verify_error)) {
        res.error = verify_error;
        return res;
    }

    std::error_code ec;
    const fs::path staged(staged_dir);
    if (!fs::is_directory(staged, ec)) {
        res.error = "staged directory not found";
        return res;
    }

    // Declared files: normalized unique paths with a real hash.
    std::map<std::string, pack_file> declared;
    for (const auto & f : m.files) {
        std::string norm;
        if (!normalize_relative(f.path, norm)) {
            res.error = "declared path escapes the pack root: " + f.path;
            return res;
        }
        if (norm != f.path) {
            res.error = "declared path is not normalized: " + f.path;
            return res;
        }
        if (f.sha256.size() != 64 || f.kind.empty()) {
            res.error = "declared file is missing its kind or sha256: " + f.path;
            return res;
        }
        if (declared.count(norm)) {
            res.error = "duplicate declared path: " + f.path;
            return res;
        }
        declared[norm] = f;
    }
    if (declared.empty()) {
        res.error = "a capability pack must declare at least one file";
        return res;
    }
    if (declared.size() > max_files_) {
        res.error = "capability pack exceeds the file limit (" + std::to_string(max_files_) + ")";
        return res;
    }
    {
        uint64_t total = 0;
        for (const auto & kv : declared) total += kv.second.bytes;
        if (total > max_bytes_) {
            res.error = "capability pack exceeds the byte limit (" + std::to_string(max_bytes_) + ")";
            return res;
        }
    }

    // Every real file must be declared and every declared file must match.
    std::map<std::string, bool> seen;
    for (const auto & ent : fs::recursive_directory_iterator(staged, ec)) {
        if (ec) {
            res.error = "staged directory cannot be read";
            return res;
        }
        if (!ent.is_regular_file()) continue;
        const fs::path rel = fs::relative(ent.path(), staged, ec);
        std::string norm;
        if (!normalize_relative(rel.generic_string(), norm) || !declared.count(norm)) {
            res.error = "undeclared file in pack: " + rel.generic_string();
            return res;
        }
        std::string bytes;
        if (!read_all(ent.path(), bytes)) {
            res.error = "declared file cannot be read: " + norm;
            return res;
        }
        if (bytes.size() != declared[norm].bytes || sha256_hex(bytes) != declared[norm].sha256) {
            res.error = "file does not match its manifest hash: " + norm;
            return res;
        }
        seen[norm] = true;
    }
    for (const auto & kv : declared) {
        if (!seen.count(kv.first)) {
            res.error = "declared file is missing from the pack: " + kv.first;
            return res;
        }
    }

    const fs::path target = dir_for(m.name, m.version);
    if (fs::exists(target, ec)) {
        res.error = "pack version already installed: " + m.name + " " + m.version;
        return res;
    }
    const std::string active = active_version(m.name);
    if (!active.empty() && version_less(m.version, active)) {
        res.error = "downgrade refused: use rollback to restore " + active;
        return res;
    }

    const fs::path staging = fs::path(packs_root_) / m.name /
            (".staging-" + m.version + "-" + std::to_string(
                    std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(staging, ec);
    if (ec) {
        res.error = "cannot create pack staging directory";
        return res;
    }
    for (const auto & kv : declared) {
        const fs::path src = staged / fs::path(kv.first);
        const fs::path dst = staging / fs::path(kv.first);
        fs::create_directories(dst.parent_path(), ec);
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            fs::remove_all(staging, ec);
            res.error = "cannot copy pack file: " + kv.first;
            return res;
        }
    }
    if (!write_all(staging / "manifest.json", m.to_json().dump(2) + "\n")) {
        fs::remove_all(staging, ec);
        res.error = "cannot write pack manifest";
        return res;
    }
    fs::rename(staging, target, ec);
    if (ec) {
        fs::remove_all(staging, ec);
        res.error = "cannot publish pack version";
        return res;
    }
    res.ok = true;
    return res;
}

bool store::activate(const std::string & name, const std::string & version, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!valid_name(name)) {
        if (error) *error = "invalid pack name";
        return false;
    }
    std::error_code ec;
    if (!fs::is_directory(dir_for(name, version), ec)) {
        if (error) *error = "pack version is not installed: " + name + " " + version;
        return false;
    }
    const std::string current = active_version(name);
    if (current == version) return true;
    if (!current.empty()) {
        // Bounded history: most recent activation at the end of the file.
        std::vector<std::string> lines;
        std::string raw;
        if (read_all(history_pointer(name), raw)) {
            std::stringstream ss(raw);
            std::string line;
            while (std::getline(ss, line)) {
                if (!line.empty()) lines.push_back(line);
            }
        }
        lines.push_back(current);
        if (lines.size() > 32) lines.erase(lines.begin(), lines.end() - 32);
        std::string out;
        for (const auto & l : lines) out += l + "\n";
        if (!write_all(history_pointer(name), out)) {
            if (error) *error = "cannot write pack history";
            return false;
        }
    }
    const fs::path pointer = active_pointer(name);
    const fs::path tmp = pointer.string() + ".tmp";
    if (!write_all(tmp, version + "\n")) {
        if (error) *error = "cannot write pack pointer";
        return false;
    }
    fs::rename(tmp, pointer, ec);
    if (ec) {
        if (error) *error = "cannot publish pack pointer";
        return false;
    }
    return true;
}

bool store::rollback(const std::string & name, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!valid_name(name)) {
        if (error) *error = "invalid pack name";
        return false;
    }
    std::vector<std::string> lines;
    std::string raw;
    if (!read_all(history_pointer(name), raw) || raw.empty()) {
        if (error) *error = "no previous pack version to roll back to";
        return false;
    }
    std::stringstream ss(raw);
    std::string line;
    while (std::getline(ss, line)) {
        if (!line.empty()) lines.push_back(line);
    }
    if (lines.empty()) {
        if (error) *error = "no previous pack version to roll back to";
        return false;
    }
    const std::string previous = lines.back();
    lines.pop_back();
    std::error_code ec;
    if (!fs::is_directory(dir_for(name, previous), ec)) {
        if (error) *error = "rollback target is no longer installed: " + previous;
        return false;
    }
    std::string out;
    for (const auto & l : lines) out += l + "\n";
    if (!write_all(history_pointer(name), out)) {
        if (error) *error = "cannot write pack history";
        return false;
    }
    if (!write_all(active_pointer(name), previous + "\n")) {
        if (error) *error = "cannot write pack pointer";
        return false;
    }
    return true;
}

std::string store::active_version(const std::string & name) const {
    std::string raw;
    if (!read_all(active_pointer(name), raw)) return {};
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) raw.pop_back();
    return raw;
}

void store::set_limits(size_t max_files, uint64_t max_bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    max_files_ = std::max<size_t>(1, max_files);
    max_bytes_ = std::max<uint64_t>(1, max_bytes);
}

std::vector<std::pair<std::string, std::string>> store::active_files(const std::string & name) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::pair<std::string, std::string>> out;
    if (!valid_name(name)) return out;
    const std::string version = active_version(name);
    if (version.empty()) return out;
    std::error_code ec;
    const fs::path root = dir_for(name, version);
    if (!fs::is_directory(root, ec)) return out;
    for (const auto & ent : fs::recursive_directory_iterator(root, ec)) {
        if (ec || !ent.is_regular_file()) continue;
        const fs::path rel = fs::relative(ent.path(), root, ec);
        if (ec || rel.empty()) continue;
        const std::string rel_str = rel.generic_string();
        if (rel_str == "manifest.json") continue;
        out.push_back({rel_str, ent.path().string()});
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> store::installed_versions(const std::string & name) const {
    std::vector<std::string> out;
    std::error_code ec;
    const fs::path dir = fs::path(packs_root_) / name;
    if (!fs::is_directory(dir, ec)) return out;
    for (const auto & ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_directory()) continue;
        const std::string file = ent.path().filename().string();
        if (!file.empty() && file.front() == '.') continue;
        int a = 0, b = 0, c = 0;
        if (parse_version(file, a, b, c)) out.push_back(file);
    }
    std::sort(out.begin(), out.end(), version_less);
    return out;
}

std::vector<std::string> store::history(const std::string & name) const {
    std::vector<std::string> out;
    std::string raw;
    if (!read_all(history_pointer(name), raw)) return out;
    std::stringstream ss(raw);
    std::string line;
    while (std::getline(ss, line)) {
        if (!line.empty()) out.push_back(line);
    }
    std::reverse(out.begin(), out.end()); // most recent first
    return out;
}

nlohmann::json store::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    nlohmann::json packs = nlohmann::json::array();
    std::error_code ec;
    if (fs::is_directory(packs_root_, ec)) {
        for (const auto & ent : fs::directory_iterator(packs_root_, ec)) {
            if (!ent.is_directory()) continue;
            const std::string name = ent.path().filename().string();
            if (!valid_name(name)) continue;
            nlohmann::json versions = nlohmann::json::array();
            for (const auto & v : installed_versions(name)) versions.push_back(v);
            nlohmann::json hist = nlohmann::json::array();
            for (const auto & h : history(name)) hist.push_back(h);
            packs.push_back({
                {"name", name},
                {"active", active_version(name)},
                {"installed", versions},
                {"history", hist},
            });
        }
    }
    return {
        {"packs_root", packs_root_},
        {"trust_key_configured", !trust_key_.empty()},
        {"packs", packs},
    };
}

} // namespace server_capability_pack
