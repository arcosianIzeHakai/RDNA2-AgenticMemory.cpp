#include "server-workspace-timetravel.h"

#include "hash/hash.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace server_workspace_timetravel {
namespace fs = std::filesystem;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string sha256_hex(const std::string & data) {
    return hash_sha256_hex(data.data(), data.size());
}

std::string normalized(std::string path) {
    std::replace(path.begin(), path.end(), '\\', '/');
#if defined(_WIN32)
    std::transform(path.begin(), path.end(), path.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
    return path;
}

bool read_all(const fs::path & path, std::string & out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool write_all(const fs::path & path, const std::string & data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

} // namespace

journal::journal(std::string shadow_root, limits bounds)
    : shadow_root_(std::move(shadow_root)), bounds_(bounds) {}

void journal::set_workspace_root(const std::string & root) {
    std::lock_guard<std::mutex> lock(mu_);
    workspace_root_ = root;
}

void journal::set_limits(const limits & bounds) {
    std::lock_guard<std::mutex> lock(mu_);
    bounds_ = bounds;
}

turn * journal::find_locked(const std::string & id) {
    const auto it = turns_.find(id);
    return it == turns_.end() ? nullptr : &it->second;
}

const turn * journal::find_locked(const std::string & id) const {
    const auto it = turns_.find(id);
    return it == turns_.end() ? nullptr : &it->second;
}

std::string journal::shadow_dir_locked(const std::string & turn_id) const {
    return (fs::path(shadow_root_) / turn_id).string();
}

bool journal::within_workspace_locked(const std::string & path) const {
    if (workspace_root_.empty()) return false;
    std::error_code ec;
    const std::string root = normalized(fs::weakly_canonical(fs::u8path(workspace_root_), ec).u8string());
    if (ec || root.empty()) return false;
    const std::string target = normalized(fs::weakly_canonical(fs::u8path(path), ec).u8string());
    if (ec) return false;
    std::string prefix = root;
    if (!prefix.empty() && prefix.back() != '/') prefix.push_back('/');
    return target == root || target.rfind(prefix, 0) == 0;
}

void journal::evict_locked() {
    if (bounds_.max_turns == 0) return;
    while (order_.size() > bounds_.max_turns) {
        const std::string oldest = order_.front();
        if (oldest == active_) break;
        order_.erase(order_.begin());
        const auto it = turns_.find(oldest);
        if (it == turns_.end()) continue;
        std::error_code ec;
        fs::remove_all(fs::u8path(shadow_dir_locked(oldest)), ec);
        for (const auto & f : it->second.files) {
            if (f.before_bytes <= shadow_bytes_) shadow_bytes_ -= f.before_bytes;
            else shadow_bytes_ = 0;
        }
        turns_.erase(it);
    }
}

std::string journal::begin(const std::string & conversation_id, const std::string & branch_id,
        const std::string & kv_checkpoint_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!active_.empty()) {
        if (error) *error = "a workspace time-travel turn is already open: " + active_;
        return {};
    }
    turn t;
    t.id = "tt-" + std::to_string(++seq_);
    t.conversation_id = conversation_id;
    t.branch_id = branch_id;
    t.kv_checkpoint_id = kv_checkpoint_id;
    t.started_at_ms = now_ms();
    std::error_code ec;
    fs::create_directories(fs::u8path(shadow_dir_locked(t.id)), ec);
    if (ec) {
        if (error) *error = "cannot create the shadow directory";
        return {};
    }
    active_ = t.id;
    order_.push_back(t.id);
    turns_[t.id] = std::move(t);
    evict_locked();
    return active_;
}

bool journal::record(const std::string & turn_id, const std::string & path, std::string * error, bool replace) {
    std::string content;
    uint64_t size = 0;
    bool existed = false;
    {
        std::error_code ec;
        const fs::path file = fs::u8path(path);
        existed = fs::is_regular_file(file, ec);
        if (existed) {
            if (!read_all(file, content)) {
                if (error) *error = "cannot read the pre-image: " + path;
                return false;
            }
            size = content.size();
        }
    }

    std::lock_guard<std::mutex> lock(mu_);
    turn * t = find_locked(turn_id);
    if (!t) {
        if (error) *error = "unknown time-travel turn: " + turn_id;
        return false;
    }
    if (t->committed || t->rewound) {
        if (error) *error = "the turn is already closed";
        return false;
    }
    if (!within_workspace_locked(path)) {
        if (error) *error = "path is outside the workspace root";
        return false;
    }
    std::error_code ec;
    const fs::path canonical = fs::weakly_canonical(fs::u8path(path), ec);
    if (ec) {
        if (error) *error = "path is not resolvable";
        return false;
    }
    const std::string key = canonical.u8string();
    file_record * existing = nullptr;
    for (auto & f : t->files) {
        if (f.path == key) {
            existing = &f;
            break;
        }
    }
    // The automatic observer keeps the first pre-image: a file edited several
    // times in one turn must rewind to its state before the turn.
    if (existing && !replace) return true;
    const uint64_t released = existing && existing->existed ? existing->before_bytes : 0;
    if (bounds_.max_file_bytes > 0 && existed && size > bounds_.max_file_bytes) {
        if (error) *error = "file exceeds the per-file shadow bound";
        return false;
    }
    const uint64_t held = shadow_bytes_ >= released ? shadow_bytes_ - released : 0;
    if (bounds_.max_shadow_bytes > 0 && size > bounds_.max_shadow_bytes - std::min<uint64_t>(held, bounds_.max_shadow_bytes)) {
        if (error) *error = "the turn exceeds the shadow byte budget";
        return false;
    }
    file_record record;
    record.path = key;
    record.existed = existed;
    record.before_bytes = size;
    if (existed) {
        record.before_sha256 = sha256_hex(content);
        const std::string shadow_name = existing
                ? std::to_string(t->files.size()) + "-r" + std::to_string(++shadow_seq_)
                : std::to_string(t->files.size());
        record.shadow_path = (fs::u8path(shadow_dir_locked(turn_id)) / shadow_name).string();
        if (!write_all(fs::u8path(record.shadow_path), content)) {
            if (error) *error = "cannot write the shadow pre-image";
            return false;
        }
        shadow_bytes_ += size;
    }
    if (existing) {
        // The explicit record replaced the boundary snapshot's pre-image; the
        // old shadow copy is released only after the new one is on disk.
        if (existing->existed) {
            shadow_bytes_ -= std::min<uint64_t>(existing->before_bytes, shadow_bytes_);
            std::error_code ec;
            fs::remove(fs::u8path(existing->shadow_path), ec);
        }
        *existing = std::move(record);
    } else {
        t->files.push_back(std::move(record));
    }
    return true;
}

bool journal::record_active(const std::string & path, std::string * error) {
    std::string active;
    {
        std::lock_guard<std::mutex> lock(mu_);
        active = active_;
    }
    if (active.empty()) return true;
    return record(active, path, error);
}

bool journal::commit(const std::string & turn_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    turn * t = find_locked(turn_id);
    if (!t) {
        if (error) *error = "unknown time-travel turn: " + turn_id;
        return false;
    }
    if (t->committed || t->rewound) {
        if (error) *error = "the turn is already closed";
        return false;
    }
    for (auto & f : t->files) {
        std::string content;
        if (fs::is_regular_file(fs::u8path(f.path)) && read_all(fs::u8path(f.path), content)) {
            f.after_sha256 = sha256_hex(content);
        }
    }
    t->committed = true;
    t->committed_at_ms = now_ms();
    if (active_ == turn_id) active_.clear();
    return true;
}

rewind_result journal::rewind(const std::string & turn_id) {
    rewind_result res;
    std::lock_guard<std::mutex> lock(mu_);
    turn * t = find_locked(turn_id);
    if (!t) {
        res.error = "unknown time-travel turn: " + turn_id;
        return res;
    }
    if (t->rewound) {
        res.error = "the turn was already rewound";
        return res;
    }
    res.kv_checkpoint_id = t->kv_checkpoint_id;
    for (const auto & f : t->files) {
        const fs::path target = fs::u8path(f.path);
        if (!f.existed) {
            std::error_code ec;
            if (fs::exists(target, ec)) {
                fs::remove(target, ec);
                if (ec) {
                    res.error = "cannot remove " + f.path;
                    return res;
                }
                ++res.removed;
            }
            continue;
        }
        if (t->committed && !f.after_sha256.empty()) {
            std::string current;
            if (read_all(target, current) && sha256_hex(current) != f.after_sha256) {
                ++res.overwritten_after_turn;
            }
        }
        std::string content;
        if (!read_all(fs::u8path(f.shadow_path), content)) {
            res.error = "shadow pre-image is missing for " + f.path;
            return res;
        }
        // Write through a sibling temp file so a crash cannot leave a half file.
        const fs::path tmp = target.parent_path() /
                (target.filename().u8string() + ".timetravel.tmp");
        if (!write_all(tmp, content)) {
            res.error = "cannot stage the restore for " + f.path;
            return res;
        }
        std::error_code ec;
        fs::rename(tmp, target, ec);
        if (ec) {
            fs::remove(tmp, ec);
            res.error = "cannot restore " + f.path;
            return res;
        }
        ++res.restored;
    }
    t->rewound = true;
    if (active_ == turn_id) active_.clear();
    std::error_code ec;
    fs::remove_all(fs::u8path(shadow_dir_locked(turn_id)), ec);
    for (const auto & f : t->files) {
        if (f.before_bytes <= shadow_bytes_) shadow_bytes_ -= f.before_bytes;
        else shadow_bytes_ = 0;
    }
    res.ok = true;
    return res;
}

bool journal::discard(const std::string & turn_id, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    turn * t = find_locked(turn_id);
    if (!t) {
        if (error) *error = "unknown time-travel turn: " + turn_id;
        return false;
    }
    std::error_code ec;
    fs::remove_all(fs::u8path(shadow_dir_locked(turn_id)), ec);
    if (active_ == turn_id) active_.clear();
    for (const auto & f : t->files) {
        if (f.before_bytes <= shadow_bytes_) shadow_bytes_ -= f.before_bytes;
        else shadow_bytes_ = 0;
    }
    turns_.erase(turn_id);
    order_.erase(std::remove(order_.begin(), order_.end(), turn_id), order_.end());
    return true;
}

nlohmann::json journal::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto & id : order_) {
        const turn * t = find_locked(id);
        if (!t) continue;
        nlohmann::json files = nlohmann::json::array();
        for (const auto & f : t->files) {
            files.push_back({
                {"path", f.path},
                {"existed", f.existed},
                {"before_sha256", f.before_sha256},
                {"after_sha256", f.after_sha256},
                {"before_bytes", f.before_bytes},
            });
        }
        out.push_back({
            {"id", t->id},
            {"conversation_id", t->conversation_id},
            {"branch_id", t->branch_id},
            {"kv_checkpoint_id", t->kv_checkpoint_id},
            {"committed", t->committed},
            {"rewound", t->rewound},
            {"open", t->id == active_},
            {"started_at_ms", t->started_at_ms},
            {"files", files},
        });
    }
    return out;
}

std::string journal::active_turn_id() const {
    std::lock_guard<std::mutex> lock(mu_);
    return active_;
}

} // namespace server_workspace_timetravel
