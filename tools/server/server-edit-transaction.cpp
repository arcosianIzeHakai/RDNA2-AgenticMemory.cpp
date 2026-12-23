#include "server-edit-transaction.h"

#include "hash/hash.h"
#include "server-skill-storage.h"
#include <random>
#include <cstdlib>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#  define NOMINMAX
#  endif
#  include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace server_edit_transaction {
namespace fs = std::filesystem;

namespace {

// A journal entry keeps both full texts in memory, so one staged edit is
// bounded. This is a memory-safety bound, not a product limit: a larger file
// is edited by the ordinary write path instead.
constexpr uint64_t max_journal_file_bytes = 64ull * 1024 * 1024;

std::string sha256_hex(const std::string & data) {
    return hash_sha256_hex(data.data(), data.size());
}

bool read_all(const std::string & path, std::string & out, std::string & error,
        uint64_t max_bytes = max_journal_file_bytes) {
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    if (!fs::is_regular_file(p, ec)) {
        error = "not a regular file: " + path;
        return false;
    }
    const auto size = fs::file_size(p, ec);
    if (ec) {
        error = "cannot stat file: " + path;
        return false;
    }
    if (size > max_bytes) {
        error = "file exceeds its recorded edit-journal read bound";
        return false;
    }
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        error = "cannot open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

// Writes through a sibling temp file and an atomic replace, so a crash never
// leaves a half-written file.
bool write_atomic(const std::string & path, const std::string & data, std::string & error) {
    const fs::path target = fs::u8path(path);
    const fs::path tmp = target.parent_path() /
            (target.filename().u8string() + ".edittxn." + std::to_string(
                    std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "cannot create the staging file next to " + path;
            return false;
        }
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        out.flush();
        if (!out) {
            error = "cannot write the staging file";
            return false;
        }
    }
#if defined(_WIN32)
    {
        server_skill_storage::handle file{CreateFileW(tmp.wstring().c_str(), GENERIC_WRITE,
                FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)};
        if (file.value == INVALID_HANDLE_VALUE || !FlushFileBuffers(file.value)) {
            error = "cannot flush edit staging file";
            return false;
        }
    }
    if (!MoveFileExW(tmp.wstring().c_str(), target.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code ec;
        fs::remove(tmp, ec);
        error = "atomic replace failed";
        return false;
    }
#else
    {
        server_skill_storage::handle file{::open(tmp.c_str(), O_WRONLY)};
        if (file.value < 0 || ::fsync(file.value) != 0) {
            error = "cannot flush edit staging file";
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp, target, ec);
    if (ec) {
        fs::remove(tmp, ec);
        error = "atomic replace failed";
        return false;
    }
#endif
    server_skill_storage::sync_parent(target);
    return true;
}

std::vector<std::string> split_lines(const std::string & text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, end - start + 1));
        start = end + 1;
    }
    return lines;
}

} // namespace

std::string unified_diff(const std::string & path,
        const std::string & before, const std::string & after,
        size_t context, size_t max_bytes) {
    const auto a = split_lines(before);
    const auto b = split_lines(after);
    // Longest common prefix and suffix: the changed middle is emitted as one
    // hunk with every removed line before every added line. That is a valid
    // unified diff, not necessarily a minimal one.
    size_t prefix = 0;
    while (prefix < a.size() && prefix < b.size() && a[prefix] == b[prefix]) ++prefix;
    size_t suffix = 0;
    while (suffix < a.size() - prefix && suffix < b.size() - prefix &&
            a[a.size() - 1 - suffix] == b[b.size() - 1 - suffix]) ++suffix;

    std::ostringstream out;
    out << "--- a/" << path << "\n+++ b/" << path << "\n";
    if (prefix == a.size() && prefix == b.size()) return out.str();
    const size_t ctx_before = std::min(context, prefix);
    const size_t ctx_after = std::min(context, suffix);
    const size_t a_start = prefix - ctx_before;
    const size_t a_end = a.size() - suffix + ctx_after;
    const size_t b_start = prefix - ctx_before;
    const size_t b_end = b.size() - suffix + ctx_after;
    out << "@@ -" << (a_start + 1) << "," << (a_end - a_start)
        << " +" << (b_start + 1) << "," << (b_end - b_start) << " @@\n";
    auto emit = [&](char marker, const std::vector<std::string> & lines, size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) {
            out << marker << lines[i];
            if (!lines[i].empty() && lines[i].back() != '\n') out << "\n\\ No newline at end of file\n";
        }
    };
    emit(' ', a, a_start, prefix);
    emit('-', a, prefix, a.size() - suffix);
    emit('+', b, prefix, b.size() - suffix);
    emit(' ', a, a.size() - suffix, a_end);
    std::string text = out.str();
    if (text.size() > max_bytes) {
        text.resize(max_bytes);
        text += "\n... (diff truncated)\n";
    }
    return text;
}

journal::journal(size_t max_entries) : max_entries_(std::max<size_t>(1, max_entries)) {}

std::string journal::next_id(const char * prefix) {
    return std::string(prefix) + "-" + std::to_string(++seq_);
}

void journal::evict_locked() {
    while (entries_.size() > max_entries_ && !order_.empty()) {
        const std::string oldest = order_.front();
        order_.erase(order_.begin());
        entries_.erase(oldest);
    }
}

plan_result journal::plan(const std::string & path, const std::vector<edit_op> & edits) {
    plan_result res;
    res.path = path;
    std::string before;
    if (!read_all(path, before, res.error)) return res;
    if (edits.empty()) {
        res.error = "no edits";
        return res;
    }

    struct located {
        size_t pos = 0;
        size_t len = 0;
        const edit_op * op = nullptr;
    };
    std::vector<located> found;
    for (const auto & op : edits) {
        if (op.old_text.empty()) {
            res.error = "old_text must not be empty";
            return res;
        }
        const size_t first = before.find(op.old_text);
        if (first == std::string::npos) {
            res.error = "old_text does not occur in the file";
            return res;
        }
        if (before.find(op.old_text, first + 1) != std::string::npos) {
            res.error = "old_text is not unique in the file";
            return res;
        }
        found.push_back({first, op.old_text.size(), &op});
    }
    std::sort(found.begin(), found.end(), [](const located & x, const located & y) { return x.pos < y.pos; });
    for (size_t i = 1; i < found.size(); ++i) {
        if (found[i - 1].pos + found[i - 1].len > found[i].pos) {
            res.error = "edits overlap";
            return res;
        }
    }
    std::string after = before;
    for (auto it = found.rbegin(); it != found.rend(); ++it) {
        after.replace(it->pos, it->len, it->op->new_text);
    }
    if (after == before) {
        res.error = "the edits produce identical content";
        return res;
    }

    std::lock_guard<std::mutex> lock(mu_);
    entry e;
    e.plan = res;
    e.plan.ok = true;
    e.plan.plan_id = next_id("plan");
    const std::string plan_id = e.plan.plan_id;
    e.plan.preview = unified_diff(path, before, after);
    e.plan.before_sha256 = sha256_hex(before);
    e.plan.after_sha256 = sha256_hex(after);
    e.plan.before_bytes = before.size();
    e.plan.after_bytes = after.size();
    e.plan.applied = found.size();
    e.before_content = std::move(before);
    e.after_content = std::move(after);
    e.staged_at_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    order_.push_back(plan_id);
    entries_[plan_id] = std::move(e);
    evict_locked();
    return entries_.at(plan_id).plan;
}

plan_result journal::stage(const std::string & path, const std::string & after_content) {
    plan_result res;
    res.path = path;
    std::string before;
    if (!read_all(path, before, res.error)) return res;
    if (after_content == before) {
        res.error = "the staged content is identical to the file";
        return res;
    }

    std::lock_guard<std::mutex> lock(mu_);
    entry e;
    e.plan = res;
    e.plan.ok = true;
    e.plan.plan_id = next_id("plan");
    const std::string plan_id = e.plan.plan_id;
    e.plan.preview = unified_diff(path, before, after_content);
    e.plan.before_sha256 = sha256_hex(before);
    e.plan.after_sha256 = sha256_hex(after_content);
    e.plan.before_bytes = before.size();
    e.plan.after_bytes = after_content.size();
    e.plan.applied = 0; // resolved by the caller, not by exact replacement
    e.before_content = std::move(before);
    e.after_content = after_content;
    e.staged_at_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    order_.push_back(plan_id);
    entries_[plan_id] = std::move(e);
    evict_locked();
    return entries_.at(plan_id).plan;
}

commit_result journal::commit(const std::string & plan_id) {
    commit_result res;
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(plan_id);
    if (it == entries_.end()) {
        res.error = "unknown or evicted plan: " + plan_id;
        return res;
    }
    entry & e = it->second;
    if (e.committed) {
        res.error = "plan was already committed";
        return res;
    }
    res.path = e.plan.path;
    std::string current;
    if (!read_all(e.plan.path, current, res.error)) return res;
    if (sha256_hex(current) != e.plan.before_sha256) {
        res.error = "the file changed after the plan was made; re-plan";
        return res;
    }
    // The paired checkpoint records the pre-image while it is still intact.
    if (commit_observer_ && !commit_observer_(e.plan.path)) {
        res.error = "the workspace time-travel checkpoint refused to record the pre-image";
        return res;
    }
    if (!write_atomic(e.plan.path, e.after_content, res.error)) return res;
    e.committed = true;
    e.undo_id = next_id("undo");
    e.committed_at_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    order_.push_back(e.undo_id);
    entries_[e.undo_id] = e; // the undo point keeps its own pre-image
    res.ok = true;
    res.undo_id = e.undo_id;
    res.after_sha256 = e.plan.after_sha256;
    res.written_bytes = e.after_content.size();
    return res;
}

bool journal::undo(const std::string & id, bool force, std::string * error) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(id);
    if (it == entries_.end()) {
        if (error) *error = "unknown undo point: " + id;
        return false;
    }
    entry & e = it->second;
    if (!e.committed) {
        if (error) *error = "the id is a plan, not a committed undo point";
        return false;
    }
    std::string current;
    std::string read_error;
    if (!read_all(e.plan.path, current, read_error)) {
        if (error) *error = read_error;
        return false;
    }
    if (!force && sha256_hex(current) != e.plan.after_sha256) {
        if (error) *error = "the file changed after the commit; pass force to discard those changes";
        return false;
    }
    std::string write_error;
    if (!write_atomic(e.plan.path, e.before_content, write_error)) {
        if (error) *error = write_error;
        return false;
    }
    e.committed = false;
    return true;
}

std::string journal::last_undo_id_for(const std::string & path) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::string best;
    int64_t best_ms = -1;
    for (const auto & kv : entries_) {
        if (!kv.second.committed || kv.second.plan.path != path) continue;
        if (kv.second.committed_at_ms >= best_ms) {
            best_ms = kv.second.committed_at_ms;
            best = kv.second.undo_id;
        }
    }
    return best;
}

nlohmann::json journal::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    nlohmann::json out = nlohmann::json::array();
    for (const auto & id : order_) {
        const auto it = entries_.find(id);
        if (it == entries_.end()) continue;
        const entry & e = it->second;
        out.push_back({
            {"id", id},
            {"path", e.plan.path},
            {"committed", e.committed},
            {"undo_id", e.undo_id},
            {"applied", e.plan.applied},
            {"before_bytes", e.plan.before_bytes},
            {"after_bytes", e.plan.after_bytes},
            {"before_sha256", e.plan.before_sha256},
            {"after_sha256", e.plan.after_sha256},
        });
    }
    return out;
}


namespace {
using json = nlohmann::json;
void require_edit(bool value, const char * error) {
    if (!value) throw std::runtime_error(error);
}
void validate_binding(const std::string & workspace, const std::string & path) {
    const auto root = fs::weakly_canonical(fs::u8path(workspace));
    const auto target = fs::weakly_canonical(fs::u8path(path));
    const auto relative = target.lexically_relative(root);
    require_edit(root.u8string() == workspace && target.u8string() == path &&
            !relative.empty() && !relative.is_absolute() && *relative.begin() != "..",
            "edit workspace or path changed or is outside the workspace");
}
std::string edit_read(const fs::path & path) {
    std::string bytes, error;
    require_edit(read_all(path.u8string(), bytes, error), "cannot read edit transaction data");
    return bytes;
}
void edit_test_crash(const char * phase) {
#ifdef SERVER_EDIT_TRANSACTION_TESTING
    const auto requested = std::getenv("RDNA2_EDIT_TEST_CRASH");
    if (requested && std::string(requested) == phase) std::_Exit(86);
#else
    (void) phase;
#endif
}
void edit_write(const fs::path & path, const std::string & bytes) {
    std::string error;
    if (!write_atomic(path.u8string(), bytes, error)) throw std::runtime_error(error);
}
json edit_failure(const std::exception & error) {
    return {{"ok", false}, {"error", error.what()}, {"mutation_applied", false}};
}
}

durable_journal::durable_journal(std::string directory) : directory_(std::move(directory)) {}

nlohmann::json durable_journal::plan(const std::string & scope, const std::string & workspace,
        const std::string & path, const std::vector<edit_op> & edits) {
    try {
        require_edit(!scope.empty() && !directory_.empty(), "missing durable edit scope or directory");
        validate_binding(workspace, path);
        const auto root = fs::u8path(directory_);
        server_skill_storage::writer_lock lock(root);
        journal transient;
        const auto preview = transient.plan(path, edits);
        if (!preview.ok) throw std::runtime_error(preview.error);
        const auto before = edit_read(fs::u8path(path));
        require_edit(sha256_hex(before) == preview.before_sha256, "source changed during edit planning");
        std::vector<std::pair<size_t, const edit_op *>> locations;
        for (const auto & op : edits) locations.emplace_back(before.find(op.old_text), &op);
        std::sort(locations.begin(), locations.end(), [](const auto & a, const auto & b) {return a.first > b.first;});
        auto after = before;
        for (const auto & at : locations) after.replace(at.first, at.second->old_text.size(), at.second->new_text);
        require_edit(after.size() <= max_journal_file_bytes, "edited file exceeds durable staging bound");
        require_edit(sha256_hex(after) == preview.after_sha256, "edit preview hash differs");
        std::random_device random;
        const auto id = "plan-" + sha256_hex(scope + path + std::to_string(random()) +
                std::to_string(random()) + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        json record = {{"version", 1}, {"plan_id", id}, {"undo_id", "undo-" + id.substr(5)},
                {"scope", scope}, {"workspace", workspace}, {"path", path}, {"state", "planned"},
                {"before_sha256", preview.before_sha256}, {"after_sha256", preview.after_sha256},
                {"written_bytes", after.size()}, {"preview", preview.preview}};
        json original_edits = json::array();
        for (const auto & op : edits) original_edits.push_back({{"old_text", op.old_text}, {"new_text", op.new_text}});
        const auto edits_bytes = original_edits.dump();
        record["edits_sha256"] = sha256_hex(edits_bytes);
        record["edits_bytes"] = edits_bytes.size();
        edit_write(root / (id + ".before"), before);
        edit_write(root / (id + ".after"), after);
        // Preserve the actual original reviewed edit pairs independently of
        // the small transaction metadata. Existing callers use plan.edits.
        edit_write(root / (id + ".edits"), edits_bytes);
        server_skill_storage::write_atomic(root / (id + ".json"), record.dump());
        record["ok"] = true;
        record["mutation_applied"] = false;
        return record;
    } catch (const std::exception & error) { return edit_failure(error); }
}

nlohmann::json durable_journal::transition(const std::string & supplied_id, const std::string & scope,
        const std::string & workspace, const std::string & path, const std::string & before_hash,
        const std::string & after_hash, bool undo, std::function<bool(const std::string &)> observer) {
    try {
        // Accept the returned undo id as well as the original plan id.
        auto id = supplied_id;
        if (undo && id.rfind("undo-", 0) == 0) id.replace(0, 5, "plan-");
        require_edit(id.rfind("plan-", 0) == 0 && server_skill_storage::is_sha256(id.substr(5)),
                "invalid durable edit id");
        validate_binding(workspace, path);
        const auto root = fs::u8path(directory_);
        server_skill_storage::writer_lock lock(root);
        const auto metadata = root / (id + ".json");
        auto record = json::parse(server_skill_storage::read(metadata, 1024 * 1024));
        require_edit(record.at("version") == 1 && record.at("plan_id") == id && record.at("scope") == scope &&
                record.at("workspace") == workspace && record.at("path") == path &&
                record.at("before_sha256") == before_hash && record.at("after_sha256") == after_hash,
                "edit plan owner, workspace, path or reviewed hashes differ");
        const auto before = edit_read(root / (id + ".before"));
        const auto after = edit_read(root / (id + ".after"));
        require_edit(sha256_hex(before) == before_hash && sha256_hex(after) == after_hash,
                "durable edit payload integrity check failed");
        json binding{{"scope", scope}, {"workspace", workspace}, {"path", path},
                {"before_sha256", before_hash}, {"after_sha256", after_hash}};
        if (record.contains("edits_sha256")) {
            std::string edits_bytes, error;
            const auto expected_size = record.at("edits_bytes").get<uint64_t>();
            require_edit(read_all((root / (id + ".edits")).u8string(), edits_bytes, error, expected_size) &&
                    edits_bytes.size() == expected_size && sha256_hex(edits_bytes) == record.at("edits_sha256"),
                    "durable reviewed edit arguments integrity check failed");
            binding["edits"] = json::parse(edits_bytes);
            require_edit(binding.at("edits").is_array(), "durable reviewed edit arguments are invalid");
        }
        auto state = record.at("state").get<std::string>();
        const auto current = edit_read(fs::u8path(path));
        const auto current_hash = sha256_hex(current);
        bool applied = false;
        bool replayed = false;
        if (!undo) {
            require_edit(state != "undoing" && state != "undone", "edit was already undone");
            if (state == "committed") {
                // A completed retry returns its receipt even if subsequent work changed the file.
                replayed = true;
            } else {
                require_edit(state == "planned" || state == "committing", "invalid edit transaction state");
                if (state == "committing" && current_hash == after_hash) replayed = true;
                else {
                    require_edit(current_hash == before_hash, "the file changed after the plan was made; re-plan");
                    if (observer) require_edit(observer(path), "workspace checkpoint refused to record the pre-image");
                    record["state"] = "committing";
                    server_skill_storage::write_atomic(metadata, record.dump());
                    edit_test_crash("commit-intent");
                    // Revalidate after the checkpoint and durable intent, directly before replacement.
                    validate_binding(workspace, path);
                    require_edit(sha256_hex(edit_read(fs::u8path(path))) == before_hash, "source changed before edit replacement");
                    edit_write(fs::u8path(path), after);
                    edit_test_crash("commit-replaced");
                    applied = true;
                }
                record["state"] = "committed";
                server_skill_storage::write_atomic(metadata, record.dump());
            }
        } else {
            require_edit(state == "committed" || state == "undoing" || state == "undone", "edit has no committed undo point");
            if (state == "undone") replayed = true;
            else {
                if (state == "undoing" && current_hash == before_hash) replayed = true;
                else {
                    require_edit(current_hash == after_hash, "the file changed after the commit; undo refused");
                    if (observer) require_edit(observer(path), "workspace checkpoint refused to record the pre-image");
                    record["state"] = "undoing";
                    server_skill_storage::write_atomic(metadata, record.dump());
                    edit_test_crash("undo-intent");
                    validate_binding(workspace, path);
                    require_edit(sha256_hex(edit_read(fs::u8path(path))) == after_hash, "source changed before undo replacement");
                    edit_write(fs::u8path(path), before);
                    edit_test_crash("undo-replaced");
                    applied = true;
                }
                record["state"] = "undone";
                server_skill_storage::write_atomic(metadata, record.dump());
            }
        }
        record["ok"] = true;
        record["mutation_applied"] = applied;
        record["replayed"] = replayed;
        record["plan"] = std::move(binding);
        return record;
    } catch (const std::exception & error) { return edit_failure(error); }
}

journal & shared_journal() {
    static journal instance;
    return instance;
}

void journal::set_max_entries(size_t value) {
    std::lock_guard<std::mutex> lock(mu_);
    max_entries_ = std::max<size_t>(1, value);
    evict_locked();
}

void journal::set_commit_observer(std::function<bool(const std::string &)> observer) {
    std::lock_guard<std::mutex> lock(mu_);
    commit_observer_ = std::move(observer);
}

} // namespace server_edit_transaction
