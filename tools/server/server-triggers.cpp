#include "server-triggers.h"
#include "server-skill-storage.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>

namespace server_triggers {

namespace {

const char * kSchema = "triggers_v2";
namespace storage = server_skill_storage;
namespace fs = std::filesystem;

nlohmann::json fired_json(const fired & value) {
    return {{"trigger_id", value.trigger_id}, {"reason", value.reason}, {"mission_id", value.mission_id},
            {"mission", value.mission.to_json()}, {"payload", value.payload}, {"at_ms", value.at_ms},
            {"dispatch_id", value.dispatch_id}};
}

fired parse_fired(const nlohmann::json & value) {
    fired result;
    result.trigger_id = value.at("trigger_id"); result.reason = value.at("reason");
    result.mission_id = value.at("mission_id"); result.payload = value.at("payload");
    result.at_ms = value.at("at_ms"); result.dispatch_id = value.at("dispatch_id");
    std::string error;
    if (!result.mission.from_json(value.at("mission"), error)) throw std::runtime_error(error);
    return result;
}

nlohmann::json checked_control(const std::string & bytes) {
    auto envelope = nlohmann::json::parse(bytes);
    if (!envelope.contains("payload") || !envelope.contains("sha256") ||
            envelope.at("sha256") != storage::sha256(envelope.at("payload").dump())) {
        throw std::runtime_error("trigger control-file checksum differs");
    }
    return envelope.at("payload");
}

std::string checked_bytes(const nlohmann::json & payload) {
    return nlohmann::json{{"payload", payload}, {"sha256", storage::sha256(payload.dump())}}.dump();
}

int64_t now_ms_default() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string clip(const std::string & text, size_t max_chars) {
    if (text.size() <= max_chars) return text;
    return text.substr(0, max_chars) + "...";
}

bool parse_cron_field(const std::string & field, int low, int high, std::set<int> & out,
        std::string & error) {
    out.clear();
    if (field.empty()) { error = "empty cron field"; return false; }
    std::stringstream parts(field);
    std::string part;
    while (std::getline(parts, part, ',')) {
        if (part.empty()) { error = "empty cron list entry"; return false; }
        int step = 1;
        std::string base = part;
        const size_t slash = part.find('/');
        if (slash != std::string::npos) {
            base = part.substr(0, slash);
            try { step = std::stoi(part.substr(slash + 1)); } catch (...) { step = 0; }
            if (step < 1 || step > high + 1) { error = "invalid cron step"; return false; }
        }
        int begin = low;
        int end = high;
        if (base != "*") {
            const size_t dash = base.find('-');
            try {
                if (dash == std::string::npos) {
                    begin = end = std::stoi(base);
                } else {
                    begin = std::stoi(base.substr(0, dash));
                    end = std::stoi(base.substr(dash + 1));
                }
            } catch (...) {
                error = "invalid cron value: " + part;
                return false;
            }
        }
        if (begin < low || end > high || begin > end) {
            error = "cron value out of range: " + part;
            return false;
        }
        for (int value = begin; value <= end; value += step) out.insert(value);
    }
    return !out.empty();
}

struct cron_fields {
    std::set<int> minute;
    std::set<int> hour;
    std::set<int> dom;
    std::set<int> month;
    std::set<int> dow;
    bool dom_restricted = false;
    bool dow_restricted = false;
};

bool parse_cron(const std::string & expression, cron_fields & out, std::string & error) {
    std::istringstream in(expression);
    std::vector<std::string> fields;
    std::string field;
    while (in >> field) fields.push_back(field);
    if (fields.size() != 5) { error = "cron needs exactly five fields"; return false; }
    if (!parse_cron_field(fields[0], 0, 59, out.minute, error) ||
            !parse_cron_field(fields[1], 0, 23, out.hour, error) ||
            !parse_cron_field(fields[2], 1, 31, out.dom, error) ||
            !parse_cron_field(fields[3], 1, 12, out.month, error) ||
            !parse_cron_field(fields[4], 0, 7, out.dow, error)) {
        return false;
    }
    if (out.dow.count(7)) { out.dow.erase(7); out.dow.insert(0); }
    out.dom_restricted = fields[2] != "*";
    out.dow_restricted = fields[4] != "*";
    return true;
}

// Cheap change detector for file_watch: mtime + size. Content hashing on the
// timer thread would re-read arbitrary files; mtime/size is what a build or an
// editor update changes, and the payload carries it so the mission can decide.
bool file_fingerprint(const std::string & path, const std::string & workspace, std::string & out, std::string & error) {
    if (!registry::watch_path_allowed(path, workspace, error)) return false;
    std::error_code ec;
    const auto file = std::filesystem::u8path(path);
    if (!std::filesystem::is_regular_file(file, ec) || ec) {
        error = "watched path is not a regular file: " + path;
        return false;
    }
    const auto mtime = std::filesystem::last_write_time(file, ec);
    if (ec) { error = "cannot read watched mtime: " + ec.message(); return false; }
    const auto size = std::filesystem::file_size(file, ec);
    if (ec) { error = "cannot read watched size: " + ec.message(); return false; }
    out = "mtime:" + std::to_string(static_cast<int64_t>(mtime.time_since_epoch().count())) +
          ":size:" + std::to_string(size);
    return true;
}

bool cron_matches_parsed(const cron_fields & f, int64_t unix_ms) {
    const std::time_t seconds = static_cast<std::time_t>(unix_ms / 1000);
    std::tm tm{};
#if defined(_WIN32)
    if (gmtime_s(&tm, &seconds) != 0) return false;
#else
    if (gmtime_r(&seconds, &tm) == nullptr) return false;
#endif
    if (!f.minute.count(tm.tm_min) || !f.hour.count(tm.tm_hour) || !f.month.count(tm.tm_mon + 1)) {
        return false;
    }
    const bool dom_match = f.dom.count(tm.tm_mday) != 0;
    const bool dow_match = f.dow.count(tm.tm_wday) != 0;
    if (f.dom_restricted && f.dow_restricted) return dom_match || dow_match;
    return dom_match && dow_match;
}

} // namespace

const char * kind_name(trigger_kind value) {
    switch (value) {
        case trigger_kind::schedule:   return "schedule";
        case trigger_kind::event:      return "event";
        case trigger_kind::file_watch: return "file_watch";
    }
    return "schedule";
}

const char * schedule_mode_name(schedule_mode value) {
    return value == schedule_mode::cron ? "cron" : "interval";
}

nlohmann::json bounds::to_json() const {
    return {{"max_fires", max_fires}, {"min_interval_ms", min_interval_ms},
            {"max_active_missions", max_active_missions}};
}

bool bounds::from_json(const nlohmann::json & value, std::string & error) {
    if (!value.is_object()) { error = "bounds must be an object"; return false; }
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (it.key() != "max_fires" && it.key() != "min_interval_ms" && it.key() != "max_active_missions") {
            error = "unknown bounds field: " + it.key();
            return false;
        }
        if (!it.value().is_number_integer()) { error = it.key() + " must be an integer"; return false; }
    }
    max_fires = value.value("max_fires", 0);
    min_interval_ms = value.value("min_interval_ms", int64_t(0));
    max_active_missions = value.value("max_active_missions", 1);
    if (max_fires < 0 || max_fires > 100000) { error = "max_fires is out of range"; return false; }
    if (min_interval_ms < 0 || min_interval_ms > 86400000) { error = "min_interval_ms is out of range"; return false; }
    if (max_active_missions < 1 || max_active_missions > 16) { error = "max_active_missions is out of range"; return false; }
    return true;
}

nlohmann::json mission_template::to_json() const {
    return {{"goal", goal}, {"role", role}, {"max_steps", max_steps},
            {"max_wall_ms", max_wall_ms}, {"max_tokens", max_tokens},
            {"allowed_tools", allowed_tools}};
}

bool mission_template::from_json(const nlohmann::json & value, std::string & error) {
    if (!value.is_object()) { error = "mission template must be an object"; return false; }
    static const std::set<std::string> allowed = {
        "goal", "role", "max_steps", "max_wall_ms", "max_tokens", "allowed_tools"};
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (!allowed.count(it.key())) { error = "unknown mission field: " + it.key(); return false; }
    }
    goal = value.value("goal", std::string());
    role = value.value("role", std::string("manager"));
    max_steps = value.value("max_steps", 0);
    max_wall_ms = value.value("max_wall_ms", int64_t(0));
    max_tokens = value.value("max_tokens", int64_t(0));
    if (value.contains("allowed_tools")) {
        if (!value.at("allowed_tools").is_array()) { error = "allowed_tools must be an array"; return false; }
        allowed_tools.clear();
        for (const auto & item : value.at("allowed_tools")) {
            if (!item.is_string()) { error = "allowed_tools entries must be strings"; return false; }
            allowed_tools.push_back(item.get<std::string>());
        }
    }
    if (goal.empty() || goal.size() > 16384) { error = "mission goal must be 1..16384 bytes"; return false; }
    // 0 = unlimited for every cap; explicit positive values keep their bounds.
    if (max_steps < 0 || max_steps > 64) { error = "max_steps is out of range"; return false; }
    if (max_wall_ms < 0 || max_wall_ms > 3600000) { error = "max_wall_ms is out of range"; return false; }
    if (max_tokens < 0 || max_tokens > 1048576) { error = "max_tokens is out of range"; return false; }
    return true;
}

nlohmann::json trigger::to_json() const {
    return {
        {"id", id},
        {"kind", kind_name(kind)},
        {"schedule", schedule_mode_name(schedule)},
        {"interval_ms", interval_ms},
        {"cron", cron},
        {"event_name", event_name},
        {"watch_path", watch_path},
        {"watch_root", watch_root},
        {"mission_workspace", mission_workspace},
        {"watch_fingerprint", watch_fingerprint},
        {"mission", mission.to_json()},
        {"bounds", limits.to_json()},
        {"enabled", enabled},
        {"fire_count", fire_count},
        {"last_fire_ms", last_fire_ms},
        {"next_fire_ms", next_fire_ms},
        {"created_ms", created_ms},
    };
}

bool trigger::from_json(const nlohmann::json & value, std::string & error) {
    if (!value.is_object()) { error = "trigger must be an object"; return false; }
    static const std::set<std::string> allowed = {
        "id", "kind", "schedule", "interval_ms", "cron", "event_name", "watch_path", "watch_root",
        "watch_fingerprint", "mission_workspace", "mission", "bounds", "enabled", "fire_count",
        "last_fire_ms", "next_fire_ms", "created_ms"};
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (!allowed.count(it.key())) { error = "unknown trigger field: " + it.key(); return false; }
    }
    id = value.value("id", std::string());
    const std::string kind_text = value.value("kind", std::string("schedule"));
    if (kind_text == "schedule") kind = trigger_kind::schedule;
    else if (kind_text == "event") kind = trigger_kind::event;
    else if (kind_text == "file_watch") kind = trigger_kind::file_watch;
    else { error = "kind must be schedule, event or file_watch"; return false; }
    const std::string schedule_text = value.value("schedule", std::string("interval"));
    if (schedule_text == "interval") schedule = schedule_mode::interval;
    else if (schedule_text == "cron") schedule = schedule_mode::cron;
    else { error = "schedule must be interval or cron"; return false; }
    interval_ms = value.value("interval_ms", int64_t(0));
    cron = value.value("cron", std::string());
    event_name = value.value("event_name", std::string());
    watch_path = value.value("watch_path", std::string());
    watch_root = value.value("watch_root", std::string());
    mission_workspace = value.value("mission_workspace", std::string());
    watch_fingerprint = value.value("watch_fingerprint", std::string());
    enabled = value.value("enabled", true);
    fire_count = value.value("fire_count", 0);
    last_fire_ms = value.value("last_fire_ms", int64_t(0));
    next_fire_ms = value.value("next_fire_ms", int64_t(0));
    created_ms = value.value("created_ms", int64_t(0));
    if (id.empty() || id.size() > 128) { error = "trigger id must be 1..128 bytes"; return false; }
    if (value.contains("mission") && !mission.from_json(value.at("mission"), error)) return false;
    if (value.contains("bounds") && !limits.from_json(value.at("bounds"), error)) return false;
    return true;
}

nlohmann::json alert::to_json() const {
    return {{"trigger_id", trigger_id}, {"mission_id", mission_id},
            {"kind", kind}, {"detail", detail}, {"at_ms", at_ms}};
}

struct registry::control_lock {
    storage::writer_lock lock;
    explicit control_lock(const fs::path & root) : lock(root) {}
};

std::unique_ptr<registry::control_lock> registry::lock_state(std::string * error) const {
    if (persistence_path_.empty()) return {};
    try {
        const auto path = fs::absolute(fs::u8path(persistence_path_));
        return std::make_unique<control_lock>(path.parent_path() / ("." + path.filename().u8string() + ".state"));
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return {};
    }
}

bool registry::begin_locked(std::unique_ptr<control_lock> & lock, std::string * error) const {
    std::string local;
    lock = lock_state(&local);
    if ((!persistence_path_.empty() && !lock) || !refresh_locked(&local)) {
        persistence_error_ = local;
        if (error) *error = local;
        return false;
    }
    persistence_error_.clear();
    return true;
}

bool registry::can_launch_locked() {
    if (persistence_path_.empty() || execution_owner_) return true;
    try {
        const auto path = fs::absolute(fs::u8path(persistence_path_));
        execution_owner_ = std::make_unique<control_lock>(path.parent_path() / ("." + path.filename().u8string() + ".execution"));
        return true;
    } catch (...) {
        // Another runtime process owns autonomous execution. Intake can still
        // persist a delivery, and the owner's next poll will process it.
        return false;
    }
}

bool registry::read_delivery_locked(const std::string & key, nlohmann::json & record, std::string & error) const {
    error.clear();
    try {
        if (!storage::is_sha256(key)) throw std::runtime_error("invalid trigger delivery identity");
        if (persistence_path_.empty()) {
            const auto found = volatile_deliveries_.find(key);
            if (found == volatile_deliveries_.end()) return false;
            record = found->second;
        } else {
            const auto path = fs::absolute(fs::u8path(persistence_path_));
            const auto file = path.parent_path() / (path.filename().u8string() + ".deliveries") / (key + ".json");
            if (!fs::exists(file)) return false;
            record = checked_control(storage::read(file, 4 * 1024 * 1024));
        }
        if (record.at("key") != key || record.at("schema") != "trigger_delivery_v1" ||
                record.at("request_sha256") != storage::sha256(nlohmann::json::array({record.at("event"), record.at("payload")}).dump()))
            throw std::runtime_error("trigger delivery identity or request checksum differs");
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

bool registry::write_delivery_locked(const std::string & key, const nlohmann::json & record, std::string & error) {
    try {
        if (!storage::is_sha256(key) || record.at("key") != key) throw std::runtime_error("invalid trigger delivery identity");
        if (persistence_path_.empty()) volatile_deliveries_[key] = record;
        else {
            const auto path = fs::absolute(fs::u8path(persistence_path_));
            const auto file = path.parent_path() / (path.filename().u8string() + ".deliveries") / (key + ".json");
            storage::write_atomic(file, checked_bytes(record));
        }
        return true;
    } catch (const std::exception & e) { error = persistence_error_ = e.what(); return false; }
}

registry::registry(std::string persistence_path, clock_fn clock)
    : persistence_path_(std::move(persistence_path)), clock_(std::move(clock)) {
    if (!clock_) clock_ = now_ms_default;
}

registry::~registry() {
    stop_timer();
}

void registry::start_timer(int64_t interval_ms) {
    // Restart cleanly: an old thread is joined before a new one starts.
    stop_timer();
    const int64_t bounded = std::max<int64_t>(25, std::min<int64_t>(interval_ms, 60000));
    {
        std::lock_guard<std::mutex> lock(timer_mutex_);
        timer_interval_ms_.store(bounded);
        timer_stop_.store(false);
        timer_running_.store(true);
        timer_thread_ = std::thread([this]() { timer_loop(); });
    }
}

void registry::stop_timer() {
    {
        std::lock_guard<std::mutex> lock(timer_mutex_);
        if (!timer_thread_.joinable()) {
            timer_running_.store(false);
            return;
        }
        timer_stop_.store(true);
        if (timer_thread_.get_id() == std::this_thread::get_id()) {
            // Called from the launcher on the timer thread itself: it cannot
            // join itself. The thread exits at the next check; the owner (or
            // the destructor) joins it later.
            return;
        }
    }
    timer_cv_.notify_all();
    timer_thread_.join();
    timer_running_.store(false);
}

bool registry::timer_running() const {
    return timer_running_.load();
}

int64_t registry::timer_ticks() const {
    return timer_ticks_.load();
}

std::vector<fired> registry::take_autonomous_fired() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<fired> out;
    out.swap(autonomous_fired_);
    return out;
}

void registry::timer_loop() {
    std::unique_lock<std::mutex> lock(timer_mutex_);
    while (!timer_stop_.load()) {
        timer_cv_.wait_for(lock, std::chrono::milliseconds(timer_interval_ms_.load()),
                [this]() { return timer_stop_.load(); });
        if (timer_stop_.load()) break;
        lock.unlock();
        std::vector<fired> fired_items;
        try {
            fired_items = poll();
        } catch (...) {
            fired_items.clear(); // a launcher failure never kills the timer
        }
        timer_ticks_.fetch_add(1);
        if (!fired_items.empty()) {
            std::lock_guard<std::mutex> registry_lock(mutex_);
            for (auto & item : fired_items) autonomous_fired_.push_back(std::move(item));
            while (autonomous_fired_.size() > max_alerts) autonomous_fired_.erase(autonomous_fired_.begin());
        }
        lock.lock();
    }
    timer_running_.store(false);
}

void registry::set_launcher(launcher_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!fn) { launcher_ = {}; return; }
    launcher_ = [fn = std::move(fn)](const mission_template & mission, const launch_context & context,
            std::string & mission_id, std::string & error) {
        return fn(mission, context.trigger_id, mission_id, error);
    };
}

void registry::set_contextual_launcher(contextual_launcher_fn fn) {
    std::lock_guard<std::mutex> lock(mutex_);
    launcher_ = std::move(fn);
}

void registry::set_watch_root(const std::string & workspace) {
    std::lock_guard<std::mutex> lock(mutex_);
    default_watch_root_ = workspace.empty() ? std::string() : fs::weakly_canonical(fs::u8path(workspace)).u8string();
}

bool registry::watch_path_allowed(const std::string & path, const std::string & workspace, std::string & error) {
    try {
        const auto file = fs::absolute(fs::u8path(path)).lexically_normal();
        if (workspace.empty()) return true; // standalone registry with explicitly supplied paths
        const auto root = fs::weakly_canonical(fs::u8path(workspace));
        const auto resolved = fs::weakly_canonical(file);
        const auto relative = resolved.lexically_relative(root);
        if (!fs::is_directory(root) || relative.empty() || relative.is_absolute() || relative == "." || *relative.begin() == "..")
            throw std::runtime_error("watched path is outside its admitted workspace");
        for (auto p = file; !p.empty(); p = p.parent_path()) {
#ifdef _WIN32
            const auto attributes = GetFileAttributesW(storage::io_path(p).c_str());
            if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT))
                throw std::runtime_error("redirected watched path is not permitted");
#else
            std::error_code ec;
            if (fs::is_symlink(fs::symlink_status(p, ec))) throw std::runtime_error("redirected watched path is not permitted");
#endif
            if (p == p.root_path()) break;
        }
        return true;
    } catch (const std::exception & e) { error = e.what(); return false; }
}

void registry::set_persistence_path(const std::string & path) {
    std::lock_guard<std::mutex> lock(mutex_);
    execution_owner_.reset();
    snapshot_seen_ = false;
    persistence_path_ = path;
}

bool registry::add(const trigger & value, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, error)) return false;
    trigger t = value;
    t.mission_workspace = default_watch_root_;
    std::string local;
    if (t.id.empty() || t.id.size() > 128) {
        if (error) *error = "trigger id must be 1..128 bytes";
        return false;
    }
    if (triggers_.count(t.id)) {
        if (error) *error = "trigger already exists: " + t.id;
        return false;
    }
    if (triggers_.size() >= max_triggers_) {
        if (error) *error = "trigger limit reached";
        return false;
    }
    if (t.mission.goal.empty()) {
        if (error) *error = "mission.goal is required";
        return false;
    }
    if (t.kind == trigger_kind::schedule) {
        if (t.schedule == schedule_mode::interval && t.interval_ms < 1) {
            if (error) *error = "interval_ms must be positive";
            return false;
        }
        if (t.schedule == schedule_mode::cron) {
            cron_fields fields;
            if (!parse_cron(t.cron, fields, local)) {
                if (error) *error = local;
                return false;
            }
        }
    } else if (t.kind == trigger_kind::file_watch) {
        if (t.watch_path.empty() || t.watch_path.size() > trigger::max_watch_path) {
            if (error) *error = "watch_path must be 1.." + std::to_string(trigger::max_watch_path) + " bytes";
            return false;
        }
        if (t.interval_ms < 1) {
            if (error) *error = "file_watch interval_ms must be positive";
            return false;
        }
        if (!default_watch_root_.empty()) t.watch_root = default_watch_root_;
        if (!watch_path_allowed(t.watch_path, t.watch_root, local)) { if (error) *error = local; return false; }
    } else if (t.event_name.empty() || t.event_name.size() > 128) {
        if (error) *error = "event_name must be 1..128 bytes";
        return false;
    }
    const int64_t now = clock_();
    t.created_ms = now;
    t.fire_count = 0;
    t.last_fire_ms = 0;
    t.watch_fingerprint.clear();
    if (t.kind == trigger_kind::schedule || t.kind == trigger_kind::file_watch) {
        schedule_next_locked(t, now);
    }
    const auto id = t.id;
    triggers_[id] = std::move(t);
    if (!persist_locked(error)) { triggers_.erase(id); return false; }
    watch_next_poll_.erase(id);
    return true;
}

bool registry::update(const trigger & value, std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, error)) return false;
    const auto it = triggers_.find(value.id);
    if (it == triggers_.end()) {
        if (error) *error = "unknown trigger: " + value.id;
        return false;
    }
    trigger t = value;
    t.mission_workspace = default_watch_root_;
    if (t.kind == trigger_kind::file_watch &&
            (t.watch_path.empty() || t.watch_path.size() > trigger::max_watch_path)) {
        if (error) *error = "watch_path must be 1.." + std::to_string(trigger::max_watch_path) + " bytes";
        return false;
    }
    if (t.kind == trigger_kind::file_watch) {
        if (!default_watch_root_.empty()) t.watch_root = default_watch_root_;
        std::string local;
        if (t.interval_ms < 1 || !watch_path_allowed(t.watch_path, t.watch_root, local)) {
            if (error) *error = local.empty() ? "file_watch interval_ms must be positive" : local;
            return false;
        }
    }
    t.fire_count = it->second.fire_count;
    t.last_fire_ms = it->second.last_fire_ms;
    t.created_ms = it->second.created_ms == 0 ? clock_() : it->second.created_ms;
    t.watch_fingerprint = t.watch_path == it->second.watch_path ? it->second.watch_fingerprint : std::string();
    schedule_next_locked(t, clock_());
    const auto previous = it->second;
    it->second = std::move(t);
    if (!persist_locked(error)) { it->second = previous; return false; }
    watch_next_poll_.erase(value.id);
    return true;
}

bool registry::remove(const std::string & id) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, nullptr)) return false;
    auto removed = triggers_.extract(id);
    if (removed.empty()) return false;
    if (!persist_locked(nullptr)) { triggers_.insert(std::move(removed)); return false; }
    watch_next_poll_.erase(id);
    return true;
}

bool registry::set_enabled(const std::string & id, bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, nullptr)) return false;
    const auto it = triggers_.find(id);
    if (it == triggers_.end()) return false;
    const auto previous = it->second;
    it->second.enabled = enabled;
    if (enabled) schedule_next_locked(it->second, clock_());
    if (!persist_locked(nullptr)) { it->second = previous; return false; }
    watch_next_poll_.erase(id);
    return true;
}

bool registry::get(const std::string & id, trigger & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> reader;
    if (!begin_locked(reader, nullptr)) return false;
    const auto it = triggers_.find(id);
    if (it == triggers_.end()) return false;
    out = it->second;
    return true;
}

std::vector<trigger> registry::list() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> reader;
    if (!begin_locked(reader, nullptr)) return {};
    std::vector<trigger> out;
    out.reserve(triggers_.size());
    for (const auto & item : triggers_) out.push_back(item.second);
    return out;
}

size_t registry::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> reader;
    if (!begin_locked(reader, nullptr)) return 0;
    return triggers_.size();
}

void registry::set_max_triggers(size_t value) {
    if (value < 1) return;
    std::lock_guard<std::mutex> lock(mutex_);
    max_triggers_ = value;
}

size_t registry::max_triggers_limit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_triggers_;
}

void registry::set_max_fires_per_trigger(int value) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_fires_per_trigger_ = std::max(0, value);
}

int registry::max_fires_per_trigger_limit() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_fires_per_trigger_;
}

int registry::effective_max_fires_locked(const trigger & t) const {
    if (max_fires_per_trigger_ <= 0) return t.limits.max_fires;
    if (t.limits.max_fires <= 0) return max_fires_per_trigger_;
    return std::min(t.limits.max_fires, max_fires_per_trigger_);
}

size_t registry::reconcile_mission_owners(const std::function<bool(const std::string &)> & mission_alive,
        std::vector<std::string> * released_ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!mission_alive || !begin_locked(writer, nullptr) || !can_launch_locked()) return 0;
    const auto previous = mission_owner_;
    std::vector<std::string> released_missions;
    size_t released = 0;
    for (auto it = mission_owner_.begin(); it != mission_owner_.end();) {
        if (!mission_alive(it->first)) {
            released_missions.push_back(it->first);
            it = mission_owner_.erase(it);
            ++released;
        } else {
            ++it;
        }
    }
    if (released > 0 && !persist_locked(nullptr)) { mission_owner_ = previous; return 0; }
    if (released_ids) released_ids->insert(released_ids->end(), released_missions.begin(), released_missions.end());
    return released;
}

size_t registry::active_missions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> reader;
    if (!begin_locked(reader, nullptr)) return 0;
    return mission_owner_.size();
}

std::map<std::string, std::string> registry::owned_missions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> reader;
    if ((!persistence_path_.empty() && !execution_owner_) || !begin_locked(reader, nullptr)) return {};
    return mission_owner_;
}

bool registry::owns_execution() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return persistence_path_.empty() || execution_owner_ != nullptr;
}

size_t registry::reconcile_launch_intents(const std::function<std::string(const std::string &)> & find_mission) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!find_mission || !begin_locked(writer, nullptr) || !can_launch_locked()) return 0;
    const auto old_intents = launch_intents_;
    const auto old_owners = mission_owner_;
    size_t recovered = 0;
    for (auto it = launch_intents_.begin(); it != launch_intents_.end();) {
        const auto mission = find_mission(it->first);
        if (mission.empty()) { ++it; continue; }
        const auto trigger_id = it->second.at("trigger_id").get<std::string>();
        const auto owner = mission_owner_.find(mission);
        if (owner != mission_owner_.end() && owner->second != trigger_id) { ++it; continue; }
        mission_owner_[mission] = trigger_id;
        it = launch_intents_.erase(it);
        ++recovered;
    }
    if (recovered && !persist_locked(nullptr)) {
        launch_intents_ = old_intents; mission_owner_ = old_owners; return 0;
    }
    return recovered;
}

void registry::schedule_next_locked(trigger & t, int64_t now) {
    if (t.kind == trigger_kind::event) { t.next_fire_ms = 0; return; }
    if (t.kind == trigger_kind::file_watch) {
        // Poll cadence, not a due time: the change itself is the due signal.
        const int64_t step = std::max<int64_t>(t.interval_ms, t.limits.min_interval_ms);
        t.next_fire_ms = now + std::max<int64_t>(step, 1);
        return;
    }
    if (t.schedule == schedule_mode::cron) {
        t.next_fire_ms = next_cron_time(t.cron, now);
        return;
    }
    const int64_t step = std::max<int64_t>(t.interval_ms, t.limits.min_interval_ms);
    const int64_t base = t.last_fire_ms > 0 ? t.last_fire_ms : now;
    t.next_fire_ms = base + step;
    if (t.next_fire_ms <= now) t.next_fire_ms = now + step;
}

bool registry::fire_locked(trigger & t, const std::string & reason, const nlohmann::json & payload,
        int64_t now, std::vector<fired> & out, const std::string & occurrence) {
    if (!t.enabled) return false;
    const int max_fires = effective_max_fires_locked(t);
    if (max_fires > 0 && t.fire_count >= max_fires) return false;
    if (t.fire_count && t.limits.min_interval_ms > 0 &&
            (now < t.last_fire_ms || now - t.last_fire_ms < t.limits.min_interval_ms)) return false;
    if (t.limits.max_active_missions > 0) {
        int active = 0;
        for (const auto & owner : mission_owner_) {
            if (owner.second == t.id) ++active;
        }
        for (const auto & intent : launch_intents_) {
            if (intent.second.value("trigger_id", std::string()) == t.id) ++active;
        }
        if (active >= t.limits.max_active_missions) return false;
    }
    if (!launcher_) return false;
    const auto dispatch_id = storage::sha256(nlohmann::json::array({t.id, t.created_ms, t.fire_count,
            reason, occurrence, t.next_fire_ms}).dump());
    if (launch_intents_.count(dispatch_id)) return false;
    const auto previous = t;
    const nlohmann::json intent{{"dispatch_id", dispatch_id}, {"trigger_id", t.id}, {"reason", reason},
            {"payload_sha256", storage::sha256(payload.dump())}, {"at_ms", now}, {"state", "reserved"}};
    launch_intents_.emplace(dispatch_id, intent);
    ++t.fire_count;
    t.last_fire_ms = now;
    if (t.kind == trigger_kind::file_watch) t.watch_fingerprint = payload.at("fingerprint").get<std::string>();
    schedule_next_locked(t, now);
    std::string mission_id;
    std::string error;
    if (!persist_locked(&error)) {
        t = previous;
        launch_intents_.erase(dispatch_id);
        return false;
    }
    // No external execution happens before the durable reservation. If the
    // launcher fails or the process stops during it, retain the exact intent.
    // An unknown outcome is never treated as permission to launch it again.
    bool launched = false;
    try { launched = launcher_(t.mission, {dispatch_id, t.id, reason, payload, now,
            t.mission_workspace.empty() ? default_watch_root_ : t.mission_workspace}, mission_id, error); }
    catch (const std::exception & e) { error = e.what(); }
    catch (...) { error = "trigger launcher threw an unknown exception"; }
    if (!launched || mission_id.empty() || mission_owner_.count(mission_id)) {
        auto & uncertain = launch_intents_.at(dispatch_id);
        uncertain["state"] = "outcome_unknown";
        uncertain["error"] = error.empty() ? "trigger launcher did not return a fresh mission identity" : error;
        if (!mission_id.empty()) uncertain["mission_id"] = mission_id;
        persist_locked(nullptr);
        return false;
    }
    mission_owner_[mission_id] = t.id;
    launch_intents_.erase(dispatch_id);
    if (!persist_locked(&error)) {
        mission_owner_.erase(mission_id);
        launch_intents_[dispatch_id] = intent;
        return false;
    }
    out.push_back({t.id, reason, mission_id, t.mission, payload, now, dispatch_id});
    return true;
}

std::vector<fired> registry::poll(int64_t now_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<fired> out;
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, nullptr) || !can_launch_locked()) return out;
    process_queued_locked(out);
    for (auto & item : triggers_) {
        trigger & t = item.second;
        if (t.kind == trigger_kind::file_watch) {
            if (!t.enabled) continue;
            if (t.next_fire_ms == 0 || now_ms < std::max(t.next_fire_ms, watch_next_poll_[t.id])) continue;
            watch_next_poll_[t.id] = now_ms + std::max<int64_t>(1, std::max(t.interval_ms, t.limits.min_interval_ms));
            std::string fingerprint;
            std::string fingerprint_error;
            const auto watch_root = t.watch_root.empty() ? default_watch_root_ : t.watch_root;
            if (file_fingerprint(t.watch_path, watch_root, fingerprint, fingerprint_error)) {
                if (t.watch_root.empty() && !watch_root.empty()) {
                    t.watch_root = watch_root;
                    if (!persist_locked(nullptr)) { t.watch_root.clear(); continue; }
                }
                if (t.watch_fingerprint.empty()) {
                    // First observation is the baseline, never a fire: adding
                    // a watcher must not launch a mission for an old file.
                    const auto previous = t;
                    t.watch_root = watch_root;
                    t.watch_fingerprint = fingerprint;
                    schedule_next_locked(t, now_ms);
                    if (!persist_locked(nullptr)) t = previous;
                } else if (fingerprint != t.watch_fingerprint) {
                    const nlohmann::json payload = {
                        {"path", t.watch_path},
                        {"fingerprint", fingerprint},
                        {"previous_fingerprint", t.watch_fingerprint},
                    };
                    // A fire blocked by bounds keeps the old fingerprint, so
                    // the change is retried instead of being lost.
                    fire_locked(t, "file_watch:" + t.watch_path, payload, now_ms, out, fingerprint);
                }
            }
            continue;
        }
        if (t.kind != trigger_kind::schedule || !t.enabled) continue;
        if (t.next_fire_ms == 0 || now_ms < t.next_fire_ms) continue;
        // One fire per poll: a long gap never produces a catch-up storm.
        const bool did_fire = fire_locked(t, "schedule", nlohmann::json::object(), now_ms, out);
        const int max_fires = effective_max_fires_locked(t);
        if (!did_fire && max_fires > 0 && t.fire_count >= max_fires) {
            const auto previous = t;
            schedule_next_locked(t, now_ms);
            if (!persist_locked(nullptr)) t = previous;
        }
        // A fire blocked by an active-mission bound stays due so it retries
        // after the mission finishes instead of losing the slot.
    }
    return out;
}

std::vector<fired> registry::poll() {
    return poll(clock_());
}

std::vector<fired> registry::dispatch_event(const std::string & event_name,
        const nlohmann::json & payload) {
    return dispatch_event_once(event_name, payload).fired_items;
}

event_delivery registry::process_delivery_locked(const std::string & key, nlohmann::json record) {
    event_delivery result;
    result.id = record.at("id");
    result.state = record.at("state");
    if (result.state == "completed" || result.state == "outcome_unknown") {
        for (const auto & item : record.at("fired")) result.fired_items.push_back(parse_fired(item));
        result.error = record.value("error", std::string());
        result.replayed = true;
        if (queued_deliveries_.erase(key) && !persist_locked(nullptr)) queued_deliveries_.insert(key);
        return result;
    }
    if (result.state != "queued") {
        result.state = "outcome_unknown";
        result.error = "previous event dispatch did not record a definite completion";
        return result;
    }
    if (!can_launch_locked()) return result;
    record["state"] = "dispatching";
    if (!write_delivery_locked(key, record, result.error)) { result.state = "unavailable"; return result; }
    const auto event = record.at("event").get<std::string>();
    const auto now = clock_();
    for (const auto & id : record.at("targets")) {
        const auto found = triggers_.find(id.get<std::string>());
        if (found == triggers_.end()) continue;
        auto & t = found->second;
        if (t.kind != trigger_kind::event || !t.enabled || t.event_name != event) continue;
        const auto intents_before = launch_intents_.size();
        fire_locked(t, "event:" + event, record.at("payload"), now, result.fired_items, key);
        if (launch_intents_.size() > intents_before) result.error = "at least one trigger launch outcome is unknown";
        if (!persistence_error_.empty()) result.error = persistence_error_;
    }
    record["state"] = result.error.empty() ? "completed" : "outcome_unknown";
    record["error"] = result.error;
    record["fired"] = nlohmann::json::array();
    for (const auto & item : result.fired_items) record["fired"].push_back(fired_json(item));
    if (!write_delivery_locked(key, record, result.error)) { result.state = "outcome_unknown"; return result; }
    queued_deliveries_.erase(key);
    if (!persist_locked(nullptr)) queued_deliveries_.insert(key);
    result.state = record.at("state").get<std::string>();
    return result;
}

void registry::process_queued_locked(std::vector<fired> & out) {
    if (queued_deliveries_.empty()) return;
    const auto pending = queued_deliveries_;
    for (const auto & key : pending) {
        nlohmann::json record;
        std::string error;
        if (!read_delivery_locked(key, record, error)) {
            persistence_error_ = error.empty() ? "queued trigger delivery is missing" : error;
            continue;
        }
        auto result = process_delivery_locked(key, std::move(record));
        if (!result.replayed) out.insert(out.end(), result.fired_items.begin(), result.fired_items.end());
    }
}

event_delivery registry::dispatch_event_once(const std::string & event_name,
        const nlohmann::json & payload, const std::string & delivery_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    event_delivery result;
    if (event_name.empty() || event_name.size() > 128 || delivery_id.size() > 256 || delivery_id.find('\0') != std::string::npos) {
        result.state = "invalid"; result.error = "event name or delivery identity is invalid"; return result;
    }
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, &result.error)) { result.state = "unavailable"; return result; }
    const auto id = delivery_id.empty() ? "generated-" + storage::sha256(nlohmann::json::array({
#if defined(_WIN32)
            GetCurrentProcessId(),
#else
            ::getpid(),
#endif
            std::chrono::high_resolution_clock::now().time_since_epoch().count(), ++delivery_sequence_}).dump()) : delivery_id;
    result.id = id;
    const auto key = storage::sha256(id);
    const auto request_sha256 = storage::sha256(nlohmann::json::array({event_name, payload}).dump());
    nlohmann::json record;
    if (read_delivery_locked(key, record, result.error)) {
        if (record.at("id") != id || record.at("request_sha256") != request_sha256) {
            result.state = "conflict"; result.error = "delivery identity was already bound to a different event"; return result;
        }
        if (record.at("state") == "queued" && !queued_deliveries_.count(key)) {
            queued_deliveries_.insert(key);
            if (!persist_locked(&result.error)) { queued_deliveries_.erase(key); result.state = "unavailable"; return result; }
        }
        return process_delivery_locked(key, std::move(record));
    }
    if (!result.error.empty()) { result.state = "unavailable"; return result; }
    nlohmann::json targets = nlohmann::json::array();
    for (const auto & item : triggers_) {
        const auto & t = item.second;
        if (t.enabled && t.kind == trigger_kind::event && t.event_name == event_name) targets.push_back(t.id);
    }
    record = {{"schema", "trigger_delivery_v1"}, {"id", id}, {"key", key}, {"event", event_name},
            {"payload", payload}, {"request_sha256", request_sha256}, {"targets", targets}, {"state", "queued"}};
    if (!write_delivery_locked(key, record, result.error)) { result.state = "unavailable"; return result; }
    queued_deliveries_.insert(key);
    if (!persist_locked(&result.error)) { queued_deliveries_.erase(key); result.state = "unavailable"; return result; }
    return process_delivery_locked(key, std::move(record));
}

bool registry::mission_finished(const std::string & mission_id, bool ok,
        const std::string & detail) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, nullptr)) return false;
    const auto it = mission_owner_.find(mission_id);
    if (it == mission_owner_.end()) return false; // already reported
    alert a;
    a.trigger_id = it->second;
    a.mission_id = mission_id;
    a.kind = ok ? "mission_completed" : "mission_failed";
    a.detail = clip(detail, 512);
    a.at_ms = clock_();
    const auto original_alerts = alerts_;
    auto owner = mission_owner_.extract(it);
    alerts_.push_back(std::move(a));
    while (alerts_.size() > max_alerts) alerts_.erase(alerts_.begin());
    if (!persist_locked(nullptr)) { mission_owner_.insert(std::move(owner)); alerts_ = original_alerts; return false; }
    return true;
}

std::vector<alert> registry::take_alerts() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, nullptr)) return {};
    std::vector<alert> out;
    out.swap(alerts_);
    if (!out.empty() && !persist_locked(nullptr)) { out.swap(alerts_); return {}; }
    return out;
}

bool registry::persist_locked(std::string * error) {
    if (persistence_path_.empty()) return true;
    try {
        nlohmann::json triggers = nlohmann::json::array(), alerts = nlohmann::json::array();
        for (const auto & item : triggers_) triggers.push_back(item.second.to_json());
        for (const auto & item : alerts_) alerts.push_back(item.to_json());
        const nlohmann::json payload = {{"schema", kSchema}, {"triggers", triggers},
                {"missions", mission_owner_}, {"alerts", alerts}, {"launch_intents", launch_intents_},
                {"queued_deliveries", queued_deliveries_}};
        storage::write_atomic(fs::absolute(fs::u8path(persistence_path_)), checked_bytes(payload));
        snapshot_seen_ = true;
        persistence_error_.clear();
        return true;
    } catch (const std::exception & e) {
        persistence_error_ = e.what();
        if (error) *error = persistence_error_;
        return false;
    }
}

bool registry::save(std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> writer;
    if (!begin_locked(writer, error)) return false;
    return persist_locked(error);
}

bool registry::load(std::string * error) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto writer = lock_state(error);
    if (!persistence_path_.empty() && !writer) return false;
    return refresh_locked(error, true);
}

bool registry::refresh_locked(std::string * error, bool require_existing) const {
    try {
        if (persistence_path_.empty()) {
            if (require_existing) throw std::runtime_error("no persistence path configured");
            return true;
        }
        const auto path = fs::absolute(fs::u8path(persistence_path_));
        if (!fs::exists(path)) {
            if (require_existing || snapshot_seen_) throw std::runtime_error("trigger store is missing");
            return true;
        }
        const auto raw = storage::read(path, 4 * 1024 * 1024);
        auto parsed = nlohmann::json::parse(raw);
        const bool legacy = parsed.is_object() && parsed.value("schema", std::string()) == "triggers_v1";
        if (!legacy) parsed = checked_control(raw);
        if (!parsed.is_object() || (!legacy && parsed.value("schema", std::string()) != kSchema) ||
                !parsed.at("triggers").is_array()) throw std::runtime_error("trigger store has an unknown schema");
        std::map<std::string, trigger> loaded;
        for (const auto & item : parsed.at("triggers")) {
            trigger t;
            std::string local;
            if (!t.from_json(item, local) || t.mission.goal.empty() || loaded.count(t.id))
                throw std::runtime_error("invalid or duplicate trigger entry: " + local);
            loaded.emplace(t.id, std::move(t));
        }
        if (loaded.size() > max_triggers_) throw std::runtime_error("trigger store exceeds the configured bound");
        auto owners = parsed.at("missions").get<std::map<std::string, std::string>>();
        std::vector<alert> alerts;
        std::map<std::string, nlohmann::json> intents;
        std::set<std::string> queued;
        if (!legacy) {
            for (const auto & item : parsed.at("alerts")) {
                alert a;
                a.trigger_id = item.at("trigger_id"); a.mission_id = item.at("mission_id");
                a.kind = item.at("kind"); a.detail = item.at("detail"); a.at_ms = item.at("at_ms");
                alerts.push_back(std::move(a));
            }
            intents = parsed.at("launch_intents").get<std::map<std::string, nlohmann::json>>();
            queued = parsed.at("queued_deliveries").get<std::set<std::string>>();
            for (const auto & key : queued) if (!storage::is_sha256(key)) throw std::runtime_error("invalid queued trigger delivery identity");
            for (const auto & entry : intents) if (!storage::is_sha256(entry.first) || entry.second.at("dispatch_id") != entry.first)
                throw std::runtime_error("invalid trigger launch intent");
        }
        triggers_ = std::move(loaded); mission_owner_ = std::move(owners); alerts_ = std::move(alerts);
        launch_intents_ = std::move(intents); queued_deliveries_ = std::move(queued);
        snapshot_seen_ = true;
        return true;
    } catch (const std::exception & e) {
        persistence_error_ = e.what();
        if (error) *error = persistence_error_;
        return false;
    }
}

nlohmann::json registry::status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unique_ptr<control_lock> reader;
    begin_locked(reader, nullptr);
    nlohmann::json triggers = nlohmann::json::array();
    size_t enabled = 0;
    int fired_total = 0;
    for (const auto & item : triggers_) {
        triggers.push_back(item.second.to_json());
        if (item.second.enabled) ++enabled;
        fired_total += item.second.fire_count;
    }
    nlohmann::json alerts = nlohmann::json::array();
    for (const auto & a : alerts_) alerts.push_back(a.to_json());
    return {
        {"trigger_count", triggers_.size()},
        {"max_triggers", max_triggers_},
        {"max_fires_per_trigger", max_fires_per_trigger_},
        {"enabled", enabled},
        {"fired_total", fired_total},
        {"pending_alerts", alerts_.size()},
        {"active_missions", mission_owner_.size()},
        {"launch_intents", launch_intents_},
        {"queued_deliveries", queued_deliveries_.size()},
        {"execution_owner", persistence_path_.empty() || execution_owner_ != nullptr},
        {"persistence_error", persistence_error_},
        {"timer_running", timer_running_.load()},
        {"timer_interval_ms", timer_interval_ms_.load()},
        {"timer_ticks", timer_ticks_.load()},
        {"autonomous_fires", autonomous_fired_.size()},
        {"triggers", std::move(triggers)},
        {"alerts", std::move(alerts)},
        {"persistence_path", persistence_path_},
    };
}

bool registry::cron_matches(const std::string & expression, int64_t unix_ms) {
    cron_fields fields;
    std::string error;
    if (!parse_cron(expression, fields, error)) return false;
    return cron_matches_parsed(fields, unix_ms);
}

int64_t registry::next_cron_time(const std::string & expression, int64_t after_ms) {
    cron_fields fields;
    std::string error;
    if (!parse_cron(expression, fields, error)) return 0;
    // Start at the next whole minute strictly after `after_ms`.
    int64_t candidate = (after_ms / 60000 + 1) * 60000;
    // Bounded horizon: one leap year of minutes.
    for (int i = 0; i < 366 * 24 * 60; ++i, candidate += 60000) {
        if (cron_matches_parsed(fields, candidate)) return candidate;
    }
    return 0;
}

} // namespace server_triggers
