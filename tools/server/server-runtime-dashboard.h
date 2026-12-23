#pragma once
// 1225 - Glass-box UI.
//
// One HTML page, served by GET /v1/runtime/dashboard and rendered from the
// runtime's own state. Every feature tile is generated from the feature
// registry at render time (round_table, board_of_directors, argus, ...), so a
// newly registered feature appears without touching this file. Runtime
// subsystem tiles (guard, checkpoints/archive, storage) read the live status
// snapshot.
//
// The page is client-agnostic: it never calls a dashboard-only endpoint.
// Reads and writes use the same op envelope as every other client, posted to
// POST /v1/runtime:
//   { "op": "runtime.features.get", "params": {} }
//   { "op": "runtime.features.status.get", "params": { "name": ... } }
//   { "op": "runtime.features.post", "params": { "name": ...,
//       "enabled": true, "config": { ... } } }
//   { "op": "runtime.guard", "params": {} }
//   { "op": "runtime.checkpoints.get", "params": {} }
//   { "op": "runtime.checkpoints.restore", "params": { "id": ... } }
//   { "op": "runtime.status", "params": {} }
// The llama.cpp taskbar context menu and any other client toggle surface are
// expected to read the same feature manifest and post the same
// runtime.features.post op; there is no client-specific toggle endpoint.
//
// Safety: every server string is HTML-escaped (and the boot JSON is escaped
// for a <script> context), values are clipped, tables are bounded, secret-
// looking config keys are redacted, and containers are shown as ids/counts
// instead of raw payloads. Mutations are staged and require an explicit
// Confirm click; the page never writes on input change.

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

namespace server_runtime_dashboard {

using json = nlohmann::json;

constexpr std::size_t max_feature_tiles = 128;
constexpr std::size_t max_config_fields = 32;
constexpr std::size_t max_status_fields = 16;
constexpr std::size_t max_text_chars    = 240;
constexpr std::size_t max_value_chars   = 160;
// 1190 - Argus / Round table visibility panel bounds.
constexpr std::size_t max_argus_governments = 6;
constexpr std::size_t max_argus_roles       = 8;
constexpr std::size_t max_argus_prompt      = 600;
constexpr std::size_t max_argus_response    = 900;

inline std::string clip_text(const std::string & text, std::size_t max_chars) {
    if (text.size() <= max_chars) return text;
    std::string out = text.substr(0, max_chars);
    // Do not cut a UTF-8 sequence in half.
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0x80) out.pop_back();
    if (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0xC0) out.pop_back();
    return out + "...";
}

inline std::string html_escape(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 16);
    for (const char c : text) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default:   out += c; break;
        }
    }
    return out;
}

inline std::string safe_text(const std::string & text, std::size_t max_chars = max_value_chars) {
    return html_escape(clip_text(text, max_chars));
}

// Names that commonly carry credentials are never rendered. The registry
// config is not expected to hold secrets, but the dashboard fails closed.
inline bool is_secret_key(const std::string & key) {
    std::string lower = key;
    std::transform(lower.begin(), lower.end(), lower.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "token" || (lower.size() >= 6 && lower.compare(lower.size() - 6, 6, "_token") == 0)) {
        return true;
    }
    for (const char * needle : {"secret", "password", "passwd", "credential", "authorization",
                                "cookie", "api_key", "apikey", "bearer"}) {
        if (lower.find(needle) != std::string::npos) return true;
    }
    return false;
}

// One bounded line for a JSON value: scalars are shown (clipped), containers
// are summarised as counts so a payload never lands in the page.
inline std::string value_summary(const json & value, std::size_t max_chars = max_value_chars) {
    if (value.is_string()) return clip_text(value.get<std::string>(), max_chars);
    if (value.is_boolean()) return value.get<bool>() ? "true" : "false";
    if (value.is_number()) return value.dump();
    if (value.is_null()) return "null";
    if (value.is_array()) return "array[" + std::to_string(value.size()) + "]";
    if (value.is_object()) return "object{" + std::to_string(value.size()) + " fields}";
    return clip_text(value.dump(), max_chars);
}

inline std::string format_bytes(std::uint64_t bytes) {
    char buffer[64];
    if (bytes >= (1ULL << 30)) {
        std::snprintf(buffer, sizeof(buffer), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(1ULL << 30));
    } else if (bytes >= (1ULL << 20)) {
        std::snprintf(buffer, sizeof(buffer), "%.1f MiB", static_cast<double>(bytes) / static_cast<double>(1ULL << 20));
    } else if (bytes >= (1ULL << 10)) {
        std::snprintf(buffer, sizeof(buffer), "%.1f KiB", static_cast<double>(bytes) / static_cast<double>(1ULL << 10));
    } else {
        std::snprintf(buffer, sizeof(buffer), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return buffer;
}

inline std::string metric_text(const std::string & key, const json & value) {
    if (key.size() > 6 && key.compare(key.size() - 6, 6, "_bytes") == 0 && value.is_number()) {
        if (value.is_number_unsigned()) return format_bytes(value.get<std::uint64_t>());
        if (value.is_number_integer()) {
            const auto signed_value = value.get<std::int64_t>();
            if (signed_value >= 0) return format_bytes(static_cast<std::uint64_t>(signed_value));
        }
    }
    return value_summary(value);
}

inline bool json_bool(const json & object, const char * key, bool fallback) {
    if (!object.is_object() || !object.contains(key)) return fallback;
    const json & value = object.at(key);
    return value.is_boolean() ? value.get<bool>() : fallback;
}

inline std::string json_string(const json & object, const char * key, const std::string & fallback = std::string()) {
    if (!object.is_object() || !object.contains(key)) return fallback;
    const json & value = object.at(key);
    if (value.is_string()) return value.get<std::string>();
    if (value.is_null()) return fallback;
    return value_summary(value);
}

// JSON embedded as a JS literal inside <script>. '<', '>', '&' and the
// U+2028/U+2029 line separators are escaped so no string can close the tag.
inline std::string json_for_script(const json & value) {
    const std::string dumped = value.dump(-1, ' ', false, json::error_handler_t::replace);
    std::string out;
    out.reserve(dumped.size() + 16);
    for (std::size_t i = 0; i < dumped.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(dumped[i]);
        if (c == '<') { out += "\\u003c"; continue; }
        if (c == '>') { out += "\\u003e"; continue; }
        if (c == '&') { out += "\\u0026"; continue; }
        if (c == 0xE2 && i + 2 < dumped.size() && static_cast<unsigned char>(dumped[i + 1]) == 0x80) {
            const unsigned char third = static_cast<unsigned char>(dumped[i + 2]);
            if (third == 0xA8) { out += "\\u2028"; i += 2; continue; }
            if (third == 0xA9) { out += "\\u2029"; i += 2; continue; }
        }
        out += dumped[i];
    }
    return out;
}

inline std::string badge_html(bool enabled) {
    return enabled
            ? std::string("<span class=\"badge badge-on\">enabled</span>")
            : std::string("<span class=\"badge badge-off\">disabled</span>");
}

// Fixed icon bodies, keyed by the registry's whitelisted icon id. Only these
// constants ever reach the page: an unknown or hostile icon string is looked
// up and misses, so it can never be echoed as markup.
inline const std::map<std::string, std::string> & icon_bodies() {
    static const std::map<std::string, std::string> bodies = {
        {"default",   "<circle cx=\"8\" cy=\"8\" r=\"5\"/><circle cx=\"8\" cy=\"8\" r=\"1\"/>"},
        {"memory",    "<rect x=\"2.5\" y=\"3\" width=\"11\" height=\"3\" rx=\"1\"/><rect x=\"2.5\" y=\"7\" width=\"11\" height=\"3\" rx=\"1\"/><rect x=\"2.5\" y=\"11\" width=\"11\" height=\"2.5\" rx=\"1\"/>"},
        {"table",     "<rect x=\"2.5\" y=\"2.5\" width=\"11\" height=\"11\" rx=\"1.5\"/><path d=\"M2.5 6.5h11M2.5 10h11M6.5 2.5v11\"/>"},
        {"shield",    "<path d=\"M8 1.8l5 2v4c0 3.2-2.2 5.5-5 6.4-2.8-.9-5-3.2-5-6.4v-4z\"/><path d=\"M5.8 8l1.5 1.5 2.9-3\"/>"},
        {"argus",     "<path d=\"M1.8 8s2.4-4 6.2-4 6.2 4 6.2 4-2.4 4-6.2 4-6.2-4-6.2-4z\"/><circle cx=\"8\" cy=\"8\" r=\"2\"/>"},
        {"search",    "<circle cx=\"7\" cy=\"7\" r=\"4.2\"/><path d=\"M10.2 10.2l3.3 3.3\"/>"},
        {"stream",    "<path d=\"M2 4h7M2 8h10M2 12h6\"/><path d=\"M11.5 2.5L13.5 4l-2 1.5M13.5 12l-2 1.5 2-1.5z\"/>"},
        {"dial",      "<circle cx=\"8\" cy=\"8\" r=\"6\"/><path d=\"M8 8l3-2.4\"/><circle cx=\"8\" cy=\"8\" r=\"1\"/>"},
        {"clock",     "<circle cx=\"8\" cy=\"8\" r=\"6\"/><path d=\"M8 4.5V8l2.5 1.6\"/>"},
        {"rampart",   "<path d=\"M2 13.5V6l1.5-1.5L5 6l1.5-1.5L8 6l1.5-1.5L11 6l1.5-1.5L14 6v7.5z\"/><path d=\"M2 10h12\"/>"},
        {"mcp",       "<circle cx=\"8\" cy=\"3\" r=\"1.8\"/><circle cx=\"3\" cy=\"12\" r=\"1.8\"/><circle cx=\"13\" cy=\"12\" r=\"1.8\"/><path d=\"M8 4.8v3.4M4.4 10.6l2.7-2M11.6 10.6l-2.7-2\"/>"},
        {"orders",    "<path d=\"M3 3.5h8M3 8h8M3 12.5h5\"/><path d=\"M12.5 11l1.2 1.2 2-2.3\"/>"},
        {"scheduler", "<rect x=\"2.5\" y=\"2.5\" width=\"8.5\" height=\"3\" rx=\"1\"/><rect x=\"5\" y=\"6.5\" width=\"8.5\" height=\"3\" rx=\"1\"/><rect x=\"2.5\" y=\"10.5\" width=\"8.5\" height=\"3\" rx=\"1\"/>"},
        {"checklist", "<rect x=\"2.5\" y=\"2.5\" width=\"11\" height=\"11\" rx=\"1.5\"/><path d=\"M5 6.2l1.4 1.4 2.3-2.6M5 10.6l1.4 1.4 2.3-2.6\"/>"},
        {"trigger",   "<path d=\"M9 1.8L3.5 9h3.7l-.8 5.2L12.5 7H8.8z\"/>"},
        {"spark",     "<path d=\"M8 1.8l1.6 4.6L14.2 8l-4.6 1.6L8 14.2 6.4 9.6 1.8 8l4.6-1.6z\"/>"},
    };
    return bodies;
}

inline std::string icon_html(const std::string & icon, const std::string & extra_class = {}) {
    const auto & bodies = icon_bodies();
    const auto it = bodies.find(icon);
    const std::string & body = it == bodies.end() ? bodies.at("default") : it->second;
    return "<span class=\"tile-icon" + extra_class + "\" aria-hidden=\"true\">"
           "<svg viewBox=\"0 0 16 16\" width=\"16\" height=\"16\" fill=\"none\" stroke=\"currentColor\" "
           "stroke-width=\"1.5\" stroke-linecap=\"round\" stroke-linejoin=\"round\">" +
           body + "</svg></span>";
}

// One bounded explanation line for a feature, shared by the panels. An empty
// description renders the explicit fallback, never a blank.
inline std::string feature_description_html(const std::string & description,
        std::size_t max_chars = max_text_chars) {
    return description.empty()
            ? std::string("no description")
            : safe_text(description, max_chars);
}

inline std::string metric_node(const std::string & id, const std::string & label,
        const std::string & text, bool warn = false) {
    const std::string kpi = id.empty() ? std::string() : " data-kpi=\"" + html_escape(id) + "\"";
    return "<div class=\"metric" + std::string(warn ? " metric-warn" : "") + "\">"
           "<span class=\"metric-label\">" + safe_text(label, 64) + "</span>"
           "<span class=\"metric-value\"" + kpi + ">" + safe_text(text, max_value_chars) + "</span></div>";
}

inline std::string status_metrics_html(const json & feature) {
    std::string out;
    std::size_t shown = 0;
    if (feature.is_object() && feature.contains("status")) {
        const json & status = feature.at("status");
        if (status.is_object()) {
            for (auto it = status.begin(); it != status.end() && shown < max_status_fields; ++it, ++shown) {
                const bool secret = is_secret_key(it.key());
                const std::string text = secret ? "(redacted)" : value_summary(it.value());
                const bool warn = !secret && it.key().find("error") != std::string::npos &&
                        !it.value().is_null() && text != "null" && !text.empty();
                out += metric_node(std::string(), it.key(), text, warn);
            }
        } else if (!status.is_null()) {
            out += metric_node(std::string(), "status", value_summary(status));
            ++shown;
        }
    }
    if (feature.is_object() && feature.contains("events") && feature.at("events").is_array()) {
        out += metric_node(std::string(), "events", std::to_string(feature.at("events").size()) + " recorded");
        ++shown;
    }
    if (shown == 0) out += metric_node(std::string(), "status", "idle");
    return out;
}

inline std::string config_summary_html(const json & config) {
    std::string chips;
    std::size_t total = 0;
    std::size_t shown = 0;
    if (config.is_object()) {
        total = config.size();
        for (auto it = config.begin(); it != config.end() && shown < max_config_fields; ++it, ++shown) {
            const std::string value = is_secret_key(it.key()) ? "(redacted)" : value_summary(it.value(), 80);
            chips += "<span class=\"chip\"><span class=\"chip-key\">" + safe_text(it.key(), 48) +
                     "</span><span class=\"chip-val\">" + safe_text(value, 80) + "</span></span>";
        }
    }
    if (total > shown) {
        chips += "<span class=\"chip chip-more\">+" + std::to_string(total - shown) + " more</span>";
    }
    if (chips.empty()) chips = "<span class=\"chip chip-more\">no config</span>";
    return "<div class=\"config-summary\">" + chips + "</div>";
}

inline std::string config_field_html(const std::string & feature, const std::string & key, const json & value) {
    const std::string base = "class=\"field-input\" data-config-key=\"" + html_escape(key) + "\"";
    std::string control;
    if (is_secret_key(key)) {
        control = "<span class=\"field-readonly\">(redacted)</span>";
    } else if (feature == "effort_dial" && key == "level" && value.is_string()) {
        const std::string current = value.get<std::string>();
        control = "<select " + base + " data-kind=\"string\" data-initial=\"" + html_escape(value.dump()) + "\">";
        for (const char * option : {"fast", "standard", "deep"}) {
            control += std::string("<option value=\"") + option + "\"" +
                    (current == option ? " selected" : "") + ">" + option + "</option>";
        }
        control += "</select>";
    } else if (value.is_boolean()) {
        control = "<select " + base + " data-kind=\"boolean\" data-initial=\"" + html_escape(value.dump()) + "\">";
        control += std::string("<option value=\"true\"") + (value.get<bool>() ? " selected" : "") + ">true</option>";
        control += std::string("<option value=\"false\"") + (!value.get<bool>() ? " selected" : "") + ">false</option>";
        control += "</select>";
    } else if (value.is_number()) {
        control = "<input " + base + " type=\"number\" step=\"" +
                std::string(value.is_number_integer() ? "1" : "any") +
                "\" data-kind=\"number\" data-initial=\"" + html_escape(value.dump()) +
                "\" value=\"" + html_escape(value.dump()) + "\" />";
    } else if (value.is_string()) {
        const std::string text = value.get<std::string>();
        if (text.size() > max_value_chars || text.find_first_of("\r\n") != std::string::npos) {
            // A text input would truncate or flatten it, and staging would then
            // submit a different value than the one shown.
            control = "<span class=\"field-readonly\">" + safe_text(text, max_value_chars) + "</span>";
        } else {
            control = "<input " + base + " type=\"text\" data-kind=\"string\" data-initial=\"" +
                    html_escape(value.dump()) + "\" value=\"" + html_escape(text) + "\" />";
        }
    } else if (value.is_null()) {
        control = "<input " + base + " type=\"text\" data-kind=\"null\" data-initial=\"null\" value=\"null\" />";
    } else {
        control = "<span class=\"field-readonly\">" + safe_text(value_summary(value)) + "</span>";
    }
    return "<label class=\"field\"><span class=\"field-key\">" + safe_text(key, 64) + "</span>" + control + "</label>";
}

inline std::string config_combo_html(const json & feature) {
    if (!feature.is_object()) return {};
    const std::string name = json_string(feature, "name");
    if (name.empty()) return {};
    const bool enabled = json_bool(feature, "enabled", false);
    const json config = feature.contains("config") ? feature.at("config") : json::object();
    const std::string icon = json_string(feature, "icon");
    const std::string description = json_string(feature, "description");
    std::string fields;
    std::size_t shown = 0;
    if (config.is_object()) {
        for (auto it = config.begin(); it != config.end() && shown < max_config_fields; ++it, ++shown) {
            fields += config_field_html(name, it.key(), it.value());
        }
    }
    if (fields.empty()) fields = "<span class=\"field-readonly\">no tunable fields</span>";
    const std::string escaped_name = html_escape(name);
    return "<div class=\"combo" + std::string(name == "effort_dial" ? " combo-effort" : "") +
           "\" data-config-feature=\"" + escaped_name + "\" data-op=\"runtime.features.post\">"
           "<div class=\"combo-head\"><span class=\"combo-name\">" + icon_html(icon) +
           safe_text(name, 96) + "</span>" + badge_html(enabled) + "</div>"
           "<p class=\"combo-desc\">" + feature_description_html(description) + "</p>"
           "<div class=\"config-fields\">" + fields + "</div>"
           "<div class=\"combo-actions\"><button class=\"btn btn-stage\" data-stage-config=\"" +
           escaped_name + "\" data-op=\"runtime.features.post\">Stage config</button></div>"
           "<div class=\"confirm-row hidden\" data-confirm-config=\"" + escaped_name + "\"></div>"
           "</div>";
}

inline std::string feature_tile_html(const json & feature) {
    if (!feature.is_object()) return {};
    const std::string name = json_string(feature, "name", "unnamed");
    const bool enabled = json_bool(feature, "enabled", false);
    const std::string description = json_string(feature, "description");
    const std::string icon = json_string(feature, "icon");
    const std::string escaped_name = html_escape(name);
    std::string out = "<article class=\"glass-tile tile-feature\" data-feature=\"" + escaped_name + "\">";
    out += "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html(icon) +
            safe_text(name, 96) + "</h2>" + badge_html(enabled) + "</div>";
    out += "<p class=\"tile-desc" + std::string(description.empty() ? " tile-desc-empty" : "") + "\">" +
            feature_description_html(description) + "</p>";
    out += "<div class=\"metric-grid\">" + status_metrics_html(feature) + "</div>";
    out += config_summary_html(feature.contains("config") ? feature.at("config") : json::object());
    out += "<div class=\"tile-foot\">"
           "<label class=\"switch\" title=\"Stage a toggle, then confirm\">"
           "<input type=\"checkbox\" data-toggle=\"" + escaped_name + "\"" + (enabled ? " checked" : "") + " />"
           "<span>enabled</span></label>"
           "<button class=\"btn btn-stage\" data-stage-toggle=\"" + escaped_name +
           "\" data-op=\"runtime.features.post\">Stage toggle</button>"
           "</div>";
    out += "<div class=\"confirm-row hidden\" data-confirm=\"" + escaped_name + "\"></div>";
    out += "</article>";
    return out;
}

inline std::string guard_tile_html(const json & snapshot) {
    const json guard = snapshot.is_object() && snapshot.contains("guard") && snapshot.at("guard").is_object()
            ? snapshot.at("guard") : json::object();
    std::string metrics;
    for (const char * key : {"available_phys_bytes", "runtime_budget_bytes", "commit_headroom_bytes",
                             "hysteresis_active", "decision_count", "non_runtime_advisory_exceeded"}) {
        const std::string id = std::string("guard.") + key;
        if (guard.contains(key)) metrics += metric_node(id, key, metric_text(key, guard.at(key)));
        else metrics += metric_node(id, key, "n/a");
    }
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"guard\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">Phase 3 RAM guard</h2>"
           "<span class=\"tile-op\">runtime.guard</span></div>"
           "<p class=\"tile-desc\">Admission, hysteresis and the runtime budget from the live memory snapshot.</p>"
           "<div class=\"metric-grid\" id=\"guardMetrics\">" + metrics + "</div>"
           "</article>";
}

inline std::string checkpoint_tile_html() {
    std::string metrics;
    metrics += metric_node("checkpoints.count", "checkpoints", "loading");
    metrics += metric_node("checkpoints.restore_pending", "restore pending", "-");
    metrics += metric_node("checkpoints.restore_last", "last restore", "none");
    metrics += metric_node("checkpoints.fork_pending", "fork pending", "-");
    return "<article class=\"glass-tile glass-wide tile-subsystem\" data-panel=\"checkpoints\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">Checkpoints &amp; archive</h2>"
           "<span class=\"tile-op\">runtime.checkpoints.get</span></div>"
           "<p class=\"tile-desc\">Bounded checkpoint ids with restore/fork state. A restore is staged first and "
           "only queued after an explicit confirm.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div>"
           "<div class=\"mini-table\" id=\"checkpointRows\"><span class=\"mini-empty\">loading...</span></div>"
           "<div class=\"row\"><input id=\"restoreId\" class=\"field-input\" maxlength=\"128\" "
           "placeholder=\"checkpoint id\" />"
           "<button class=\"btn btn-stage\" data-stage-restore=\"restore\">Stage restore</button></div>"
           "<div class=\"confirm-row hidden\" data-confirm-restore=\"restore\"></div>"
           "</article>";
}

// 1190 - vision is informational: a vision-capable model gets a badge, every
// other model is simply text-only. No vision model anywhere is a normal state.
inline std::string vision_badge_html(bool vision_capable) {
    return vision_capable
            ? std::string("<span class=\"badge badge-vision\">vision</span>")
            : std::string("<span class=\"badge badge-text\">text-only</span>");
}

// 1190 - Argus / Round table visibility. Every card comes from a durable
// mission/role record (the hub embeds the bounded roundtable view of
// /v1/runtime/argus). A role entry without executed=true is a staged model
// reference and is never rendered.
inline std::string argus_role_card_html(const json & entry) {
    if (!entry.is_object()) return {};
    if (!json_bool(entry, "executed", false)) return {};
    const std::string actor = json_string(entry, "role", "unknown");
    const std::string model = json_string(entry, "model");
    const std::string prompt = json_string(entry, "prompt");
    const std::string response = json_string(entry, "response");
    const std::string error = json_string(entry, "error");
    const bool ok = json_bool(entry, "ok", true);
    std::string out = "<div class=\"argus-role\" data-role=\"" + html_escape(actor) + "\">";
    out += "<div class=\"argus-role-head\"><span class=\"argus-role-name\">" + safe_text(actor, 48) + "</span>";
    out += "<span class=\"argus-role-model\">" +
            (model.empty() ? std::string("model n/a") : safe_text(model, 96)) + "</span>";
    out += vision_badge_html(json_bool(entry, "vision_capable", false));
    if (json_bool(entry, "handoff", false)) out += "<span class=\"argus-pill\">handoff</span>";
    out += ok ? std::string("<span class=\"badge badge-on\">ok</span>")
              : std::string("<span class=\"badge badge-off\">failed</span>");
    out += "</div>";
    out += "<div class=\"argus-block\"><span class=\"argus-label\">prompt</span><pre class=\"argus-text\">" +
            safe_text(prompt, max_argus_prompt) + "</pre></div>";
    out += "<div class=\"argus-block\"><span class=\"argus-label\">response</span><pre class=\"argus-text\">" +
            safe_text(response, max_argus_response) + "</pre></div>";
    if (!error.empty()) out += "<div class=\"argus-error\">" + safe_text(error, 240) + "</div>";
    out += "</div>";
    return out;
}

inline std::string argus_visibility_tile_html(const json & argus) {
    const json roundtable = argus.is_object() && argus.contains("roundtable") && argus.at("roundtable").is_object()
            ? argus.at("roundtable") : json::object();
    const json section_list = roundtable.contains("governments") && roundtable.at("governments").is_array()
            ? roundtable.at("governments") : json::array();
    std::string sections;
    std::size_t shown = 0;
    for (const auto & section : section_list) {
        if (!section.is_object()) continue;
        std::string cards;
        std::size_t roles = 0;
        if (section.contains("roles") && section.at("roles").is_array()) {
            for (const auto & entry : section.at("roles")) {
                if (roles >= max_argus_roles) break;
                const std::string card = argus_role_card_html(entry);
                if (card.empty()) continue;
                cards += card;
                ++roles;
            }
        }
        if (cards.empty()) continue;
        if (shown >= max_argus_governments) break;
        ++shown;
        const std::string gov_id = json_string(section, "government_id", "unknown");
        const std::string gov_name = json_string(section, "government_name", gov_id);
        const std::string run_id = json_string(section, "run_id");
        const std::string mission_id = json_string(section, "mission_id");
        const std::string state = json_string(section, "state");
        sections += "<section class=\"argus-government\" data-government=\"" + html_escape(gov_id) + "\">";
        sections += "<header class=\"argus-government-head\">";
        sections += "<span class=\"argus-government-name\">" + safe_text(gov_name, 96) + "</span>";
        sections += "<span class=\"argus-government-id\">" + safe_text(gov_id, 96) + "</span>";
        if (!run_id.empty()) sections += "<span class=\"argus-pill\">run " + safe_text(run_id, 48) + "</span>";
        if (!mission_id.empty()) sections += "<span class=\"argus-pill\">mission " + safe_text(mission_id, 48) + "</span>";
        if (!state.empty()) sections += "<span class=\"argus-pill\">" + safe_text(state, 32) + "</span>";
        sections += "</header><div class=\"argus-role-grid\">" + cards + "</div></section>";
    }
    std::string body = "<div class=\"argus-sections\" id=\"argusSections\">" + sections + "</div>";
    body += sections.empty()
            ? std::string("<p class=\"tile-note\" id=\"argusEmpty\">no missions yet</p>")
            : std::string("<p class=\"tile-note hidden\" id=\"argusEmpty\">no missions yet</p>");
    if (json_bool(roundtable, "truncated", false)) {
        body += "<p class=\"tile-note\">Older governments are omitted (bounded view).</p>";
    }
    return "<article class=\"glass-tile glass-wide tile-subsystem\" data-panel=\"argus\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("argus") + "Argus / Round table</h2>"
           "<span class=\"tile-op\">runtime.argus.get</span></div>"
           "<p class=\"tile-desc\">Every role a government sweep executed, with the exact prompt that role's "
           "agent received and its response. Rendered from the durable mission journal; bounded, escaped and "
           "clipped.</p>" + body + "</article>";
}

// 1190 - government/roster panel. Every seat shows its model and whether that
// model is vision capable; text-only is the default, not a warning.
inline std::string argus_roster_tile_html(const json & argus) {
    const json list = argus.is_object() && argus.contains("governments") && argus.at("governments").is_array()
            ? argus.at("governments") : json::array();
    std::string cards;
    std::size_t shown = 0;
    for (const auto & gov : list) {
        if (!gov.is_object() || shown >= max_argus_governments) continue;
        ++shown;
        std::string slots;
        if (gov.contains("slots") && gov.at("slots").is_array()) {
            for (const auto & entry : gov.at("slots")) {
                if (!entry.is_object()) continue;
                slots += "<span class=\"chip\"><span class=\"chip-key\">" +
                        safe_text(json_string(entry, "kind"), 32) + "</span><span class=\"chip-val\">" +
                        safe_text(json_string(entry, "owner"), 32) + "</span></span>";
            }
        }
        std::string roster;
        if (gov.contains("roster") && gov.at("roster").is_object()) {
            std::size_t seats = 0;
            for (auto it = gov.at("roster").begin();
                    it != gov.at("roster").end() && seats < max_argus_roles; ++it, ++seats) {
                const json & seat = it.value();
                const std::string model = seat.is_object() ? json_string(seat, "model")
                        : (seat.is_string() ? seat.get<std::string>() : std::string());
                const bool vision = seat.is_object() && json_bool(seat, "vision_capable", false);
                roster += "<div class=\"roster-row\"><span class=\"roster-role\">" + safe_text(it.key(), 32) +
                        "</span><span class=\"roster-model\">" + safe_text(model, 96) + "</span>" +
                        vision_badge_html(vision) + "</div>";
            }
        }
        const std::string vision_model = json_string(gov, "vision_model");
        cards += "<article class=\"argus-government roster-card\" data-government=\"" +
                html_escape(json_string(gov, "id")) + "\">";
        cards += "<header class=\"argus-government-head\"><span class=\"argus-government-name\">" +
                safe_text(json_string(gov, "name"), 96) + "</span><span class=\"argus-government-id\">" +
                safe_text(json_string(gov, "id"), 96) + "</span>";
        if (!vision_model.empty()) {
            cards += "<span class=\"argus-pill\">vision reviewer " + safe_text(vision_model, 96) + "</span>";
        }
        cards += "</header>";
        if (!slots.empty()) cards += "<div class=\"config-summary\">" + slots + "</div>";
        cards += "<div class=\"roster-grid\">" + roster + "</div></article>";
    }
    std::string body = "<div class=\"argus-sections\" id=\"argusGovernmentSections\">" + cards + "</div>";
    body += cards.empty()
            ? std::string("<p class=\"tile-note\" id=\"argusGovernmentsEmpty\">no governments yet</p>")
            : std::string("<p class=\"tile-note hidden\" id=\"argusGovernmentsEmpty\">no governments yet</p>");
    return "<article class=\"glass-tile glass-wide tile-subsystem\" data-panel=\"argus-governments\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("argus") + "Government roster</h2>"
           "<span class=\"tile-op\">runtime.argus.get</span></div>"
           "<p class=\"tile-desc\">Seats and the model each role runs. A vision badge means the model can "
           "accept images; text-only is the default and is never an error.</p>" + body + "</article>";
}

// 1176 - MCP panel: client-side servers, the native child host, the canonical
// schema registry and the runtime-as-MCP-server session. Every string is
// bounded and escaped; only counts and ids are shown.
inline std::string mcp_tile_html(const json & mcp) {
    const json state = mcp.is_object() ? mcp : json::object();
    const json native_host = state.contains("native_host") && state.at("native_host").is_object()
            ? state.at("native_host") : json::object();
    const json schemas = state.contains("canonical_schemas") && state.at("canonical_schemas").is_object()
            ? state.at("canonical_schemas") : json::object();
    const json native_server = state.contains("native_server") && state.at("native_server").is_object()
            ? state.at("native_server") : json::object();
    std::string metrics;
    metrics += metric_node("mcp.servers", "client servers", value_summary(state.value("server_count", 0)));
    metrics += metric_node("mcp.native_servers", "native servers", value_summary(native_host.value("server_count", 0)));
    metrics += metric_node("mcp.canonical_tools", "canonical tools", value_summary(schemas.value("tool_count", 0)));
    metrics += metric_node("mcp.native_initialized", "server initialized",
            native_server.value("initialized", false) ? "yes" : "no");
    metrics += metric_node("mcp.native_ready", "server ready",
            native_server.value("ready", false) ? "yes" : "no");
    std::string rows;
    std::size_t shown = 0;
    if (state.contains("servers") && state.at("servers").is_array()) {
        for (const auto & item : state.at("servers")) {
            if (!item.is_object() || shown >= 8) continue;
            ++shown;
            rows += "<div class=\"mini-row\"><span class=\"mini-id\">" +
                    safe_text(json_string(item, "name"), 96) + "</span><span class=\"mini-meta\">" +
                    safe_text(json_string(item, "state", "configured"), 48) + "</span></div>";
        }
    }
    if (rows.empty()) rows = "<span class=\"mini-empty\">no MCP servers configured</span>";
    return "<article class=\"glass-tile glass-wide tile-subsystem\" data-panel=\"mcp\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("mcp") +
           "MCP host &amp; server</h2><span class=\"tile-op\">runtime.mcp.get</span></div>"
           "<p class=\"tile-desc\">Client-side servers, the native child host, the canonical tool schemas and the "
           "runtime exposed as an MCP server.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div>"
           "<div class=\"mini-table\">" + rows + "</div></article>";
}

inline std::string storage_tile_html(const json & snapshot) {    const json state = snapshot.is_object() ? snapshot : json::object();
    std::string metrics;
    for (const char * key : {"model_path", "model_size_bytes", "n_ctx", "n_slots", "speculative_type",
                             "checkpoint_min_step", "n_ctx_checkpoints"}) {
        if (state.contains(key)) metrics += metric_node(std::string("storage.") + key, key, metric_text(key, state.at(key)));
        else metrics += metric_node(std::string("storage.") + key, key, "n/a");
    }
    for (const char * key : {"radix_nodes", "ledger_events", "trajectories", "embedded_chunks_cpu"}) {
        metrics += metric_node(std::string("status.") + key, key, "pending");
    }
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"storage\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">Storage &amp; context</h2>"
           "<span class=\"tile-op\">runtime.status</span></div>"
           "<p class=\"tile-desc\">Model/context identity plus live archive, ledger and index counters (ids and counts only).</p>"
           "<div class=\"metric-grid\" id=\"storageMetrics\">" + metrics + "</div>"
           "</article>";
}

// 1225 - indexing panel: workspace index and proactive watcher counters, with
// the one mutation this page offers (an explicit re-index through the op
// envelope). The scan runs on the server; the page only posts it.
inline std::string index_tile_html(const json & snapshot) {
    const json state = snapshot.is_object() && snapshot.contains("index") && snapshot.at("index").is_object()
            ? snapshot.at("index") : json::object();
    std::string metrics;
    metrics += metric_node("index.files", "indexed files", value_summary(state.value("files", 0)));
    metrics += metric_node("index.embedded_chunks", "embedded chunks", value_summary(state.value("embedded_chunks", 0)));
    metrics += metric_node("index.manifest_bytes", "manifest bytes", value_summary(state.value("manifest_bytes", 0)));
    metrics += metric_node("index.watcher", "watcher", state.value("watcher_running", false) ? "running" : "stopped");
    metrics += metric_node("index.watcher_changes", "watcher changes", value_summary(state.value("watcher_changes", 0)));
    metrics += metric_node("index.watcher_suppressed", "suppressed no-ops", value_summary(state.value("watcher_suppressed", 0)));
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"index\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("search") +
           "Indexing</h2><span class=\"tile-op\">runtime.index.scan</span></div>"
           "<p class=\"tile-desc\">Workspace index and proactive watcher counters. A scan consumes the Git delta or "
           "the mtime/sha256 fallback; nothing runs until the button is pressed.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div>"
           "<div class=\"row\"><button class=\"btn btn-confirm\" data-index-scan=\"scan\">Scan workspace now</button>"
           "<span class=\"mini-meta\" id=\"indexScanResult\"></span></div></article>";
}

// 1225 - injection panel: the taint, hidden-probe and argument-domain
// subsystems that decide what untrusted content may do. Same registry status
// as the feature tiles, grouped so the three are read together.
inline std::string injection_tile_html(const json & snapshot) {
    const json state = snapshot.is_object() && snapshot.contains("injection") && snapshot.at("injection").is_object()
            ? snapshot.at("injection") : json::object();
    auto status_text = [&state](const char * key) {
        if (!state.contains(key)) return std::string("n/a");
        const json & value = state.at(key);
        if (value.is_object()) {
            const std::string status = json_string(value, "status");
            return status.empty() ? value_summary(value) : status;
        }
        return value_summary(value);
    };
    std::string metrics;
    metrics += metric_node("injection.taint", "taint tracking", status_text("taint_tracking"));
    metrics += metric_node("injection.probes", "hidden probes", status_text("hidden_state_probes"));
    metrics += metric_node("injection.argument_domain", "argument domain", status_text("argument_domain"));
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"injection\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("shield") +
           "Injection &amp; taint</h2><span class=\"tile-op\">runtime.taint.get</span></div>"
           "<p class=\"tile-desc\">Untrusted-content tracking, hidden-state probes and argument-domain checks that "
           "bound what an injected instruction can reach.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div></article>";
}

// 1225 - archive panel: the durable data directory and the append-only ledger
// every runtime action lands in. Counts and a short head digest only; no payload.
inline std::string archive_tile_html(const json & snapshot) {
    const json state = snapshot.is_object() && snapshot.contains("archive") && snapshot.at("archive").is_object()
            ? snapshot.at("archive") : json::object();
    std::string metrics;
    metrics += metric_node("archive.ledger_events", "ledger events", value_summary(state.value("ledger_events", 0)));
    metrics += metric_node("archive.ledger_persistent", "ledger persistent",
            state.value("ledger_persistent", false) ? "yes" : "no");
    metrics += metric_node("archive.ledger_head", "ledger head", value_summary(state.value("ledger_head", std::string("-"))));
    metrics += metric_node("archive.data_dir", "data dir", value_summary(state.value("data_dir", std::string("-"))));
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"archive\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("memory") +
           "Archive &amp; ledger</h2><span class=\"tile-op\">runtime.status</span></div>"
           "<p class=\"tile-desc\">Durable runtime data directory and the hash-chained action ledger. Payloads stay "
           "server-side; only counts and the head digest are shown.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div></article>";
}

// 1225 - memory panel: the durable memory subsystems and their live counts.
// Bounded values only; no fact text or payload is rendered.
inline std::string memory_tile_html(const json & snapshot) {
    const json state = snapshot.is_object() && snapshot.contains("memory") && snapshot.at("memory").is_object()
            ? snapshot.at("memory") : json::object();
    const json quiz = state.contains("self_quiz") && state.at("self_quiz").is_object()
            ? state.at("self_quiz") : json::object();
    std::string metrics;
    metrics += metric_node("memory.store", "memory store", state.value("store_open", false) ? "open" : "closed");
    metrics += metric_node("memory.checkpoints", "KV checkpoints", value_summary(state.value("checkpoints", 0)));
    metrics += metric_node("memory.experience", "experience store",
            state.value("experience_durable", false) ? "durable" : "unavailable");
    metrics += metric_node("memory.self_quiz_items", "self-quiz items", value_summary(quiz.value("items", 0)));
    metrics += metric_node("memory.self_quiz_asked", "self-quiz asked", value_summary(quiz.value("asked", 0)));
    metrics += metric_node("memory.self_quiz_pass", "self-quiz pass rate", value_summary(quiz.value("pass_rate", 0.0)));
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"memory\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("memory") +
           "Memory &amp; checkpoints</h2><span class=\"tile-op\">runtime.status</span></div>"
           "<p class=\"tile-desc\">Memory-store durability, the KV checkpoint count, experience persistence and the "
           "last bounded self-quiz measurement.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div></article>";
}

// 1225 - models panel: the resident model set, the media embedding cache and
// the CPU worker models. Names and counters only.
inline std::string models_tile_html(const json & snapshot) {
    const json state = snapshot.is_object() && snapshot.contains("models") && snapshot.at("models").is_object()
            ? snapshot.at("models") : json::object();
    std::string resident;
    if (state.contains("resident") && state.at("resident").is_array()) {
        std::size_t count = 0;
        for (const auto & model : state.at("resident")) {
            if (!model.is_string() || count++ >= 8) continue;
            if (!resident.empty()) resident += ", ";
            resident += clip_text(model.get<std::string>(), 64);
        }
    }
    const json media = state.contains("media_cache") && state.at("media_cache").is_object()
            ? state.at("media_cache") : json::object();
    std::string metrics;
    metrics += metric_node("models.resident", "resident models", resident.empty() ? "none" : resident);
    metrics += metric_node("models.media_entries", "media entries", value_summary(media.value("entries", 0)));
    metrics += metric_node("models.media_hits", "media hits", value_summary(media.value("hits", 0)));
    metrics += metric_node("models.media_misses", "media misses", value_summary(media.value("misses", 0)));
    const json workers = state.contains("cpu_workers") && state.at("cpu_workers").is_object()
            ? state.at("cpu_workers") : json::object();
    for (const char * key : {"embedding", "reranker", "small_reasoning"}) {
        const json worker = workers.contains(key) && workers.at(key).is_object()
                ? workers.at(key) : json::object();
        metrics += metric_node(std::string("models.worker.") + key, key,
                worker.value("loaded", false) ? "loaded" : "unloaded");
    }
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"models\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("stream") +
           "Models &amp; media</h2><span class=\"tile-op\">runtime.status</span></div>"
           "<p class=\"tile-desc\">Resident board models, the media embedding cache counters and the CPU worker "
           "models that serve embeddings, reranking and small reasoning.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div></article>";
}

// 1225 - skills panel: the live skill catalog and the router that ranks it.
inline std::string skills_tile_html(const json & snapshot) {
    const json state = snapshot.is_object() && snapshot.contains("skills") && snapshot.at("skills").is_object()
            ? snapshot.at("skills") : json::object();
    std::string names;
    std::size_t count = 0;
    if (state.contains("catalog") && state.at("catalog").is_array()) {
        for (const auto & name : state.at("catalog")) {
            if (!name.is_string()) continue;
            ++count;
            if (count > 12) continue;
            if (!names.empty()) names += ", ";
            names += clip_text(name.get<std::string>(), 48);
        }
    }
    std::string metrics;
    metrics += metric_node("skills.catalog_count", "catalog entries", std::to_string(count));
    metrics += metric_node("skills.catalog", "catalog", names.empty() ? "none" : names);
    metrics += metric_node("skills.router", "router", value_summary(state.value("router", std::string("idle"))));
    return "<article class=\"glass-tile tile-subsystem\" data-panel=\"skills\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">" + icon_html("spark") +
           "Skills &amp; routing</h2><span class=\"tile-op\">runtime.status</span></div>"
           "<p class=\"tile-desc\">The live skill catalog and the last embedding-router decision. Names only; skill "
           "bodies stay in their manifest-governed files.</p>"
           "<div class=\"metric-grid\">" + metrics + "</div></article>";
}

inline std::string configuration_tile_html(const json & features) {
    std::string effort;
    std::string combos;
    std::size_t count = 0;
    if (features.is_array()) {
        for (const auto & feature : features) {
            if (!feature.is_object() || count >= max_feature_tiles) continue;
            ++count;
            if (json_string(feature, "name") == "effort_dial") effort += config_combo_html(feature);
            else combos += config_combo_html(feature);
        }
    }
    std::string effort_block;
    if (!effort.empty()) {
        effort_block = "<div class=\"effort-slot\"><div class=\"effort-heading\">Effort dial</div>" + effort + "</div>";
    } else {
        effort_block = "<p class=\"tile-note\">The effort dial is not registered in this runtime.</p>";
    }
    return "<article class=\"glass-tile glass-wide\" id=\"panel-configuration\">"
           "<div class=\"tile-head\"><h2 class=\"tile-title\">Configuration</h2>"
           "<span class=\"tile-op\">runtime.features.post</span></div>"
           "<p class=\"tile-desc\">Every registered feature with its editable config. Nothing is sent until the "
           "staged change is confirmed; the page is read-only until then.</p>" +
           effort_block + combos + "</article>";
}

// The subset of a feature embedded in the boot JSON: identity, badge and a
// sanitized config. Status and events are rendered server-side instead.
inline json boot_features_json(const json & features) {
    json out = json::array();
    if (!features.is_array()) return out;
    std::size_t count = 0;
    for (const auto & feature : features) {
        if (!feature.is_object() || count >= max_feature_tiles) continue;
        json item = json::object();
        item["name"] = json_string(feature, "name");
        item["enabled"] = json_bool(feature, "enabled", false);
        item["icon"] = clip_text(json_string(feature, "icon"), 64);
        item["description"] = clip_text(json_string(feature, "description"), max_text_chars);
        json config = json::object();
        if (feature.contains("config") && feature.at("config").is_object()) {
            std::size_t fields = 0;
            for (auto it = feature.at("config").begin(); it != feature.at("config").end() && fields < max_config_fields; ++it, ++fields) {
                if (is_secret_key(it.key())) config[it.key()] = "(redacted)";
                else if (it.value().is_string()) config[it.key()] = clip_text(it.value().get<std::string>(), max_value_chars);
                else if (it.value().is_array() || it.value().is_object()) config[it.key()] = value_summary(it.value());
                else config[it.key()] = it.value();
            }
        }
        item["config"] = std::move(config);
        out.push_back(std::move(item));
        ++count;
    }
    return out;
}

inline std::string render_html(const json & initial_snapshot, const json & features) {
    const json snapshot = initial_snapshot.is_object() ? initial_snapshot : json::object();
    const json feature_array = features.is_array() ? features : json::array();

    std::string tiles;
    std::size_t total = 0;
    std::size_t enabled = 0;
    for (const auto & feature : feature_array) {
        if (!feature.is_object()) continue;
        ++total;
        if (json_bool(feature, "enabled", false)) ++enabled;
        if (total <= max_feature_tiles) tiles += feature_tile_html(feature);
    }
    tiles += configuration_tile_html(feature_array);
    tiles += guard_tile_html(snapshot);
    tiles += checkpoint_tile_html();
    tiles += storage_tile_html(snapshot);
    tiles += index_tile_html(snapshot);
    tiles += injection_tile_html(snapshot);
    tiles += archive_tile_html(snapshot);
    tiles += memory_tile_html(snapshot);
    tiles += models_tile_html(snapshot);
    tiles += skills_tile_html(snapshot);
    tiles += argus_visibility_tile_html(snapshot.contains("argus") ? snapshot.at("argus") : json::object());
    tiles += argus_roster_tile_html(snapshot.contains("argus") ? snapshot.at("argus") : json::object());
    tiles += mcp_tile_html(snapshot.contains("mcp") ? snapshot.at("mcp") : json::object());

    const json guard = snapshot.contains("guard") && snapshot.at("guard").is_object()
            ? snapshot.at("guard") : json::object();
    auto guard_metric = [&guard](const char * key) {
        const std::string id = std::string("guard.") + key;
        return guard.contains(key) ? metric_node(id, key, metric_text(key, guard.at(key)))
                                   : metric_node(id, key, "n/a");
    };

    std::string summary;
    summary += metric_node("summary.features_total", "features", std::to_string(total));
    summary += metric_node("summary.features_enabled", "enabled", std::to_string(enabled));
    summary += metric_node("summary.features_disabled", "disabled", std::to_string(total - enabled));
    summary += guard_metric("available_phys_bytes");
    summary += guard_metric("runtime_budget_bytes");
    summary += guard_metric("decision_count");

    std::string html;
    html.reserve(65536);
    html += R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RDNA2 Runtime Glass-Box</title>
<style>
  :root {
    --ink: #0f2747;
    --muted: #4f6a92;
    --glass: rgba(255, 255, 255, 0.56);
    --glass-strong: rgba(255, 255, 255, 0.74);
    --glass-line: rgba(255, 255, 255, 0.8);
    --shadow: 0 18px 44px rgba(36, 78, 141, 0.16);
    --accent: #2563eb;
    --ok: #0f7b4a;
    --err: #b42318;
    --mono: ui-monospace, "Cascadia Mono", Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body { min-height: 100%; }
  body {
    margin: 0;
    padding: 18px 0 34px;
    color: var(--ink);
    font-family: "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif;
    background:
      radial-gradient(1100px 520px at 10% -10%, rgba(255, 255, 255, 0.92), transparent 62%),
      radial-gradient(900px 480px at 92% 0%, rgba(190, 222, 255, 0.95), transparent 58%),
      linear-gradient(155deg, #edf6ff 0%, #dcecff 34%, #c9ddff 66%, #e9f3ff 100%);
    background-attachment: fixed;
  }
  code { font-family: var(--mono); font-size: 0.95em; }
  .topbar {
    position: sticky; top: 12px; z-index: 10;
    display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
    margin: 0 22px 16px; padding: 14px 20px;
    border-radius: 20px;
    background: var(--glass-strong);
    border: 1px solid var(--glass-line);
    box-shadow: var(--shadow);
    backdrop-filter: blur(20px) saturate(1.3);
    -webkit-backdrop-filter: blur(20px) saturate(1.3);
  }
  h1 { margin: 0; font-size: 18px; font-weight: 650; letter-spacing: 0.2px; }
  .subtitle { display: block; margin-top: 3px; font-size: 12px; color: var(--muted); font-weight: 400; }
  .topbar-actions { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill {
    font-family: var(--mono); font-size: 11px; padding: 5px 10px; border-radius: 999px;
    color: var(--accent); background: rgba(37, 99, 235, 0.1); border: 1px solid rgba(37, 99, 235, 0.24);
  }
  .pill-muted { color: var(--muted); background: rgba(255, 255, 255, 0.6); border-color: rgba(79, 106, 146, 0.24); }
  .pill-error { color: var(--err); background: rgba(180, 35, 24, 0.1); border-color: rgba(180, 35, 24, 0.3); }
  .flash {
    margin: 0 22px 14px; padding: 10px 14px; border-radius: 14px;
    background: rgba(255, 255, 255, 0.76); border: 1px solid var(--glass-line); box-shadow: var(--shadow);
    font-size: 13px;
  }
  .flash.hidden { display: none; }
  .flash-error { color: var(--err); border-color: rgba(180, 35, 24, 0.35); }
  .summary {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px;
    margin: 0 22px 18px;
  }
  .tile-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
    gap: 18px; padding: 0 22px; align-items: start;
  }
  .glass-tile {
    position: relative; min-width: 0;
    padding: 16px 18px 18px;
    border-radius: 22px;
    background: var(--glass);
    border: 1px solid var(--glass-line);
    box-shadow: var(--shadow);
    backdrop-filter: blur(18px) saturate(1.25);
    -webkit-backdrop-filter: blur(18px) saturate(1.25);
    display: flex; flex-direction: column; gap: 12px;
    overflow: hidden;
  }
  .glass-tile::before {
    content: ""; position: absolute; inset: 0 0 auto 0; height: 46%;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.55), rgba(255, 255, 255, 0));
    pointer-events: none; border-radius: 22px 22px 0 0;
  }
  .glass-wide { grid-column: 1 / -1; }
  .tile-head { position: relative; display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .tile-title { margin: 0; font-size: 15px; font-weight: 650; overflow-wrap: anywhere; }
  .tile-op {
    font-family: var(--mono); font-size: 10px; color: var(--muted); padding: 3px 8px;
    border-radius: 999px; background: rgba(255, 255, 255, 0.6);
    border: 1px solid rgba(79, 106, 146, 0.18); white-space: nowrap;
  }
  .tile-desc { position: relative; margin: 0; font-size: 12.5px; line-height: 1.45; color: var(--muted); overflow-wrap: anywhere; }
  .tile-desc-empty { font-style: italic; }
  .tile-icon {
    display: inline-flex; align-items: center; justify-content: center; vertical-align: -4px;
    width: 22px; height: 22px; margin-right: 6px; border-radius: 7px;
    color: var(--accent); background: rgba(37, 99, 235, 0.1); border: 1px solid rgba(37, 99, 235, 0.16);
  }
  .tile-icon svg { display: block; }
  .combo-name .tile-icon { width: 18px; height: 18px; margin-right: 5px; vertical-align: -3px; }
  .combo-desc { margin: 0; font-size: 11.5px; line-height: 1.4; color: var(--muted); overflow-wrap: anywhere; }
  .feature-desc { overflow-wrap: anywhere; }
  .tile-note { margin: 0; font-size: 12px; color: var(--muted); font-style: italic; }
  .badge {
    font-family: var(--mono); font-size: 10px; font-weight: 700; letter-spacing: 0.4px;
    text-transform: uppercase; padding: 4px 9px; border-radius: 999px;
    border: 1px solid transparent; white-space: nowrap;
  }
  .badge-on { color: var(--ok); background: rgba(15, 123, 74, 0.12); border-color: rgba(15, 123, 74, 0.28); }
  .badge-off { color: var(--err); background: rgba(180, 35, 24, 0.1); border-color: rgba(180, 35, 24, 0.24); }
  .metric-grid { position: relative; display: grid; grid-template-columns: repeat(auto-fill, minmax(128px, 1fr)); gap: 8px; }
  .metric { min-width: 0; padding: 7px 9px; border-radius: 12px; background: rgba(255, 255, 255, 0.55); border: 1px solid rgba(255, 255, 255, 0.78); }
  .metric-warn { border-color: rgba(180, 35, 24, 0.32); background: rgba(255, 241, 239, 0.72); }
  .metric-label { display: block; font-size: 10px; text-transform: uppercase; letter-spacing: 0.45px; color: var(--muted); overflow-wrap: anywhere; }
  .metric-value { display: block; margin-top: 2px; font-family: var(--mono); font-size: 12px; overflow-wrap: anywhere; }
  .config-summary { position: relative; display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    display: inline-flex; align-items: baseline; gap: 5px; max-width: 100%; padding: 4px 8px;
    border-radius: 999px; background: rgba(255, 255, 255, 0.6);
    border: 1px solid rgba(79, 106, 146, 0.16); font-size: 11px;
  }
  .chip-key { color: var(--muted); }
  .chip-val { font-family: var(--mono); overflow-wrap: anywhere; }
  .chip-more { color: var(--muted); font-style: italic; }
  .tile-foot { position: relative; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .switch { display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); cursor: pointer; }
  .switch input { width: 16px; height: 16px; accent-color: var(--accent); cursor: pointer; }
  .btn {
    font-family: var(--mono); font-size: 11.5px; padding: 6px 11px; border-radius: 10px; cursor: pointer;
    color: var(--ink); background: rgba(255, 255, 255, 0.75); border: 1px solid rgba(79, 106, 146, 0.28);
    transition: border-color 120ms ease, color 120ms ease, background 120ms ease;
  }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn-confirm { color: #fff; background: var(--accent); border-color: var(--accent); }
  .btn-confirm:hover { color: #fff; background: #1d4ed8; }
  .btn-cancel { color: var(--err); border-color: rgba(180, 35, 24, 0.3); }
  .confirm-row {
    position: relative; display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    padding: 9px 11px; border-radius: 13px;
    background: rgba(255, 246, 229, 0.8); border: 1px solid rgba(161, 92, 7, 0.28);
  }
  .confirm-row.hidden { display: none; }
  .confirm-text { font-size: 12px; overflow-wrap: anywhere; }
  .combo {
    position: relative; display: flex; flex-direction: column; gap: 9px; padding: 12px 13px;
    border-radius: 16px; background: rgba(255, 255, 255, 0.45); border: 1px solid rgba(255, 255, 255, 0.72);
  }
  .combo-effort { background: rgba(231, 242, 255, 0.66); border-color: rgba(37, 99, 235, 0.24); }
  .combo-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .combo-name { font-family: var(--mono); font-size: 12.5px; font-weight: 650; overflow-wrap: anywhere; }
  .config-fields { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 8px; }
  .field { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  .field-key { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.4px; color: var(--muted); overflow-wrap: anywhere; }
  .field-input {
    width: 100%; min-width: 0; font-family: var(--mono); font-size: 12px; padding: 6px 8px;
    border-radius: 9px; color: var(--ink); background: rgba(255, 255, 255, 0.8);
    border: 1px solid rgba(79, 106, 146, 0.24);
  }
  .field-input:focus { outline: 2px solid rgba(37, 99, 235, 0.35); outline-offset: 1px; }
  .field-readonly { font-family: var(--mono); font-size: 11.5px; color: var(--muted); padding: 6px 0; overflow-wrap: anywhere; }
  .combo-actions { display: flex; gap: 8px; flex-wrap: wrap; }
  .row { position: relative; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .mini-table { position: relative; display: flex; flex-direction: column; gap: 5px; max-height: 220px; overflow: auto; }
  .mini-row {
    display: flex; justify-content: space-between; gap: 10px; padding: 6px 9px; border-radius: 9px;
    background: rgba(255, 255, 255, 0.55); border: 1px solid rgba(255, 255, 255, 0.75); font-size: 11.5px;
  }
  .mini-id { font-family: var(--mono); overflow-wrap: anywhere; }
  .mini-meta { color: var(--muted); white-space: nowrap; }
  .mini-empty { color: var(--muted); font-size: 12px; font-style: italic; }
  .effort-slot { display: flex; flex-direction: column; gap: 8px; }
  .effort-heading { font-size: 12px; font-weight: 650; letter-spacing: 0.5px; text-transform: uppercase; color: var(--accent); }
  .argus-sections { position: relative; display: flex; flex-direction: column; gap: 14px; }
  .argus-government {
    display: flex; flex-direction: column; gap: 10px; padding: 12px 14px;
    border-radius: 16px; background: rgba(255, 255, 255, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.72);
  }
  .argus-government-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .argus-government-name { font-size: 13px; font-weight: 650; overflow-wrap: anywhere; }
  .argus-government-id { font-family: var(--mono); font-size: 11px; color: var(--muted); overflow-wrap: anywhere; }
  .argus-pill {
    font-family: var(--mono); font-size: 10px; padding: 3px 8px; border-radius: 999px;
    color: var(--muted); background: rgba(255, 255, 255, 0.7); border: 1px solid rgba(79, 106, 146, 0.18);
    white-space: nowrap;
  }
  .argus-role-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 10px; }
  .argus-role {
    display: flex; flex-direction: column; gap: 8px; padding: 10px 12px; min-width: 0;
    border-radius: 13px; background: rgba(255, 255, 255, 0.66);
    border: 1px solid rgba(255, 255, 255, 0.85);
  }
  .argus-role-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .argus-role-name { font-family: var(--mono); font-size: 12px; font-weight: 650; }
  .argus-role-model { font-family: var(--mono); font-size: 10.5px; color: var(--muted); overflow-wrap: anywhere; }
  .argus-block { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
  .argus-label { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.45px; color: var(--muted); }
  .argus-text {
    margin: 0; padding: 7px 9px; border-radius: 9px; max-height: 160px; overflow: auto;
    font-family: var(--mono); font-size: 11px; line-height: 1.45; white-space: pre-wrap;
    overflow-wrap: anywhere; background: rgba(255, 255, 255, 0.75);
    border: 1px solid rgba(79, 106, 146, 0.14);
  }
  .argus-error { font-size: 11px; color: var(--err); overflow-wrap: anywhere; }
  .badge-vision { color: #6d28d9; background: rgba(109, 40, 217, 0.12); border-color: rgba(109, 40, 217, 0.3); }
  .badge-text { color: var(--muted); background: rgba(255, 255, 255, 0.6); border-color: rgba(79, 106, 146, 0.22); }
  .roster-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 6px; }
  .roster-row {
    display: flex; align-items: center; gap: 7px; min-width: 0; padding: 5px 8px;
    border-radius: 9px; background: rgba(255, 255, 255, 0.6); border: 1px solid rgba(255, 255, 255, 0.8);
    font-size: 11px;
  }
  .roster-role { font-family: var(--mono); color: var(--muted); flex: 0 0 auto; }
  .roster-model { font-family: var(--mono); overflow-wrap: anywhere; flex: 1 1 auto; }
  .hidden { display: none !important; }
  .page-note { margin: 18px 22px 0; font-size: 12px; color: var(--muted); }
  @media (max-width: 640px) {
    .topbar, .summary, .tile-grid, .flash, .page-note { margin-left: 10px; margin-right: 10px; }
    .tile-grid { padding: 0 10px; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div>
    <h1>RDNA2 Runtime Glass-Box</h1>
    <span class="subtitle">Registry-driven panels - every feature is a tile - mutations post one op envelope to <code>/v1/runtime</code></span>
  </div>
  <div class="topbar-actions">
    <span class="pill" id="liveState">live</span>
    <span class="pill pill-muted" id="lastRefresh">boot</span>
    <button class="btn" id="refreshBtn">Refresh now</button>
  </div>
</header>
<div class="flash hidden" id="flash"></div>
<section class="summary" id="summaryStrip">
)HTML";
    html += summary;
    html += R"HTML(
</section>
<main class="tile-grid" id="tileGrid">
)HTML";
    html += tiles;
    html += R"HTML(
</main>
<footer class="page-note">
  Client surfaces (including the llama.cpp taskbar context menu) read this same feature manifest via
  <code>runtime.features.get</code> and toggle through <code>runtime.features.post</code>; the page has no
  client-specific endpoint.
</footer>
<script>
const BOOT_SNAPSHOT = )HTML";
    // Only the guard metrics the client refresh reuses are embedded: the full
    // snapshot can carry long prompts and role records that the server-rendered
    // tiles already clip, and nothing else reads BOOT_SNAPSHOT.
    html += json_for_script(json{{"guard", snapshot.contains("guard") ? snapshot.at("guard") : json::object()}});
    html += R"HTML(;
const BOOT_FEATURES = )HTML";
    html += json_for_script(boot_features_json(feature_array));
    html += R"HTML(;
const OPS = {
  featuresGet: 'runtime.features.get',
  featuresPost: 'runtime.features.post',
  featuresStatus: 'runtime.features.status.get',
  guard: 'runtime.guard',
  checkpoints: 'runtime.checkpoints.get',
  checkpointsRestore: 'runtime.checkpoints.restore',
  argus: 'runtime.argus.get',
  status: 'runtime.status'
};
const pending = new Map();
let flashTimer = null;

function byData(selector, key, value) {
  return Array.from(document.querySelectorAll(selector)).find(node => node.dataset[key] === value) || null;
}
function findTile(name) { return byData('[data-feature]', 'feature', name); }
function findCombo(name) { return byData('[data-config-feature]', 'configFeature', name); }
function findToggle(name) { return byData('input[data-toggle]', 'toggle', name); }

function isSecretKey(key) {
  const lower = String(key).toLowerCase();
  if (lower === 'token' || lower.endsWith('_token')) return true;
  return ['secret', 'password', 'passwd', 'credential', 'authorization', 'cookie', 'api_key', 'apikey', 'bearer']
    .some(needle => lower.includes(needle));
}

function summarize(value) {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'string') return value.length > 160 ? value.slice(0, 160) + '...' : value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  if (Array.isArray(value)) return 'array[' + value.length + ']';
  if (typeof value === 'object') return 'object{' + Object.keys(value).length + ' fields}';
  return String(value);
}

function fmtBytes(n) {
  if (typeof n !== 'number' || !isFinite(n) || n < 0) return summarize(n);
  if (n >= 1073741824) return (n / 1073741824).toFixed(2) + ' GiB';
  if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MiB';
  if (n >= 1024) return (n / 1024).toFixed(1) + ' KiB';
  return n + ' B';
}

function formatKpi(key, value) {
  if (/_bytes$/.test(String(key)) && typeof value === 'number') return fmtBytes(value);
  return summarize(value);
}

function countOf(value) {
  if (Array.isArray(value)) return value.length;
  if (value && typeof value === 'object') return Object.keys(value).length;
  if (typeof value === 'number') return value;
  return 0;
}

function metricNode(label, value, key) {
  const wrap = document.createElement('div');
  wrap.className = 'metric';
  const labelNode = document.createElement('span');
  labelNode.className = 'metric-label';
  labelNode.textContent = String(label);
  const valueNode = document.createElement('span');
  valueNode.className = 'metric-value';
  if (key) {
    valueNode.dataset.kpi = key;
    valueNode.textContent = formatKpi(key, value);
  } else {
    valueNode.textContent = summarize(value);
  }
  wrap.append(labelNode, valueNode);
  return wrap;
}

function setKpi(id, text, warn) {
  document.querySelectorAll('[data-kpi="' + id + '"]').forEach(node => {
    node.textContent = text;
    if (warn !== undefined) {
      const wrap = node.closest('.metric');
      if (wrap) wrap.classList.toggle('metric-warn', !!warn);
    }
  });
}

function setFlash(message, isError) {
  const node = document.getElementById('flash');
  if (!node) return;
  node.textContent = String(message || '');
  node.classList.toggle('flash-error', !!isError);
  node.classList.remove('hidden');
  if (flashTimer) clearTimeout(flashTimer);
  flashTimer = setTimeout(() => node.classList.add('hidden'), 6000);
}

async function runtimeOp(op, params) {
  const response = await fetch('/v1/runtime', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({op: op, params: params || {}})
  });
  const text = await response.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch (error) { data = {error: 'non-JSON runtime reply'}; }
  if (!response.ok || (data && data.ok === false)) {
    throw new Error((data && data.error) ? data.error : ('HTTP ' + response.status));
  }
  return data;
}

function confirmRow(row, text, onConfirm, onCancel) {
  row.replaceChildren();
  row.classList.remove('hidden');
  const label = document.createElement('span');
  label.className = 'confirm-text';
  label.textContent = text;
  const confirm = document.createElement('button');
  confirm.className = 'btn btn-confirm';
  confirm.textContent = 'Confirm';
  confirm.addEventListener('click', onConfirm);
  const cancel = document.createElement('button');
  cancel.className = 'btn btn-cancel';
  cancel.textContent = 'Cancel';
  cancel.addEventListener('click', onCancel);
  row.append(label, confirm, cancel);
}

function stageToggle(name) {
  const box = findToggle(name);
  const item = {kind: 'toggle', name: name, enabled: box ? box.checked : false};
  pending.set('toggle:' + name, item);
  const row = byData('[data-confirm]', 'confirm', name);
  if (!row) return;
  confirmRow(row,
    'Confirm: set ' + name + ' enabled=' + String(item.enabled) + '?',
    () => applyToggle(name),
    () => { pending.delete('toggle:' + name); row.classList.add('hidden'); });
}

async function applyToggle(name) {
  const item = pending.get('toggle:' + name);
  if (!item) return;
  try {
    await runtimeOp(OPS.featuresPost, {name: item.name, enabled: item.enabled});
    pending.delete('toggle:' + name);
    const row = byData('[data-confirm]', 'confirm', name);
    if (row) row.classList.add('hidden');
    setFlash('Applied toggle for ' + item.name);
    await refreshAll();
  } catch (error) {
    setFlash('Toggle failed: ' + error.message, true);
  }
}

function parseField(input) {
  const kind = input.dataset.kind;
  if (kind === 'boolean') return input.value === 'true';
  if (kind === 'number') return Number(input.value);
  if (kind === 'null') return null;
  return input.value;
}

function stageConfig(name) {
  const combo = findCombo(name);
  if (!combo) return;
  const changes = {};
  combo.querySelectorAll('.field-input').forEach(input => {
    const key = input.dataset.configKey;
    if (!key || !input.dataset.initial) return;
    const value = parseField(input);
    let initial;
    try { initial = JSON.parse(input.dataset.initial); } catch (error) { initial = input.dataset.initial; }
    if (JSON.stringify(value) !== JSON.stringify(initial)) changes[key] = value;
  });
  const keys = Object.keys(changes);
  if (keys.length === 0) { setFlash('No config changes staged for ' + name); return; }
  pending.set('config:' + name, {kind: 'config', name: name, changes: changes});
  const row = byData('[data-confirm-config]', 'confirmConfig', name);
  if (!row) return;
  confirmRow(row,
    'Confirm: patch ' + name + ' ' + JSON.stringify(changes),
    () => applyConfig(name),
    () => { pending.delete('config:' + name); row.classList.add('hidden'); });
}

async function applyConfig(name) {
  const item = pending.get('config:' + name);
  if (!item) return;
  try {
    await runtimeOp(OPS.featuresPost, {name: item.name, config: item.changes});
    pending.delete('config:' + name);
    const combo = findCombo(name);
    if (combo) {
      combo.querySelectorAll('.field-input').forEach(input => {
        const key = input.dataset.configKey;
        if (key && Object.prototype.hasOwnProperty.call(item.changes, key)) {
          input.dataset.initial = JSON.stringify(item.changes[key]);
          input.value = String(item.changes[key]);
        }
      });
    }
    const row = byData('[data-confirm-config]', 'confirmConfig', name);
    if (row) row.classList.add('hidden');
    setFlash('Applied config for ' + item.name);
    await refreshAll();
  } catch (error) {
    setFlash('Config patch failed: ' + error.message, true);
  }
}

function stageRestore() {
  const input = document.getElementById('restoreId');
  const id = input ? input.value.trim() : '';
  if (!id) { setFlash('Enter a checkpoint id first', true); return; }
  pending.set('restore:checkpoint', {kind: 'restore', id: id});
  const row = byData('[data-confirm-restore]', 'confirmRestore', 'restore');
  if (!row) return;
  confirmRow(row,
    'Confirm: queue restore of ' + id + '?',
    () => applyRestore(),
    () => { pending.delete('restore:checkpoint'); row.classList.add('hidden'); });
}

async function applyRestore() {
  const item = pending.get('restore:checkpoint');
  if (!item) return;
  try {
    const result = await runtimeOp(OPS.checkpointsRestore, {id: item.id});
    pending.delete('restore:checkpoint');
    const row = byData('[data-confirm-restore]', 'confirmRestore', 'restore');
    if (row) row.classList.add('hidden');
    setFlash('Queued restore: ' + (result.queued || item.id));
    await refreshAll();
  } catch (error) {
    setFlash('Restore failed: ' + error.message, true);
  }
}

function configChips(config) {
  const chips = [];
  if (config && typeof config === 'object' && !Array.isArray(config)) {
    Object.keys(config).slice(0, 32).forEach(key => {
      const chip = document.createElement('span');
      chip.className = 'chip';
      const keyNode = document.createElement('span');
      keyNode.className = 'chip-key';
      keyNode.textContent = key;
      const valueNode = document.createElement('span');
      valueNode.className = 'chip-val';
      valueNode.textContent = isSecretKey(key) ? '(redacted)' : summarize(config[key]);
      chip.append(keyNode, valueNode);
      chips.push(chip);
    });
    const extra = Object.keys(config).length - chips.length;
    if (extra > 0) {
      const more = document.createElement('span');
      more.className = 'chip chip-more';
      more.textContent = '+' + extra + ' more';
      chips.push(more);
    }
  }
  if (chips.length === 0) {
    const none = document.createElement('span');
    none.className = 'chip chip-more';
    none.textContent = 'no config';
    chips.push(none);
  }
  return chips;
}

function applyFeatureList(list) {
  if (!Array.isArray(list)) return;
  let enabled = 0;
  list.forEach(entry => {
    if (!entry || !entry.name) return;
    if (entry.enabled) enabled += 1;
    const tile = findTile(entry.name);
    if (tile) {
      const badge = tile.querySelector('.badge');
      if (badge) {
        badge.textContent = entry.enabled ? 'enabled' : 'disabled';
        badge.className = 'badge ' + (entry.enabled ? 'badge-on' : 'badge-off');
      }
      const summary = tile.querySelector('.config-summary');
      if (summary) summary.replaceChildren(...configChips(entry.config));
    }
    const combo = findCombo(entry.name);
    if (combo) {
      const badge = combo.querySelector('.badge');
      if (badge) {
        badge.textContent = entry.enabled ? 'enabled' : 'disabled';
        badge.className = 'badge ' + (entry.enabled ? 'badge-on' : 'badge-off');
      }
    }
  });
  setKpi('summary.features_total', String(list.length));
  setKpi('summary.features_enabled', String(enabled));
  setKpi('summary.features_disabled', String(list.length - enabled));
}

function applyFeatureStatus(entry) {
  if (!entry || !entry.name) return;
  const tile = findTile(entry.name);
  if (!tile) return;
  const badge = tile.querySelector('.badge');
  if (badge) {
    badge.textContent = entry.enabled ? 'enabled' : 'disabled';
    badge.className = 'badge ' + (entry.enabled ? 'badge-on' : 'badge-off');
  }
  const grid = tile.querySelector('.metric-grid');
  if (!grid) return;
  const rows = [];
  if (entry.status && typeof entry.status === 'object' && !Array.isArray(entry.status)) {
    Object.keys(entry.status).slice(0, 16).forEach(key => rows.push([key, entry.status[key]]));
  } else if (entry.status !== undefined) {
    rows.push(['status', entry.status]);
  }
  if (Array.isArray(entry.events)) rows.push(['events', entry.events.length + ' recorded']);
  if (rows.length === 0) rows.push(['status', 'idle']);
  grid.replaceChildren(...rows.map(pair =>
    metricNode(pair[0], isSecretKey(pair[0]) ? '(redacted)' : pair[1])));
}

function applyGuard(guard) {
  if (!guard || typeof guard !== 'object') return;
  Object.keys(guard).slice(0, 32).forEach(key => {
    if (guard[key] && typeof guard[key] === 'object') return;
    setKpi('guard.' + key, formatKpi(key, guard[key]));
  });
}

function applyCheckpoints(data) {
  if (!data || typeof data !== 'object') return;
  const list = Array.isArray(data.checkpoints) ? data.checkpoints : [];
  setKpi('checkpoints.count', String(list.length));
  const restore = data.restore && typeof data.restore === 'object' ? data.restore : {};
  setKpi('checkpoints.restore_pending', String(countOf(restore.pending)));
  const last = restore.last && typeof restore.last === 'object' ? restore.last : null;
  setKpi('checkpoints.restore_last',
    last ? ((last.ok ? 'ok ' : 'failed ') + summarize(last.id) + (last.detail ? ' - ' + summarize(last.detail) : '')) : 'none',
    !!(last && !last.ok));
  const fork = data.fork && typeof data.fork === 'object' ? data.fork : {};
  setKpi('checkpoints.fork_pending', String(countOf(fork.pending)));
  const rows = document.getElementById('checkpointRows');
  if (!rows) return;
  const items = list.slice(0, 8);
  if (items.length === 0) {
    const empty = document.createElement('span');
    empty.className = 'mini-empty';
    empty.textContent = 'no checkpoints';
    rows.replaceChildren(empty);
    return;
  }
  rows.replaceChildren(...items.map(cp => {
    const row = document.createElement('div');
    row.className = 'mini-row';
    const id = document.createElement('span');
    id.className = 'mini-id';
    id.textContent = summarize(cp.id);
    const meta = document.createElement('span');
    meta.className = 'mini-meta';
    meta.textContent = [cp.kind, 'pos ' + summarize(cp.token_position),
      cp.available ? 'available' : 'evicted', cp.is_persistent ? 'persistent' : '']
      .filter(Boolean).join(' - ');
    row.append(id, meta);
    return row;
  }));
}

function applyStorage(status) {
  if (!status || typeof status !== 'object') return;
  ['radix_nodes', 'radix_branches', 'trajectories', 'ledger_events',
   'embedded_chunks_cpu', 'conpty_session_count', 'skills_discovered'].forEach(key => {
    if (key in status) setKpi('status.' + key, summarize(status[key]));
  });
  if ('mcp_connected' in status) setKpi('status.mcp_connected', status.mcp_connected ? 'connected' : 'off');
  if ('extended_tools' in status) setKpi('status.extended_tools', status.extended_tools ? 'on' : 'off');
}

// 1190 - Argus / Round table panel. Built exclusively with textContent: no
// server string ever becomes markup, and a role without executed=true (a
// staged model reference) is skipped.
function argusText(value, max) {
  const text = (value === null || value === undefined) ? '' : String(value);
  return text.length > max ? text.slice(0, max) + '...' : text;
}

function applyArgus(data) {
  const holder = document.getElementById('argusSections');
  const empty = document.getElementById('argusEmpty');
  if (!holder) return;
  const roundtable = data && data.roundtable && typeof data.roundtable === 'object' ? data.roundtable : {};
  const governments = Array.isArray(roundtable.governments) ? roundtable.governments.slice(0, 6) : [];
  const nodes = [];
  governments.forEach(section => {
    if (!section || typeof section !== 'object') return;
    const roles = Array.isArray(section.roles) ? section.roles.slice(0, 8) : [];
    const cards = [];
    roles.forEach(entry => {
      if (!entry || entry.executed !== true) return;
      const card = document.createElement('div');
      card.className = 'argus-role';
      card.dataset.role = String(entry.role || 'unknown');
      const head = document.createElement('div');
      head.className = 'argus-role-head';
      const name = document.createElement('span');
      name.className = 'argus-role-name';
      name.textContent = String(entry.role || 'unknown');
      const model = document.createElement('span');
      model.className = 'argus-role-model';
      model.textContent = entry.model ? String(entry.model) : 'model n/a';
      head.append(name, model);
      const block = (label, text, max) => {
        const wrap = document.createElement('div');
        wrap.className = 'argus-block';
        const tag = document.createElement('span');
        tag.className = 'argus-label';
        tag.textContent = label;
        const pre = document.createElement('pre');
        pre.className = 'argus-text';
        pre.textContent = argusText(text, max);
        wrap.append(tag, pre);
        return wrap;
      };
      card.append(head, block('prompt', entry.prompt, 600), block('response', entry.response, 900));
      cards.push(card);
    });
    if (cards.length === 0) return;
    const gov = document.createElement('section');
    gov.className = 'argus-government';
    gov.dataset.government = String(section.government_id || 'unknown');
    const header = document.createElement('header');
    header.className = 'argus-government-head';
    const title = document.createElement('span');
    title.className = 'argus-government-name';
    title.textContent = String(section.government_name || section.government_id || 'unknown');
    header.append(title);
    const grid = document.createElement('div');
    grid.className = 'argus-role-grid';
    grid.append(...cards);
    gov.append(header, grid);
    nodes.push(gov);
  });
  holder.replaceChildren(...nodes);
  if (empty) empty.classList.toggle('hidden', nodes.length !== 0);
  applyArgusGovernments(data && data.governments);
}

// 1190 - government roster panel, rebuilt with textContent only.
function applyArgusGovernments(list) {
  const holder = document.getElementById('argusGovernmentSections');
  const empty = document.getElementById('argusGovernmentsEmpty');
  if (!holder) return;
  const entries = Array.isArray(list) ? list.slice(0, 6) : [];
  const nodes = [];
  entries.forEach(gov => {
    if (!gov || typeof gov !== 'object') return;
    const card = document.createElement('article');
    card.className = 'argus-government roster-card';
    card.dataset.government = String(gov.id || 'unknown');
    const head = document.createElement('header');
    head.className = 'argus-government-head';
    const name = document.createElement('span');
    name.className = 'argus-government-name';
    name.textContent = String(gov.name || gov.id || 'unknown');
    head.append(name);
    if (gov.vision_model) {
      const pill = document.createElement('span');
      pill.className = 'argus-pill';
      pill.textContent = 'vision reviewer ' + String(gov.vision_model);
      head.append(pill);
    }
    card.append(head);
    const grid = document.createElement('div');
    grid.className = 'roster-grid';
    const roster = gov.roster && typeof gov.roster === 'object' ? gov.roster : {};
    Object.keys(roster).slice(0, 8).forEach(roleName => {
      const seat = roster[roleName];
      const row = document.createElement('div');
      row.className = 'roster-row';
      const roleNode = document.createElement('span');
      roleNode.className = 'roster-role';
      roleNode.textContent = roleName;
      const modelNode = document.createElement('span');
      modelNode.className = 'roster-model';
      modelNode.textContent = seat && typeof seat === 'object' ? String(seat.model || '') : String(seat || '');
      const vision = !!(seat && typeof seat === 'object' && seat.vision_capable);
      const badge = document.createElement('span');
      badge.className = 'badge ' + (vision ? 'badge-vision' : 'badge-text');
      badge.textContent = vision ? 'vision' : 'text-only';
      row.append(roleNode, modelNode, badge);
      grid.append(row);
    });
    card.append(grid);
    nodes.push(card);
  });
  holder.replaceChildren(...nodes);
  if (empty) empty.classList.toggle('hidden', nodes.length !== 0);
}

async function refreshAll() {
  const started = new Date();
  const results = await Promise.allSettled([
    runtimeOp(OPS.featuresGet),
    runtimeOp(OPS.featuresStatus),
    runtimeOp(OPS.guard),
    runtimeOp(OPS.checkpoints),
    runtimeOp(OPS.argus),
    runtimeOp(OPS.status)
  ]);
  let errors = 0;
  if (results[0].status === 'fulfilled') applyFeatureList(results[0].value.features);
  else errors += 1;
  if (results[1].status === 'fulfilled') (results[1].value.features || []).forEach(applyFeatureStatus);
  else errors += 1;
  if (results[2].status === 'fulfilled') applyGuard(results[2].value);
  else errors += 1;
  if (results[3].status === 'fulfilled') applyCheckpoints(results[3].value);
  else errors += 1;
  if (results[4].status === 'fulfilled') applyArgus(results[4].value);
  else errors += 1;
  if (results[5].status === 'fulfilled') applyStorage(results[5].value);
  else errors += 1;
  const live = document.getElementById('liveState');
  if (live) {
    live.textContent = errors === 0 ? 'live' : (errors + ' op(s) failed');
    live.classList.toggle('pill-error', errors !== 0);
  }
  const stamp = document.getElementById('lastRefresh');
  if (stamp) stamp.textContent = started.toLocaleTimeString();
  if (errors > 0) setFlash(errors + ' runtime op(s) failed', true);
}

document.querySelectorAll('[data-stage-toggle]').forEach(button => {
  button.addEventListener('click', () => stageToggle(button.dataset.stageToggle));
});
document.querySelectorAll('[data-stage-config]').forEach(button => {
  button.addEventListener('click', () => stageConfig(button.dataset.stageConfig));
});
const restoreButton = document.querySelector('[data-stage-restore]');
if (restoreButton) restoreButton.addEventListener('click', stageRestore);
const scanButton = document.querySelector('[data-index-scan]');
if (scanButton) scanButton.addEventListener('click', async () => {
  const out = document.getElementById('indexScanResult');
  scanButton.disabled = true;
  if (out) out.textContent = 'scanning...';
  try {
    const result = await runtimeOp('runtime.index.scan');
    if (out) out.textContent = 'scanned ' + summarize(result && result.files_scanned) + ' files, ' +
      summarize(result && result.chunks_total) + ' chunks';
  } catch (error) {
    if (out) out.textContent = 'scan failed: ' + error.message;
  } finally {
    scanButton.disabled = false;
  }
});
const refreshButton = document.getElementById('refreshBtn');
if (refreshButton) refreshButton.addEventListener('click', () => refreshAll());

if (BOOT_SNAPSHOT && typeof BOOT_SNAPSHOT === 'object') applyGuard(BOOT_SNAPSHOT.guard || {});
refreshAll();
setInterval(refreshAll, 5000);
</script>
</body>
</html>)HTML";
    return html;
}

} // namespace server_runtime_dashboard
