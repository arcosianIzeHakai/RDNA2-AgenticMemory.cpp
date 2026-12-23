// 1225 glass-box UI: registry-driven glass tiles, escaped server data and
// confirm-gated mutations through the existing runtime op envelope.
// Header-only renderer, no model, no GPU, no HTTP server.
#include "server-runtime-dashboard.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_runtime_dashboard;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static bool has(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

int main() {
    try {
        const nlohmann::json snapshot = {
            {"model_path", "D:/models/demo.gguf"},
            {"model_size_bytes", 123456789},
            {"n_ctx", 8192},
            {"n_slots", 2},
            {"speculative_type", "none"},
            {"checkpoint_min_step", 256},
            {"n_ctx_checkpoints", 4},
            {"guard", {
                {"available_phys_bytes", 987654321},
                {"runtime_budget_bytes", 555555555},
                {"commit_headroom_bytes", 444444444},
                {"hysteresis_active", false},
                {"decision_count", 7},
                {"non_runtime_advisory_exceeded", false},
            }},
            // 1191 - the bounded Argus / Round table view the hub embeds from
            // the durable mission records. The engineer card is a staged
            // reference (executed=false) and the roster is never rendered.
            {"mcp", {
                {"server_count", 1},
                {"servers", nlohmann::json::array({
                    {{"name", "<img src=x onerror=alert(5)>"}, {"state", "running"}},
                })},
                {"native_host", {{"server_count", 0}, {"servers", nlohmann::json::array()}}},
                {"canonical_schemas", {{"tool_count", 2}}},
                {"native_server", {{"initialized", true}, {"ready", false}}},
            }},
            // 1225 - the indexing, injection and archive panels read live
            // runtime counters; every value is still escaped and bounded.
            {"index", {
                {"files", 12},
                {"embedded_chunks", 34},
                {"manifest_bytes", 4096},
                {"watcher_running", true},
                {"watcher_changes", 5},
                {"watcher_suppressed", 2},
            }},
            {"injection", {
                {"taint_tracking", {{"status", "3 snippets quarantined"}}},
                {"hidden_state_probes", {{"status", "<script>alert(8)</script>"}}},
                {"argument_domain", {{"status", "ok"}}},
            }},
            {"archive", {
                {"ledger_events", 42},
                {"ledger_persistent", true},
                {"ledger_head", "abcdef0123456789"},
                {"data_dir", "D:/runtime-data"},
            }},
            // 1225 - memory, models and skills panels read bounded live state;
            // the hostile catalog name must be escaped like every other value.
            {"memory", {
                {"store_open", true},
                {"checkpoints", 6},
                {"experience_durable", true},
                {"self_quiz", {{"items", 3}, {"asked", 3}, {"pass_rate", 0.333}}},
            }},
            {"models", {
                {"resident", nlohmann::json::array({"qwen-small", "nemotron-mid"})},
                {"media_cache", {{"entries", 4}, {"hits", 9}, {"misses", 2}, {"stores", 4}}},
                {"cpu_workers", {{"embedding", {{"loaded", true}}},
                                 {"reranker", {{"loaded", false}}},
                                 {"small_reasoning", {{"loaded", true}}}}},
            }},
            {"skills", {
                {"catalog", nlohmann::json::array({"slice-model", "ui-demo", "update-fusion-table",
                                                   "<img src=x onerror=alert(11)>"})},
                {"router", "embedding"},
            }},
            {"argus", {
                {"governments", nlohmann::json::array({
                    {
                        {"id", "council"},
                        {"name", "Council"},
                        {"vision_model", "vision-r"},
                        {"slots", nlohmann::json::array({
                            {{"kind", "wildcard"}, {"owner", "manager"}},
                            {{"kind", "military"}, {"owner", "planner"}},
                        })},
                        {"roster", {
                            {"manager", {{"model", "qwen-small"}, {"vision_capable", true}}},
                            {"planner", {{"model", "<img src=x onerror=alert(9)>"}, {"vision_capable", false}}},
                        }},
                    },
                })},
                {"roundtable", {
                    {"governments", nlohmann::json::array({
                        {
                            {"run_id", "run-1"},
                            {"mission_id", "mission-3"},
                            {"government_id", "council"},
                            {"government_name", "Council"},
                            {"state", "completed"},
                            {"roles", nlohmann::json::array({
                                {{"role", "manager"}, {"model", "qwen-small"},
                                 {"prompt", "ARGUS_PROMPT_ONE <script>alert(7)</script>"},
                                 {"response", "ARGUS_RESPONSE_ONE <b>bold</b>"},
                                 {"vision_capable", true}, {"handoff", false},
                                 {"ok", true}, {"executed", true}},
                                {{"role", "planner"}, {"model", "nemotron-mid"},
                                 {"prompt", std::string(4000, 'Z')},
                                 {"response", "second response"},
                                 {"vision_capable", false}, {"handoff", true},
                                 {"ok", true}, {"executed", true}},
                            })},
                        },
                    })},
                    {"truncated", false},
                }},
            }},
        };

        nlohmann::json features = nlohmann::json::array();
        features.push_back({
            {"name", "alpha_feature"},
            {"description", "enabled fixture"},
            {"icon", "search"},
            {"enabled", true},
            {"config", {{"threshold", 3}, {"mode", "safe"}, {"api_key", "sk-live-dashboard-secret"}}},
            {"status", {{"runs", 5}, {"last_error", ""}}},
            {"events", nlohmann::json::array({nlohmann::json::object()})},
        });
        features.push_back({
            {"name", "<script>alert(1)</script>"},
            {"description", "<b>bold</b> description"},
            {"icon", "<svg onload=alert(4)>"},
            {"enabled", true},
            {"config", {{"label", "<img src=x onerror=alert(2)>"}}},
            {"status", {{"last_error", "<script>alert(3)</script>"}}},
        });
        features.push_back({
            {"name", "beta_disabled"},
            {"description", "disabled fixture"},
            {"enabled", false},
            {"config", {{"mode", "off"}}},
            {"status", {{"skipped", 2}}},
        });
        // Agent/council subsystems are ordinary registry entries: they appear
        // because the fixture registers them, not because the dashboard knows
        // their names.
        features.push_back({{"name", "round_table"}, {"icon", "table"}, {"enabled", true}, {"config", {{"roles", 3}}}});
        features.push_back({{"name", "board_of_directors"}, {"enabled", true}, {"config", {{"members", 3}}}});
        features.push_back({{"name", "argus"}, {"icon", "argus"}, {"enabled", false}, {"config", nlohmann::json::object()}});
        // Bounded config: 40 fields render 32 chips plus a "+8 more" marker.
        nlohmann::json many = nlohmann::json::object();
        for (int i = 0; i < 40; ++i) many["field_" + std::to_string(i)] = i;
        features.push_back({{"name", "bounded_feature"}, {"enabled", true}, {"config", many}});
        // Bounded status: a long value is clipped instead of embedded whole.
        features.push_back({
            {"name", "long_status"},
            {"enabled", true},
            {"config", nlohmann::json::object()},
            {"status", {{"blob", std::string(5000, 'A')}}},
        });
        // Over-long config strings are shown read-only: an input would truncate
        // them and staging would submit a different value than the one shown.
        features.push_back({{"name", "long_config"}, {"enabled", true},
                {"config", {{"note", std::string(400, 'B')}}}});

        const std::string html = render_html(snapshot, features);

        // Every fixture feature is a tile, generated from the registry data.
        for (const char * name : {"alpha_feature", "beta_disabled", "round_table", "board_of_directors",
                                  "argus", "bounded_feature", "long_status"}) {
            CHECK(has(html, std::string("data-feature=\"") + name + "\""));
        }
        CHECK(has(html, "data-feature=\"&lt;script&gt;alert(1)&lt;/script&gt;\""));

        // Server strings are escaped: no raw HTML from a feature name, config
        // value or last error survives into the document.
        CHECK(!has(html, "<script>alert(1)</script>"));
        CHECK(has(html, "&lt;script&gt;alert(1)&lt;/script&gt;"));
        CHECK(!has(html, "<img src=x onerror=alert(2)>"));
        CHECK(has(html, "&lt;img src=x onerror=alert(2)&gt;"));
        CHECK(!has(html, "<script>alert(3)</script>"));
        CHECK(!has(html, "<b>bold</b>"));

        // Secret-looking config never reaches the page.
        CHECK(!has(html, "sk-live-dashboard-secret"));
        CHECK(has(html, "(redacted)"));

        // Lists and tables are bounded.
        CHECK(has(html, "+8 more"));
        CHECK(!has(html, std::string(2000, 'A')));
        CHECK(!has(html, "data-config-key=\"note\""));

        // The frosted-glass tile structure exists, with both badges.
        CHECK(has(html, "class=\"glass-tile"));
        CHECK(has(html, "tile-grid"));
        CHECK(has(html, "badge-on"));
        CHECK(has(html, "badge-off"));
        CHECK(has(html, "metric-grid"));
        CHECK(has(html, "config-fields"));
        CHECK(has(html, "confirm-row"));
        CHECK(has(html, "data-stage-toggle="));
        CHECK(has(html, "data-stage-config="));
        CHECK(has(html, "data-confirm="));

        // Runtime subsystem panels are present.
        CHECK(has(html, "data-panel=\"guard\""));
        CHECK(has(html, "data-panel=\"checkpoints\""));
        CHECK(has(html, "data-panel=\"storage\""));
        CHECK(has(html, "data-panel=\"argus\""));
        CHECK(has(html, "data-panel=\"mcp\""));
        CHECK(has(html, "Argus / Round table"));
        CHECK(has(html, "MCP host &amp; server"));

        // 1225 - indexing (with its one interactive op), injection and archive
        // panels are wired to snapshot data, escaped like every other panel.
        CHECK(has(html, "data-panel=\"index\""));
        CHECK(has(html, "data-panel=\"injection\""));
        CHECK(has(html, "data-panel=\"archive\""));
        CHECK(has(html, "data-index-scan"));
        CHECK(has(html, "runtime.index.scan"));
        CHECK(has(html, "indexed files"));
        CHECK(has(html, "3 snippets quarantined"));
        CHECK(!has(html, "<script>alert(8)</script>"));
        CHECK(has(html, "&lt;script&gt;alert(8)&lt;/script&gt;"));
        CHECK(has(html, "abcdef0123456789"));
        CHECK(has(html, "D:/runtime-data"));

        // 1225 - memory, model and skill panels are wired to the same bounded,
        // escaped live state as the other subsystem panels.
        CHECK(has(html, "data-panel=\"memory\""));
        CHECK(has(html, "data-panel=\"models\""));
        CHECK(has(html, "data-panel=\"skills\""));
        CHECK(has(html, "Memory &amp; checkpoints"));
        CHECK(has(html, "Models &amp; media"));
        CHECK(has(html, "Skills &amp; routing"));
        CHECK(has(html, "KV checkpoints"));
        CHECK(has(html, "self-quiz pass rate"));
        CHECK(has(html, "qwen-small, nemotron-mid"));
        CHECK(has(html, "media hits"));
        CHECK(has(html, "small_reasoning"));
        CHECK(has(html, "slice-model, ui-demo, update-fusion-table"));
        CHECK(!has(html, "<img src=x onerror=alert(11)>"));
        CHECK(has(html, "&lt;img src=x onerror=alert(11)&gt;"));

        // Every feature renders an icon and its explanation. Icons are a
        // whitelisted id mapped to fixed SVG, descriptions are escaped text.
        auto section_of = [&html](const std::string & marker, const std::string & end_marker) {
            const std::size_t at = html.find(marker);
            if (at == std::string::npos) return std::string();
            const std::size_t end = html.find(end_marker, at);
            return html.substr(at, end == std::string::npos ? std::string::npos : end - at);
        };
        for (const char * feature : {"alpha_feature", "beta_disabled", "round_table", "argus",
                                     "long_status", "bounded_feature"}) {
            const std::string tile = section_of(std::string("data-feature=\"") + feature + "\"", "</article>");
            CHECK(!tile.empty());
            CHECK(has(tile, "class=\"tile-icon\""));
            CHECK(has(tile, "<svg"));
        }
        CHECK(has(section_of("data-feature=\"alpha_feature\"", "</article>"), "enabled fixture"));
        // A feature without a description gets the neutral fallback, never a blank.
        CHECK(has(section_of("data-feature=\"round_table\"", "</article>"), "no description"));
        {
            // A hostile icon id is never echoed: the fixed default icon renders.
            const std::string tile = section_of(
                    "data-feature=\"&lt;script&gt;alert(1)&lt;/script&gt;\"", "</article>");
            CHECK(!tile.empty());
            CHECK(has(tile, "class=\"tile-icon\""));
            CHECK(!has(tile, "<svg onload"));
            CHECK(has(tile, "&lt;b&gt;bold&lt;/b&gt; description"));
        }
        {
            // Configuration combo panel: icon and explanation in each combo.
            const std::string combo = section_of("data-config-feature=\"alpha_feature\"", "config-fields");
            CHECK(!combo.empty());
            CHECK(has(combo, "class=\"tile-icon\""));
            CHECK(has(combo, "enabled fixture"));
        }
        {
            // MCP panel: bounded counts and escaped server names.
            const std::string panel = section_of("data-panel=\"mcp\"", "</article>");
            CHECK(!panel.empty());
            CHECK(has(panel, "class=\"tile-icon\""));
            CHECK(has(panel, "canonical tools"));
            CHECK(!has(panel, "<img src=x onerror=alert(5)>"));
            CHECK(has(panel, "&lt;img src=x onerror=alert(5)&gt;"));
        }
        CHECK(has(section_of("data-panel=\"argus\"", "</article>"), "class=\"tile-icon\""));

        // 1191 - every executed role's exact prompt and response are shown
        // with its role, government and model.
        CHECK(has(html, "ARGUS_PROMPT_ONE"));
        CHECK(has(html, "ARGUS_RESPONSE_ONE"));
        CHECK(has(html, "data-role=\"manager\""));
        CHECK(has(html, "data-role=\"planner\""));
        CHECK(has(html, "data-government=\"council\""));
        CHECK(has(html, "qwen-small"));
        CHECK(has(html, "nemotron-mid"));
        // Vision is a badge, not a warning: vision-capable seats say "vision",
        // the rest say "text-only" (the default).
        CHECK(has(html, "badge-vision"));
        CHECK(has(html, "badge-text"));
        CHECK(has(html, ">vision<"));
        CHECK(has(html, ">text-only<"));
        // The government roster panel shows seats and the designated reviewer.
        CHECK(has(html, "data-panel=\"argus-governments\""));
        CHECK(has(html, "Government roster"));
        CHECK(has(html, "vision reviewer vision-r"));
        CHECK(!has(html, "<img src=x onerror=alert(9)>"));
        CHECK(has(html, "&lt;img src=x onerror=alert(9)&gt;"));
        // HTML in a prompt/response is escaped, never embedded.
        CHECK(!has(html, "<script>alert(7)</script>"));
        CHECK(has(html, "&lt;script&gt;alert(7)&lt;/script&gt;"));
        CHECK(!has(html, "<b>bold</b>"));
        CHECK(has(html, "&lt;b&gt;bold&lt;/b&gt;"));
        // Long prompts are clipped with a marker.
        CHECK(!has(html, std::string(700, 'Z')));
        CHECK(has(html, std::string(600, 'Z') + "..."));

        // A staged model reference never reaches the panel: a roster entry and
        // a role that did not execute are both invisible.
        const nlohmann::json staged = {
            {"roundtable", {{"governments", nlohmann::json::array({
                {
                    {"government_id", "staged-gov"},
                    {"government_name", "Staged"},
                    {"roster", {{"manager", "staged-model-never-ran"}}},
                    {"roles", nlohmann::json::array({
                        {{"role", "engineer"}, {"model", "staged-model-never-ran"},
                         {"prompt", "staged prompt"}, {"response", "staged response"},
                         {"executed", false}},
                        {{"role", "manager"}, {"model", "real-model"},
                         {"prompt", "real prompt"}, {"response", "real response"},
                         {"executed", true}},
                    })},
                },
            })}}},
        };
        const std::string staged_tile = argus_visibility_tile_html(staged);
        CHECK(!has(staged_tile, "staged-model-never-ran"));
        CHECK(!has(staged_tile, "staged prompt"));
        CHECK(!has(staged_tile, "staged response"));
        CHECK(has(staged_tile, "real prompt"));
        CHECK(has(staged_tile, "real response"));

        // The empty state is honest.
        const std::string empty_html = render_html(
                nlohmann::json{{"argus", {{"roundtable", {{"governments", nlohmann::json::array()}}}}}},
                nlohmann::json::array());
        CHECK(has(empty_html, "data-panel=\"argus\""));
        CHECK(has(empty_html, "no missions yet"));

        // Mutations use the existing POST /v1/runtime op envelope only.
        CHECK(has(html, "runtime.features.post"));
        CHECK(has(html, "runtime.features.status.get"));
        CHECK(has(html, "fetch('/v1/runtime'"));
        CHECK(has(html, "JSON.stringify({op: op, params: params || {}})"));

        std::cout << "PASS runtime_dashboard checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL runtime_dashboard checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
