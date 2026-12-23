#include "server-feature-registry.h"

#include <iostream>
#include <stdexcept>

using namespace server_feature_registry;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::string validate(const json & config) {
    for (auto it = config.begin(); it != config.end(); ++it) {
        if (it.key() == "threshold") {
            if (!it.value().is_number()) return "threshold must be a number";
            if (it.value().get<double>() < 0 || it.value().get<double>() > 10) return "threshold is out of range";
        } else if (it.key() != "mode") {
            return "unknown field: " + it.key();
        }
    }
    return {};
}

// 1224 - a feature module written against the stable C ABI. It registers one
// feature in its own namespace and tries to escape it.
static int g_module_inits = 0;
static int g_module_shutdowns = 0;
static int g_module_denied_register = 0;
static int g_module_denied_event = 0;

static int test_module_init(const feature_module_host * host) {
    ++g_module_inits;
    if (!host || host->abi_version != feature_module_abi_version) return 1;
    if (host->register_feature(host->context, "demo-module.alpha", "alpha feature", "table", 1) != 0) return 2;
    if (host->emit_event(host->context, "demo-module.alpha", "loaded", "{\"n\":1}") != 0) return 3;
    g_module_denied_register =
            host->register_feature(host->context, "other.beta", "beta", "", 0) != 0 ? 1 : 0;
    g_module_denied_event = host->emit_event(host->context, "demo", "spoofed", "{}") != 0 ? 1 : 0;
    return 0;
}

static int test_module_shutdown() {
    ++g_module_shutdowns;
    return 0;
}

int main() {
    try {
        registry r;
        definition def;
        def.name = "demo";
        def.description = "demo feature";
        def.icon = "table";
        def.enabled = false;
        def.config = {{"threshold", 2.0}, {"mode", "safe"}};
        def.validate = validate;

        CHECK(r.add(def));
        CHECK(!r.add(def)); // duplicate rejected
        CHECK(r.exists("demo"));
        CHECK(r.names().size() == 1);
        CHECK(!r.exists("missing"));

        json listed = r.list();
        CHECK(listed.is_array() && listed.size() == 1);
        CHECK(listed[0]["name"] == "demo");
        CHECK(listed[0]["icon"] == "table");
        CHECK(listed[0]["description"] == "demo feature");
        CHECK(listed[0]["enabled"] == false);

        // Icons are a fixed whitelist: arbitrary markup or an over-long id is
        // dropped, never stored. The dashboard then renders its default icon.
        definition hostile;
        hostile.name = "hostile";
        hostile.icon = "<script>alert(1)</script>";
        CHECK(r.add(hostile));
        json hostile_json;
        CHECK(r.get("hostile", hostile_json));
        CHECK(hostile_json["icon"] == "");
        CHECK(hostile_json["description"] == "");
        definition overlong;
        overlong.name = "overlong";
        overlong.icon = std::string(registry::max_icon_bytes + 1, 'x');
        CHECK(r.add(overlong));
        json overlong_json;
        CHECK(r.get("overlong", overlong_json));
        CHECK(overlong_json["icon"] == "");
        CHECK(is_known_icon("mcp"));
        CHECK(!is_known_icon("<b>"));
        for (const auto & icon : feature_icons()) {
            definition d;
            d.name = "icon-" + icon;
            d.icon = icon;
            CHECK(r.add(d));
        }


        std::string error;
        CHECK((r.patch("demo", {{"enabled", true}, {"threshold", 3.5}}, error)));
        CHECK(error.empty());
        CHECK(r.is_enabled("demo"));
        CHECK(r.config("demo")["threshold"].get<double>() == 3.5);
        CHECK(r.config("demo")["mode"] == "safe"); // untouched fields survive

        // Rejected patches change nothing.
        CHECK((!r.patch("demo", {{"threshold", 99.0}}, error)));
        CHECK(!error.empty());
        CHECK(r.config("demo")["threshold"].get<double>() == 3.5);
        CHECK((!r.patch("demo", {{"unknown", 1}}, error)));
        CHECK((!r.patch("demo", {{"enabled", "yes"}}, error)));
        CHECK((!r.patch("missing", {{"enabled", true}}, error)));

        r.set_status("demo", {{"state", "idle"}, {"count", 3}});
        CHECK(r.status("demo")["status"]["count"] == 3);
        CHECK(r.status("demo")["enabled"] == true);

        // Event ring is bounded.
        for (int i = 0; i < 40; ++i) r.record_event("demo", "tick", {{"i", i}});
        const auto events = r.status("demo")["events"];
        CHECK(events.size() == registry::max_events);
        CHECK(events.back()["detail"]["i"] == 39);
        CHECK(events.front()["detail"]["i"] == 40 - 32);

        json got;
        CHECK(r.get("demo", got));
        CHECK(got["config"]["mode"] == "safe");
        CHECK(!r.get("missing", got));

        // 1224 - versioned C-ABI feature modules: ABI check, namespace
        // isolation, lifecycle and unload.
        module_host modules(r);
        feature_module_descriptor descriptor{};
        descriptor.abi_version = feature_module_abi_version;
        descriptor.name = "demo-module";
        descriptor.version = "1.2.3";
        descriptor.init = test_module_init;
        descriptor.shutdown = test_module_shutdown;
        CHECK(modules.load(&descriptor, error));
        CHECK(g_module_inits == 1);
        CHECK(r.exists("demo-module.alpha"));
        CHECK(g_module_denied_register == 1); // foreign namespace refused
        CHECK(g_module_denied_event == 1);    // foreign feature's event refused
        CHECK(modules.status().at("modules").at(0).at("version") == "1.2.3");
        CHECK(r.status("demo-module.alpha").at("events").size() == 1);
        // A module cannot be loaded twice.
        CHECK(!modules.load(&descriptor, error));
        // An unsupported ABI is refused before init runs.
        feature_module_descriptor future = descriptor;
        future.name = "future-module";
        future.abi_version = feature_module_abi_version + 1;
        const int inits_before = g_module_inits;
        CHECK(!modules.load(&future, error));
        CHECK(g_module_inits == inits_before);
        CHECK(error.find("ABI") != std::string::npos);
        // Unload calls shutdown once and removes only the module's features.
        CHECK(modules.unload("demo-module", error));
        CHECK(g_module_shutdowns == 1);
        CHECK(!r.exists("demo-module.alpha"));
        CHECK(r.exists("demo")); // an unrelated feature survives
        CHECK(!modules.unload("demo-module", error));

        std::cout << "PASS feature_registry checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL feature_registry checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
