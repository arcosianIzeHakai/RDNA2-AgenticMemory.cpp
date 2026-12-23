// 1191 - Argus governments and multi-government round-table sweeps: durable
// user-defined cabinets, presets, validation, shared-model accounting, sweep
// event order through the loader/query seam, failure policy, the one-GPU-model
// residency rule, abort and durable partial answers. Model-free: the sweep
// backend is scripted and never loads a real model.
#include "server-argus.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_argus;
namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

government make_government(const std::string & id, const std::string & name,
        std::vector<slot> slots, std::map<role, roster_entry> roster,
        nlohmann::json agendas = nlohmann::json::object()) {
    government out;
    out.id = id;
    out.name = name;
    out.slots = std::move(slots);
    out.roster = std::move(roster);
    out.agendas = std::move(agendas);
    return out;
}

void set_roster(runtime & rt, const std::string & id, const std::map<role, std::string> & roster) {
    government gov;
    CHECK(rt.get_government(id, gov));
    gov.roster.clear();
    for (const auto & entry : roster) gov.roster[entry.first] = roster_entry{entry.second, false};
    CHECK(rt.government_update(role::manager, gov).ok);
}

void set_seats(runtime & rt, const std::string & id, const std::map<role, roster_entry> & roster,
        const std::string & vision_model = std::string()) {
    government gov;
    CHECK(rt.get_government(id, gov));
    gov.roster = roster;
    gov.vision_model = vision_model;
    CHECK(rt.government_update(role::manager, gov).ok);
}

void script_all_roles(scripted_sweep_backend & backend) {
    for (role actor : {role::manager, role::planner, role::engineer, role::reviewer}) {
        backend.set_answer(actor, std::string(role_name(actor)) + " answer", 2);
    }
}

void test_presets_and_validation(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));

    const auto presets = rt.governments();
    CHECK(presets.size() == 3);
    bool council = false, triumvirate = false, autocracy = false;
    for (const auto & gov : presets) {
        std::string why;
        CHECK(validate_government(gov, why));
        if (gov.id == "council") { council = true; CHECK(gov.slots.size() == 4); CHECK(gov.roster.size() == 4); }
        if (gov.id == "triumvirate") { triumvirate = true; CHECK(gov.slots.size() == 3); CHECK(gov.roster.count(role::manager) == 1); }
        if (gov.id == "autocracy") { autocracy = true; CHECK(gov.slots.size() == 1); CHECK(gov.slots[0].kind == slot_kind::wildcard); CHECK(gov.slots[0].owner == role::manager); }
    }
    CHECK(council && triumvirate && autocracy);

    government base;
    CHECK(rt.get_government("council", base));

    government bad = base;
    bad.roster.erase(role::manager);
    CHECK(!validate_government(bad, error) && contains(error, "manager"));

    bad = base;
    bad.slots[1].kind = bad.slots[0].kind;
    CHECK(!validate_government(bad, error) && contains(error, "duplicate slot kind"));

    bad = base;
    bad.roster.erase(role::planner);
    CHECK(!validate_government(bad, error) && contains(error, "no roster entry"));

    bad = base;
    bad.roster[role::planner] = roster_entry{"", false};
    CHECK(!validate_government(bad, error) && contains(error, "non-empty model id"));

    bad = base;
    bad.slots.push_back({slot_kind::wildcard, role::reviewer});
    CHECK(!validate_government(bad, error));

    bad = base;
    bad.slots[1].owner = role::manager;
    CHECK(!validate_government(bad, error) && contains(error, "manager"));

    bad = base;
    bad.agendas["emperor"] = "rule everything";
    CHECK(!validate_government(bad, error) && contains(error, "agenda"));

    // Vision is optional and defaults to false; a configured vision model must
    // be one of the roster references.
    government vision = base;
    vision.vision_model = "ghost-model";
    CHECK(!validate_government(vision, error) && contains(error, "vision_model"));
    vision.vision_model = vision.roster.at(role::manager).model;
    CHECK(validate_government(vision, error));
    government no_vision = base;
    no_vision.vision_model.clear();
    CHECK(validate_government(no_vision, error));

    // v1 roster entries (plain strings) parse as text-only seats.
    government legacy;
    CHECK(government_from_json({
        {"id", "legacy"}, {"name", "Legacy"},
        {"slots", nlohmann::json::array({{{"kind", "wildcard"}, {"owner", "manager"}}})},
        {"roster", {{"manager", "legacy-model"}}},
    }, legacy, error));
    CHECK(legacy.roster.at(role::manager).model == "legacy-model");
    CHECK(!legacy.roster.at(role::manager).vision_capable);
    CHECK(legacy.vision_model.empty());

    // Role ownership: only the manager mutates the registry.
    const auto planner_create = rt.government_create(role::planner, base);
    CHECK(!planner_create.ok && planner_create.refused && contains(planner_create.reason, "planner"));
    const auto planner_delete = rt.government_delete(role::planner, "council");
    CHECK(!planner_delete.ok && planner_delete.refused);

    std::cout << "[ok] presets and government validation\n";
}

void test_crud_and_persistence(const std::string & dir) {
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir, &error));
        government custom = make_government("custom-a", "Custom A",
                {{slot_kind::wildcard, role::manager}, {slot_kind::military, role::planner}},
                {{role::manager, {"model-m", false}}, {role::planner, {"model-p", false}}},
                {{"manager", "lead the mission"}, {"planner", "plan the work"}});
        CHECK(rt.government_create(role::manager, custom).ok);
        CHECK(!rt.government_create(role::manager, custom).ok); // duplicate id

        custom.name = "Custom A renamed";
        custom.agendas["engineer"] = "an unslotted agenda is allowed";
        custom.roster[role::engineer] = roster_entry{"model-e", true};
        custom.vision_model = "model-e";
        CHECK(rt.government_update(role::manager, custom).ok);

        CHECK(rt.government_clone(role::manager, "custom-a", "custom-b", "Custom B").ok);
        government cloned;
        CHECK(rt.get_government("custom-b", cloned));
        CHECK(cloned.name == "Custom B" && cloned.roster.at(role::planner).model == "model-p");

        CHECK(rt.government_delete(role::manager, "triumvirate").ok);
        CHECK(!rt.government_delete(role::manager, "triumvirate").ok);

        const auto json = rt.government_json("custom-a");
        CHECK(json.value("ok", false));
        CHECK(json.at("plan").size() == 2);
        CHECK(json.at("plan")[0].at("role") == "manager");
    }
    // Fresh runtime instance: the registry replays from the journal.
    runtime reopened;
    std::string error;
    CHECK(reopened.open(dir, &error));
    government got;
    CHECK(reopened.get_government("custom-a", got));
    CHECK(got.name == "Custom A renamed");
    CHECK(got.roster.at(role::engineer).model == "model-e");
    CHECK(got.roster.at(role::engineer).vision_capable);
    CHECK(got.vision_model == "model-e");
    CHECK(got.created_unix_ms <= got.updated_unix_ms);
    CHECK(reopened.get_government("custom-b", got));
    CHECK(!reopened.get_government("triumvirate", got)); // a deleted preset stays deleted
    CHECK(reopened.governments().size() == 4);            // council, autocracy, custom-a, custom-b

    std::cout << "[ok] government CRUD and durable reload\n";
}

void test_shared_models_and_accounting(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    set_roster(rt, "council", {{role::manager, "shared-small"}, {role::planner, "shared-small"},
            {role::engineer, "shared-small"}, {role::reviewer, "shared-small"}});
    set_roster(rt, "triumvirate", {{role::manager, "shared-small"}, {role::planner, "shared-mid"},
            {role::engineer, "shared-small"}, {role::reviewer, "shared-mid"}});
    set_roster(rt, "autocracy", {{role::manager, "shared-small"}});

    std::vector<government> selected;
    for (const char * id : {"council", "triumvirate", "autocracy"}) {
        government gov;
        CHECK(rt.get_government(id, gov));
        selected.push_back(gov);
    }
    const auto models = distinct_models(selected);
    CHECK(models.size() == 2); // eight role references, two distinct models
    CHECK(models[0] == "shared-small" && models[1] == "shared-mid");

    scripted_sweep_backend backend;
    script_all_roles(backend);
    rt.set_sweep_backend(&backend);
    sweep_options options;
    options.max_governments = 3;
    const auto run = rt.run_start(role::manager, "shared model sweep",
            {"council", "triumvirate", "autocracy"}, options);
    CHECK(run.ok);
    CHECK(run.run_state == "completed");
    CHECK(backend.unavailable_checks() == 2); // one check per distinct model, never per reference
    CHECK(backend.count_prefix("load:") == 8); // council 4 + triumvirate 3 + autocracy 1

    // An actually unavailable model refuses the run before anything loads.
    scripted_sweep_backend missing;
    missing.set_unavailable({"shared-mid"});
    rt.set_sweep_backend(&missing);
    const auto refused = rt.run_start(role::manager, "missing model",
            {"council", "triumvirate"}, options);
    CHECK(!refused.ok && refused.refused && contains(refused.reason, "shared-mid"));
    CHECK(missing.events().empty());
    CHECK(!contains(refused.reason, "shared-small")); // the available shared model is not blamed

    // Bounds: duplicates and too many governments are refused by the runtime.
    rt.set_sweep_backend(&backend);
    CHECK(!rt.run_start(role::manager, "dupes", {"council", "council"}, options).ok);
    sweep_options tight;
    tight.max_governments = 1;
    CHECK(!rt.run_start(role::manager, "too many", {"council", "autocracy"}, tight).ok);
    CHECK(!rt.run_start(role::manager, "  ", {"council"}, options).ok);

    std::cout << "[ok] shared-model rosters and distinct-model accounting\n";
}

void test_sweep_event_order(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    set_roster(rt, "council", {{role::manager, "model-m"}, {role::planner, "model-p"},
            {role::engineer, "model-e"}, {role::reviewer, "model-r"}});
    set_roster(rt, "autocracy", {{role::manager, "model-m"}});

    scripted_sweep_backend backend;
    backend.set_main_model("main-model");
    backend.set_cpu_helper_model("cpu-helper");
    script_all_roles(backend);
    rt.set_sweep_backend(&backend);

    sweep_options options;
    options.max_governments = 2;
    const auto run = rt.run_start(role::manager, "sweep order prompt", {"council", "autocracy"}, options);
    CHECK(run.ok);
    CHECK(run.run_state == "completed");
    CHECK(run.run_id == "run-1");

    const std::vector<std::string> expected = {
        "main_unload:main-model",
        "load:model-m", "query:manager:model-m", "unload:model-m",
        "load:model-p", "query:planner:model-p", "unload:model-p",
        "load:model-e", "query:engineer:model-e", "unload:model-e",
        "load:model-r", "query:reviewer:model-r", "unload:model-r",
        "load:model-m", "query:manager:model-m", "unload:model-m",
        "main_restore:main-model",
    };
    CHECK(backend.events() == expected);
    CHECK(backend.count_prefix("main_unload") == 1);
    CHECK(backend.count_prefix("main_restore") == 1);
    CHECK(backend.count("unload_cpu_helper") == 0);
    CHECK(backend.count("load_cpu_helper") == 0);
    for (const auto & event : backend.events()) CHECK(event.find("cpu-helper") == std::string::npos);

    // One mission per government, linked to the campaign, with the exact role
    // prompt and answer saved durably.
    const auto missions = rt.missions();
    CHECK(missions.size() == 2);
    size_t sweep_steps = 0;
    for (const auto & record : missions) {
        CHECK(record.run_id == run.run_id);
        for (const auto & step : record.steps) {
            if (step.action != "sweep_query") continue;
            ++sweep_steps;
            CHECK(!step.model.empty());
            CHECK(!step.government_id.empty());
            CHECK(contains(step.input, "Task: sweep order prompt"));
            CHECK(contains(step.input, "Role: " + std::string(role_name(step.actor))));
            CHECK(!step.output.empty());
            CHECK(step.ok);
        }
    }
    CHECK(sweep_steps == 5); // council 4 + autocracy 1

    std::cout << "[ok] sweep event order through the loader/query seam\n";
}

void test_failure_policy(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    set_roster(rt, "council", {{role::manager, "model-m"}, {role::planner, "model-p"},
            {role::engineer, "model-e"}, {role::reviewer, "model-r"}});
    set_roster(rt, "autocracy", {{role::manager, "model-m"}});

    scripted_sweep_backend backend;
    backend.set_main_model("main-model");
    script_all_roles(backend);
    backend.set_failure(role::engineer, "engineer backend exploded");
    rt.set_sweep_backend(&backend);
    sweep_options stop;
    stop.continue_on_error = false;
    stop.max_governments = 2;
    auto run = rt.run_start(role::manager, "fail fast", {"council", "autocracy"}, stop);
    CHECK(!run.ok);
    CHECK(run.run_state == "failed");
    CHECK(backend.count_prefix("main_restore") == 1);
    CHECK(backend.count("query:reviewer:model-r") == 0);   // stopped after the failure
    CHECK(backend.count("query:manager:model-m") == 1);    // the second government never ran
    // The council mission was closed as aborted; autocracy never started.
    size_t aborted_missions = 0;
    for (const auto & mission : rt.missions()) {
        CHECK(mission.run_id == run.run_id);
        if (mission.state == mission_state::aborted) ++aborted_missions;
    }
    CHECK(rt.missions().size() == 1);
    CHECK(aborted_missions == 1);

    // continue_on_error=true keeps going: the remaining council roles and the
    // next government still run, and the run reports failure honestly.
    scripted_sweep_backend continuing;
    continuing.set_main_model("main-model");
    script_all_roles(continuing);
    continuing.set_failure(role::engineer, "engineer backend exploded");
    rt.set_sweep_backend(&continuing);
    sweep_options keep;
    keep.continue_on_error = true;
    keep.max_governments = 2;
    run = rt.run_start(role::manager, "keep going", {"council", "autocracy"}, keep);
    CHECK(!run.ok);
    CHECK(run.run_state == "failed");
    CHECK(continuing.count("query:reviewer:model-r") == 1);
    CHECK(continuing.count("query:manager:model-m") == 2); // council manager + autocracy manager
    CHECK(continuing.count_prefix("main_restore") == 1);
    // Durable answers: every successful role has a saved step, the failed one
    // is recorded as failed rather than silently dropped.
    size_t saved = 0, failed = 0;
    for (const auto & mission : rt.missions()) {
        if (mission.run_id != run.run_id) continue;
        for (const auto & step : mission.steps) {
            if (step.action != "sweep_query") continue;
            if (step.ok) ++saved; else ++failed;
        }
    }
    CHECK(saved == 4); // council manager/planner/reviewer + autocracy manager
    CHECK(failed == 1);

    std::cout << "[ok] continue_on_error true and false\n";
}

void test_residency_invariant() {
    scripted_sweep_backend backend;
    std::string error;
    // The main model is resident until it is explicitly unloaded.
    CHECK(!backend.load("model-a", error));
    CHECK(backend.unload_main(error));
    CHECK(backend.load("model-a", error));
    CHECK(!backend.load("model-b", error));
    CHECK(contains(error, "one GPU model"));
    CHECK(backend.resident_model() == "model-a");
    CHECK(!backend.unload("model-b", error)); // unload must name the resident model
    CHECK(backend.unload("model-a", error));
    CHECK(backend.resident_model().empty());
    CHECK(backend.load("model-b", error));
    CHECK(backend.unload("model-b", error));
    CHECK(backend.restore_main(error));
    CHECK(!backend.restore_main(error)); // the main model is not restored twice
    std::cout << "[ok] one-GPU-model residency invariant in the seam\n";
}

void test_abort_and_partial_answers(const std::string & dir) {
    {
        runtime rt;
        std::string error;
        CHECK(rt.open(dir, &error));
        set_roster(rt, "council", {{role::manager, "model-m"}, {role::planner, "model-p"},
                {role::engineer, "model-e"}, {role::reviewer, "model-r"}});

        scripted_sweep_backend backend;
        backend.set_main_model("main-model");
        script_all_roles(backend);
        bool aborted = false;
        backend.on_query([&](const std::string &, role actor) {
            if (aborted || actor != role::planner) return;
            aborted = true;
            const auto abort_result = rt.run_abort(role::manager, "run-1", "operator stop");
            CHECK(abort_result.ok);
        });
        rt.set_sweep_backend(&backend);

        const auto run = rt.run_start(role::manager, "abort sweep", {"council"}, sweep_options{});
        CHECK(aborted);
        CHECK(!run.ok);
        CHECK(run.run_state == "aborted");
        CHECK(backend.count_prefix("main_restore") == 1);
        CHECK(backend.count("query:engineer:model-e") == 0);
        CHECK(backend.count("query:reviewer:model-r") == 0);
        CHECK(backend.count("query:manager:model-m") == 1);
        CHECK(backend.count("query:planner:model-p") == 1);
        // A terminal run cannot be aborted again.
        CHECK(!rt.run_abort(role::manager, "run-1", "again").ok);
    }
    // The partial sweep left answers for every completed role.
    runtime reopened;
    std::string error;
    CHECK(reopened.open(dir, &error));
    sweep_run run;
    CHECK(reopened.get_run("run-1", run));
    CHECK(run.state == run_state::aborted);
    CHECK(run.main_unloaded && run.main_restored);
    size_t answers = 0;
    for (const auto & mission : reopened.missions()) {
        if (mission.run_id != "run-1") continue;
        for (const auto & step : mission.steps) {
            if (step.action == "sweep_query" && step.ok) ++answers;
        }
    }
    CHECK(answers == 2); // manager and planner completed before the abort

    std::cout << "[ok] abort mid-sweep and durable partial answers\n";
}

void test_run_status_and_visibility(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    set_roster(rt, "autocracy", {{role::manager, "model-m"}});

    scripted_sweep_backend backend;
    backend.set_main_model("main-model");
    script_all_roles(backend);
    rt.set_sweep_backend(&backend);
    CHECK(rt.run_start(role::manager, "status prompt", {"autocracy"}, sweep_options{}).ok);

    const auto status = rt.status_json();
    CHECK(status.at("counts").at("governments").get<size_t>() == 3);
    CHECK(status.at("counts").at("runs").get<size_t>() == 1);
    CHECK(status.at("counts").at("active_runs").get<size_t>() == 0);

    const auto & visibility = status.at("roundtable");
    CHECK(visibility.at("governments").size() == 1);
    const auto & section = visibility.at("governments")[0];
    CHECK(section.at("government_id") == "autocracy");
    CHECK(section.at("government_name") == "Autocracy");
    CHECK(section.at("run_id") == "run-1");
    CHECK(section.at("roles").size() == 1);
    const auto & card = section.at("roles")[0];
    CHECK(card.at("role") == "manager");
    CHECK(card.at("model") == "model-m");
    CHECK(card.at("executed") == true);
    CHECK(card.at("response") == "manager answer");
    CHECK(contains(card.at("prompt").get<std::string>(), "Task: status prompt"));

    const auto run = rt.run_json("run-1");
    CHECK(run.value("ok", false));
    CHECK(run.at("state") == "completed");
    CHECK(run.at("governments").size() == 1);
    CHECK(run.at("governments")[0].at("roles").size() == 1);
    CHECK(run.at("governments")[0].at("roles")[0].at("role") == "manager");
    CHECK(run.at("main_error").get<std::string>().empty());
    CHECK(run.at("main_unloaded") == true && run.at("main_restored") == true);
    CHECK(!rt.run_json("run-404").value("ok", true));

    std::cout << "[ok] run status and bounded visibility\n";
}

sweep_image test_image() {
    sweep_image image;
    image.path = "fixture.png";
    image.media_type = "image/png";
    image.bytes = 1234;
    image.sha256 = std::string(64, 'a');
    return image;
}

void test_vision_handoff(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    set_seats(rt, "council", {
        {role::manager, {"model-m", false}},
        {role::planner, {"model-p", false}},
        {role::engineer, {"model-e", false}},
        {role::reviewer, {"vision-r", true}},
    }, "vision-r");

    scripted_sweep_backend backend;
    backend.set_main_model("main-model");
    script_all_roles(backend);
    backend.set_vision_capable({"vision-r"});
    backend.set_image_answer("the image shows a red square", 4);
    rt.set_sweep_backend(&backend);

    const auto run = rt.run_start(role::manager, "describe the image", {"council"},
            sweep_options{}, test_image());
    CHECK(run.ok);
    CHECK(backend.count_prefix("main_unload") == 1);
    CHECK(backend.count_prefix("main_restore") == 1);
    // The text-only roles hand the image to the designated vision reviewer
    // exactly once per role step, then run their own text query.
    CHECK(backend.count_prefix("query_image:manager:vision-r:") == 1);
    CHECK(backend.count_prefix("query_image:planner:vision-r:") == 1);
    CHECK(backend.count_prefix("query_image:engineer:vision-r:") == 1);
    CHECK(backend.count("query:manager:model-m") == 1);
    // The reviewer's own model sees images directly: one image query, no text query.
    CHECK(backend.count_prefix("query_image:reviewer:vision-r:") == 1);
    CHECK(backend.count("query:reviewer:vision-r") == 0);
    CHECK(backend.count_prefix("load:vision-r") == 4);
    CHECK(backend.count_prefix("unload:vision-r") == 4);
    CHECK(backend.resident_model().empty());

    // The handoff model is unloaded before the role model loads (the hardware
    // rule is enforced by the seam, and this is its observable order).
    size_t first_image = std::string::npos, first_unload = std::string::npos, role_load = std::string::npos;
    for (size_t i = 0; i < backend.events().size(); ++i) {
        const auto & event = backend.events()[i];
        if (first_image == std::string::npos && event.rfind("query_image:manager:", 0) == 0) first_image = i;
        if (first_image != std::string::npos && first_unload == std::string::npos && event == "unload:vision-r") first_unload = i;
        if (first_unload != std::string::npos && role_load == std::string::npos && event == "load:model-m") role_load = i;
    }
    CHECK(first_image < first_unload && first_unload < role_load);

    // The description is injected into the role prompt and the handoff is in
    // the durable journal + visibility view.
    size_t handoffs = 0, injected = 0;
    for (const auto & mission : rt.missions()) {
        for (const auto & step : mission.steps) {
            if (step.action == "vision_handoff") {
                ++handoffs;
                CHECK(step.model == "vision-r");
                CHECK(step.output == "the image shows a red square");
                CHECK(step.vision_capable);
            }
            if (step.action == "sweep_query") {
                if (contains(step.input, "[Image analysis from vision-r]") &&
                        contains(step.input, "the image shows a red square")) ++injected;
            }
        }
    }
    CHECK(handoffs == 3); // one per text-only role; the vision reviewer needs none
    CHECK(injected == 3);
    bool visible_handoff = false;
    const auto roundtable = rt.status_json().at("roundtable");
    for (const auto & section : roundtable.at("governments")) {
        for (const auto & card : section.at("roles")) {
            if (card.value("handoff", false) && card.value("vision_capable", false) &&
                    card.value("response", std::string()) == "the image shows a red square") {
                visible_handoff = true;
            }
        }
    }
    CHECK(visible_handoff);

    // A failing image query still unloads before the role model loads and the
    // role continues text-only with an explicit note.
    set_seats(rt, "autocracy", {
        {role::manager, {"model-m", false}},
        {role::reviewer, {"vision-r", true}},
    }, "vision-r");
    scripted_sweep_backend failing;
    failing.set_main_model("main-model");
    script_all_roles(failing);
    failing.set_vision_capable({"vision-r"});
    failing.set_image_failure("the vision model crashed");
    rt.set_sweep_backend(&failing);
    const auto fallback = rt.run_start(role::manager, "second image", {"autocracy"},
            sweep_options{}, test_image());
    CHECK(fallback.ok);
    CHECK(failing.count_prefix("query_image:manager:vision-r:") == 1);
    CHECK(failing.count("query:manager:model-m") == 1);
    bool noted = false;
    for (const auto & mission : rt.missions()) {
        if (mission.run_id != fallback.run_id) continue;
        for (const auto & step : mission.steps) {
            if (step.action == "sweep_query" && contains(step.input, "the vision model crashed") &&
                    contains(step.input, "Continue text-only")) noted = true;
        }
    }
    CHECK(noted);

    std::cout << "[ok] vision handoff: one hop, injected description, recorded\n";
}

void test_vision_absent_is_not_an_error(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    set_roster(rt, "autocracy", {{role::manager, "model-m"}});

    scripted_sweep_backend backend;
    backend.set_main_model("main-model");
    script_all_roles(backend);
    rt.set_sweep_backend(&backend);
    const auto run = rt.run_start(role::manager, "image with no eyes", {"autocracy"},
            sweep_options{}, test_image());
    CHECK(run.ok);                     // the text-only request still completes
    CHECK(run.run_state == "completed");
    CHECK(backend.count_prefix("query_image") == 0);
    CHECK(backend.count("query:manager:model-m") == 1);
    CHECK(backend.count_prefix("main_restore") == 1);

    bool note = false, handoff_failure = false;
    for (const auto & mission : rt.missions()) {
        for (const auto & step : mission.steps) {
            if (step.action == "sweep_query" && contains(step.input, "could not be analyzed") &&
                    contains(step.input, "Continue text-only")) note = true;
            if (step.action == "vision_handoff") {
                handoff_failure = true;
                CHECK(!step.ok);
                CHECK(contains(step.error, "no vision-capable model"));
            }
        }
    }
    CHECK(note && handoff_failure);

    std::cout << "[ok] absent vision models stay text-only without failing\n";
}

void test_vision_no_loop(const std::string & dir) {
    runtime rt;
    std::string error;
    CHECK(rt.open(dir, &error));
    set_seats(rt, "autocracy", {{role::manager, {"vision-m", true}}}, "vision-m");

    scripted_sweep_backend backend;
    backend.set_main_model("main-model");
    script_all_roles(backend);
    backend.set_vision_capable({"vision-m"});
    backend.set_image_answer("seen directly", 2);
    rt.set_sweep_backend(&backend);
    const auto run = rt.run_start(role::manager, "direct vision", {"autocracy"},
            sweep_options{}, test_image());
    CHECK(run.ok);
    CHECK(backend.count_prefix("query_image:manager:vision-m:") == 1);
    CHECK(backend.count_prefix("query:") == 0);
    CHECK(backend.count_prefix("load:vision-m") == 1);
    CHECK(backend.count_prefix("unload:vision-m") == 1);
    size_t handoffs = 0;
    for (const auto & mission : rt.missions()) {
        for (const auto & step : mission.steps) if (step.action == "vision_handoff") ++handoffs;
    }
    CHECK(handoffs == 0);

    std::cout << "[ok] no handoff loop when the role model sees images\n";
}

} // namespace

int main(int argc, char ** argv) {
    try {
        fs::path root;
        if (argc > 1) {
            root = fs::path(argv[1]);
        } else {
            root = fs::temp_directory_path() / "argus-government-test-data";
        }
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        root /= "run-" + std::to_string(nonce);
        fs::create_directories(root);

        test_presets_and_validation((root / "presets").u8string());
        test_crud_and_persistence((root / "crud").u8string());
        test_shared_models_and_accounting((root / "shared").u8string());
        test_sweep_event_order((root / "order").u8string());
        test_failure_policy((root / "failure").u8string());
        test_residency_invariant();
        test_abort_and_partial_answers((root / "abort").u8string());
        test_run_status_and_visibility((root / "status").u8string());
        test_vision_handoff((root / "vision-handoff").u8string());
        test_vision_absent_is_not_an_error((root / "vision-absent").u8string());
        test_vision_no_loop((root / "vision-loop").u8string());

        std::error_code ec;
        fs::remove_all(root, ec);
        std::cout << "PASS test-argus-government checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "FAIL test-argus-government checks=" << checks << ": " << ex.what() << "\n";
        return 1;
    }
}
