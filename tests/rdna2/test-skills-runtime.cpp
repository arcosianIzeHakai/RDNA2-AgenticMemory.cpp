// Skills runtime batch (1252, 1253, 1254, 1255, 1259).
// Deterministic and offline: a real SkillRegistry over a temp catalog and a
// deterministic bag-of-words embedder stand in for the model.
#include "server-skills-runtime.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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

static std::string lower(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int main(int argc, char ** argv) {
    try {
        const fs::path root = fs::temp_directory_path() /
                ("rdna2-skills-runtime-" + std::to_string(
                        std::chrono::steady_clock::now().time_since_epoch().count()));
        const fs::path skills_root = root / "skills";
        const fs::path staging = root / "staging";

        auto write_skill = [&](const std::string & name, const std::string & summary,
                const std::string & manifest_extra = "") {
            write_file(skills_root / name / "SKILL.md",
                    "---\nname: " + name + "\ndescription: " + summary + "\ntriggers: " + name + "\n---\n"
                    "# " + name + "\nBody for " + name + ".\n");
            write_file(skills_root / name / "manifest.json",
                    std::string("{\"allowed_paths\":[\".\"],\"allow_network\":false,\"allow_script_exec\":false") +
                    manifest_extra + "}");
        };
        write_skill("alpha", "cooking pasta in the kitchen",
                ",\"required_tools\":[\"read_file\",\"echo\"]");
        write_skill("beta", "network tcp socket debugging");

        server_workspace_index::SkillRegistry catalog;
        CHECK(catalog.discover_skills(skills_root.string()) == 2);

        // 1252 - the embedding router ranks against the actual catalog.
        const std::vector<std::string> vocab = {"cook", "pasta", "kitchen", "network", "tcp", "socket"};
        auto bag_of_words = [&vocab](const std::string & text, std::vector<float> & out) {
            out.assign(vocab.size(), 0.0f);
            const std::string low = lower(text);
            for (size_t i = 0; i < vocab.size(); ++i) {
                if (low.find(vocab[i]) != std::string::npos) out[i] = 1.0f;
            }
            return true;
        };
        server_skills_runtime::embedding_router router;
        // Without an embedder the basis is the catalog's keyword matcher.
        auto routed = router.route(catalog, "cooking pasta", 2, 0.0);
        CHECK(routed.at("router") == "keyword");
        router.set_embedder(bag_of_words);
        CHECK(router.has_embedder());
        routed = router.route(catalog, "how do I cook pasta", 2, 0.0);
        CHECK(routed.at("router") == "embedding");
        CHECK(routed.at("matched").at(0) == "alpha");
        CHECK(routed.at("candidates").at(0).at("cosine").get<double>() > 0.5);
        // A cosine floor removes unrelated skills.
        routed = router.route(catalog, "how do I cook pasta", 2, 0.8);
        CHECK(routed.at("matched").size() == 1);
        // A failing embedder is an error, never a silent keyword fallback.
        router.set_embedder([](const std::string &, std::vector<float> &) { return false; });
        routed = router.route(catalog, "cooking pasta", 2, 0.0);
        CHECK(routed.contains("error"));
        CHECK(!routed.contains("matched"));
        // Invalid vectors cannot produce arbitrary zero-score routes, and a
        // failed catalog embedding cannot silently remove a candidate.
        for (const auto & invalid : {std::vector<float>{}, std::vector<float>{0.0f},
                std::vector<float>{std::numeric_limits<float>::quiet_NaN()},
                std::vector<float>{std::numeric_limits<float>::infinity()}}) {
            router.set_embedder([&](const std::string &, std::vector<float> & out) { out = invalid; return true; });
            CHECK(router.route(catalog, "query", 2).contains("error"));
        }
        router.set_embedder([](const std::string & text, std::vector<float> & out) {
            out = text == "query" ? std::vector<float>{1, 0} : std::vector<float>{1};
            return true;
        });
        CHECK(router.route(catalog, "query", 2).contains("error"));
        router.set_embedder([](const std::string & text, std::vector<float> & out) {
            out = {1, 0}; return text.find("beta:") != 0;
        });
        routed = router.route(catalog, "query", 2);
        CHECK(routed.contains("error") && !routed.contains("matched"));
        router.set_embedder([](const std::string &, std::vector<float> &) -> bool { throw std::runtime_error("unavailable"); });
        CHECK(router.route(catalog, "query", 2).contains("error"));
        router.set_embedder([&](const std::string &, std::vector<float> & out) {
            out = {1, 0}; router.set_embedder(bag_of_words); return true;
        });
        CHECK(router.route(catalog, "query", 2).contains("error"));
        CHECK(router.route(catalog, "query", 2, std::numeric_limits<double>::quiet_NaN()).contains("error"));

        // Explicit directory grants use resolved component boundaries.
        write_skill("bounded", "resource grant", ",\"required_tools\":[\"read_file\"]");
        write_file(skills_root / "bounded" / "manifest.json", "{\"allowed_paths\":[\"resources\"]}");
        write_file(skills_root / "bounded" / "resources" / "ok.txt", "allowed");
        write_file(skills_root / "bounded" / "resources-secret" / "no.txt", "denied");
        write_file(skills_root / "bounded" / "secret.txt", "denied");
        CHECK(catalog.register_skill_dir((skills_root / "bounded").string()));
        std::string capability_error, resource;
        CHECK(catalog.read_skill_resource("bounded", "resources/ok.txt", resource, &capability_error));
        CHECK(!catalog.read_skill_resource("bounded", "resources-secret/no.txt", resource, &capability_error));
        CHECK(!catalog.read_skill_resource("bounded", "resources/../secret.txt", resource, &capability_error));
        CHECK(catalog.remove_skill("bounded"));
        fs::remove_all(skills_root / "bounded");
        write_file(skills_root / "no-manifest" / "SKILL.md", "---\nname: no-manifest\ndescription: no grant\n---\nbody");
        CHECK(catalog.register_skill_dir((skills_root / "no-manifest").string()));
        CHECK(!catalog.read_skill_resource("no-manifest", "SKILL.md", resource, &capability_error));
        CHECK(catalog.remove_skill("no-manifest"));
        fs::remove_all(skills_root / "no-manifest");
        for (const auto & malformed : {"[]", "{\"allowed_paths\":false}",
                "{\"allowed_paths\":[1]}", "{\"allow_network\":\"true\"}"}) {
            write_file(skills_root / "bad-manifest" / "SKILL.md", "---\nname: bad-manifest\ndescription: invalid\n---\nbody");
            write_file(skills_root / "bad-manifest" / "manifest.json", malformed);
            CHECK(!catalog.register_skill_dir((skills_root / "bad-manifest").string(), &capability_error));
        }
        fs::remove_all(skills_root / "bad-manifest");

        // 1253 - reviewed self-authoring: staged, then reviewed, then visible.
        server_skills_runtime::authoring_queue authoring(staging.string(), skills_root.string());
        server_workspace_index::SkillCapabilityManifest manifest;
        manifest.allowed_paths = {"."};
        manifest.required_tools = {"read_file", "echo"};
        std::string id;
        std::string error;
        CHECK(authoring.propose("gamma", "a proposed skill", "# gamma\nproposed body\n",
                manifest, &id, &error));
        CHECK(id == "prop-1");
        CHECK(catalog.discover_skills(skills_root.string()) == 2); // not visible yet
        CHECK(!authoring.propose("gamma", "duplicate staged", "body", manifest, &id, &error));
        // A review needs a reviewer and a note.
        CHECK(!authoring.review(id, true, "", "looks fine", &error));
        CHECK(!authoring.review(id, true, "owner", "", &error));
        CHECK(authoring.review(id, true, "owner", "reviewed: bounded and useful", &error));
        CHECK(catalog.discover_skills(skills_root.string()) == 3); // published
        CHECK(!authoring.review(id, true, "owner", "again", &error)); // already reviewed
        // A rejected proposal never publishes.
        std::string rejected_id;
        CHECK(authoring.propose("delta", "rejected skill", "# delta\n", manifest, &rejected_id, &error));
        CHECK(authoring.review(rejected_id, false, "owner", "not acceptable", &error));
        CHECK(!fs::exists(skills_root / "delta"));
        CHECK(authoring.list().at("count").get<size_t>() == 2);

        // 1255 + 1254 - macros run only tools the skill declares.
        write_file(skills_root / "alpha" / "macros.json", R"({
            "macros": {
                "inspect": {
                    "description": "read then echo",
                    "steps": [
                        {"tool": "read_file", "args": {"path": "$path"}},
                        {"tool": "echo", "args": {"text": "$text"}}
                    ]
                }
            }
        })");
        CHECK(catalog.discover_skills(skills_root.string()) == 3); // reread alpha with macros
        server_skills_runtime::macro_registry macros;
        server_skills_runtime::capability_enforcer enforcer;
        CHECK(macros.load(catalog, "alpha", &error));
        CHECK(macros.list().at(0).at("arguments") == nlohmann::json::array({"path", "text"}));
        std::vector<std::string> calls;
        auto executor = [&calls](const std::string & tool, const nlohmann::json & args) {
            calls.push_back(tool + ":" + args.dump());
            if (tool == "read_file" && args.value("path", std::string()) == "missing") {
                return nlohmann::json{{"error", "not found"}};
            }
            return nlohmann::json{{"ok", true}, {"tool", tool}};
        };
        auto result = macros.run(catalog, enforcer, "alpha", "inspect",
                {{"path", "a.txt"}, {"text", "hello"}}, executor, &error);
        if (!result.value("ok", false)) throw std::runtime_error("macro run: " + result.dump() + " error=" + error);
        CHECK(result.at("steps").get<size_t>() == 2);
        CHECK(calls.size() == 2);
        CHECK(calls[0].find("read_file") == 0 && calls[0].find("a.txt") != std::string::npos);
        CHECK(calls[1].find("echo") == 0 && calls[1].find("hello") != std::string::npos);
        // An undeclared argument refuses before anything runs.
        calls.clear();
        result = macros.run(catalog, enforcer, "alpha", "inspect", {{"path", "a.txt"}}, executor, &error);
        CHECK(!result.at("ok").get<bool>());
        CHECK(calls.empty());
        // A failing step stops the chain.
        calls.clear();
        result = macros.run(catalog, enforcer, "alpha", "inspect",
                {{"path", "missing"}, {"text", "hi"}}, executor, &error);
        CHECK(!result.at("ok").get<bool>());
        CHECK(calls.size() == 1);
        // A runtime validator sees every substituted step before the executor
        // is called, including a denial in a later step.
        calls.clear();
        result = macros.run(catalog, enforcer, "alpha", "inspect",
                {{"path", "a.txt"}, {"text", "hi"}}, executor, &error,
                [](const std::string & tool, const nlohmann::json &, std::string & reason) {
                    if (tool != "echo") return true;
                    reason = "unsupported dispatcher";
                    return false;
                });
        CHECK(!result.at("ok").get<bool>() && result.at("step") == 1);
        CHECK(calls.empty());
        // MCP's isError, an explicit unsuccessful result and malformed output
        // all stop the chain even when no error string is supplied.
        for (const auto & failed : {nlohmann::json{{"isError", true}},
                nlohmann::json{{"ok", false}}, nlohmann::json{{"isError", "true"}},
                nlohmann::json("invalid")}) {
            size_t dispatched = 0;
            result = macros.run(catalog, enforcer, "alpha", "inspect",
                    {{"path", "a.txt"}, {"text", "hi"}},
                    [&](const std::string &, const nlohmann::json &) {
                        ++dispatched;
                        return failed;
                    }, &error);
            CHECK(!result.at("ok").get<bool>() && result.at("step") == 0);
            CHECK(dispatched == 1);
        }
        result = macros.run(catalog, enforcer, "alpha", "missing",
                nlohmann::json::object(), executor, &error);
        CHECK(!result.at("ok").get<bool>());
        // Fresh discovery must remove a previously installed invalid chain.
        write_file(skills_root / "alpha" / "macros.json", "invalid");
        macros.refresh(catalog);
        CHECK(macros.list().empty());
        // 1254 - a tool outside the manifest is denied and counted.
        server_workspace_index::SkillEntry alpha_entry;
        CHECK(catalog.get_skill("alpha", alpha_entry));
        CHECK(server_skills_runtime::capability_enforcer::check_tool(alpha_entry, "read_file", &error));
        CHECK(!server_skills_runtime::capability_enforcer::check_tool(alpha_entry, "delete_file", &error));
        enforcer.record_denial("alpha", "delete_file", error);
        CHECK(enforcer.status().at("skills").at("alpha").at("denials").get<uint64_t>() == 2);

        // 1251 - catalog lifecycle: the catalog follows the filesystem instead
        // of a single startup scan.
        {
            server_workspace_index::SkillEntry entry;
            CHECK(catalog.load_skill("alpha", &entry));
            CHECK(entry.full_instructions.find("Body for alpha") != std::string::npos);
            const size_t loads_before = entry.load_count;
            write_file(skills_root / "alpha" / "SKILL.md",
                    "---\nname: alpha\ndescription: cooking pasta in the kitchen\ntriggers: alpha\n---\n"
                    "# alpha\nUpdated alpha body.\n");
            // A loaded skill keeps its cached body until it is reloaded.
            CHECK(catalog.load_skill("alpha", &entry));
            CHECK(entry.full_instructions.find("Updated alpha body") == std::string::npos);
            CHECK(catalog.reload_skill("alpha", &error));
            CHECK(catalog.load_skill("alpha", &entry));
            CHECK(entry.full_instructions.find("Updated alpha body") != std::string::npos);
            // Measured counters survive a reload; only the cached body is dropped.
            CHECK(entry.load_count == loads_before + 2);
            CHECK(catalog.unload_skill("alpha"));
            CHECK(catalog.get_skill("alpha", entry) && !entry.loaded && entry.full_instructions.empty());
            CHECK(catalog.load_skill("alpha", &entry) && entry.loaded);
            // Removing drops the entry; pruning drops entries whose directory vanished.
            write_file(skills_root / "stale" / "SKILL.md", "---\nname: stale\ndescription: stale\n---\nbody\n");
            CHECK(catalog.register_skill_dir((skills_root / "stale").string()));
            fs::remove_all(skills_root / "stale");
            CHECK(catalog.prune_missing_skills() == 1);
            CHECK(!catalog.get_skill("stale", entry));
            CHECK(!catalog.reload_skill("missing", &error));
            CHECK(!catalog.remove_skill("missing"));
        }

        // 1251 + 1254 - resource reads and script runs are manifest-enforced for
        // every skill, not only for the tools the macro registry knows.
        {
            write_file(skills_root / "restricted" / "SKILL.md",
                    "---\nname: restricted\ndescription: restricted reads\n---\nbody\n");
            write_file(skills_root / "restricted" / "manifest.json",
                    "{\"allowed_paths\":[\"notes\"],\"allow_script_exec\":true}");
            write_file(skills_root / "restricted" / "notes" / "ok.txt", "resource-ok");
            write_file(skills_root / "restricted" / "notes" / "run.bat", "@echo off\n");
            write_file(skills_root / "restricted" / "secret.txt", "secret");
            write_file(skills_root / "nofx" / "SKILL.md",
                    "---\nname: nofx\ndescription: no script execution\n---\nbody\n");
            write_file(skills_root / "nofx" / "manifest.json", "{\"allowed_paths\":[\".\"]}");
            write_file(skills_root / "nofx" / "run.bat", "@echo off\n");
            CHECK(catalog.discover_skills(skills_root.string()) == 5);

            std::string content;
            CHECK(catalog.read_skill_resource("restricted", "notes/ok.txt", content, &error));
            CHECK(content == "resource-ok");
            // A path outside allowed_paths and one escaping the skill root are refused.
            CHECK(!catalog.read_skill_resource("restricted", "secret.txt", content, &error));
            CHECK(error.find("allowed_paths") != std::string::npos);
            CHECK(!catalog.read_skill_resource("restricted", "../alpha/SKILL.md", content, &error));
            CHECK(error.find("escapes") != std::string::npos);
            CHECK(!catalog.read_skill_resource("unknown-skill", "notes/ok.txt", content, &error));

            std::vector<std::string> seen;
            std::string seen_cwd;
            const auto unconfined = catalog.run_skill_script("restricted", "notes/run.bat");
            CHECK(!unconfined.ok && unconfined.error.find("confinement executor unavailable") != std::string::npos);
            catalog.set_script_executor([&](const server_workspace_index::SkillScriptRequest & request) {
                const auto & exe = request.exe; const auto & args = request.args; const auto & cwd = request.working_dir;
                CHECK(!request.allow_network); CHECK(!request.resource_paths.empty());
                seen.push_back(exe);
                seen.insert(seen.end(), args.begin(), args.end());
                seen_cwd = cwd;
                server_workspace_index::SkillScriptResult r;
                r.ok = true;
                r.exit_code = 0;
                r.stdout_text = "script-ok";
                return r;
            });
            const auto run = catalog.run_skill_script("restricted", "notes/run.bat", {"one", "two"});
            CHECK(run.ok && run.stdout_text == "script-ok");
            CHECK(seen.size() == 5); // cmd.exe /c <script> one two
            CHECK(seen[0] == "cmd.exe" && seen[1] == "/c");
            CHECK(seen[2].find("run.bat") != std::string::npos);
            CHECK(seen[3] == "one" && seen[4] == "two");
            CHECK(!seen_cwd.empty() && seen_cwd.find("restricted") != std::string::npos);
            // Without allow_script_exec the executor is never reached.
            seen.clear();
            const auto denied = catalog.run_skill_script("nofx", "run.bat");
            CHECK(!denied.ok && denied.error.find("script execution not allowed") != std::string::npos);
            CHECK(seen.empty());
            // The script path itself is manifest-checked (escape, allowed_paths, unknown skill).
            CHECK(!catalog.run_skill_script("restricted", "../alpha/SKILL.md").ok);
            CHECK(!catalog.run_skill_script("restricted", "secret.txt").ok);
            CHECK(!catalog.run_skill_script("unknown-skill", "run.bat").ok);
            // A resource read never executes anything.
            CHECK(catalog.read_skill_resource("restricted", "notes/run.bat", content, &error));
        }

        // 1259 - ratings only from measured arms.
        server_skills_runtime::rating_table ratings;
        auto unrated = ratings.for_skill("alpha");
        CHECK(!unrated.at("rated").get<bool>());
        CHECK(unrated.at("win_rate_lb").get<double>() == 0.0);
        server_skills_runtime::shootout win;
        win.skill = "alpha";
        win.task = "fixture task";
        win.a = {"with_skill", true, 120.0, 64};
        win.b = {"baseline", false, 90.0, 64};
        CHECK(ratings.record(win, &error));
        server_skills_runtime::shootout loss = win;
        loss.a = {"with_skill", true, 200.0, 64};
        loss.b = {"baseline", true, 100.0, 64};
        CHECK(ratings.record(loss, &error));
        server_skills_runtime::shootout tie = win;
        tie.a = {"with_skill", false, 0.0, 0};
        tie.b = {"baseline", false, 0.0, 0};
        CHECK(ratings.record(tie, &error));
        CHECK(!ratings.record({{}, {}, {"a", true, 1, 1}, {"b", false, 0, 0}, 0}, &error)); // no skill
        const auto measured = ratings.for_skill("alpha");
        CHECK(measured.at("samples").get<size_t>() == 2);
        CHECK(measured.at("wins").get<size_t>() == 1);
        CHECK(measured.at("losses").get<size_t>() == 1);
        CHECK(measured.at("ties").get<size_t>() == 1);
        CHECK(measured.at("win_rate_lb").get<double>() > 0.0);
        CHECK(measured.at("win_rate_lb").get<double>() < 0.5);
        // The Wilson bound is honest about small samples.
        CHECK(server_skills_runtime::rating_table::wilson_lower_bound(0, 0) == 0.0);
        CHECK(server_skills_runtime::rating_table::wilson_lower_bound(5, 5) > 0.5);
        CHECK(server_skills_runtime::rating_table::wilson_lower_bound(5, 5) < 0.6);
        CHECK(server_skills_runtime::rating_table::wilson_lower_bound(1, 5) <
                server_skills_runtime::rating_table::wilson_lower_bound(5, 5));

        fs::remove_all(root);

        // 1251 - the actual shipped skills under source/main/skills are real
        // bodies: each one registers, loads its instructions, and its declared
        // scripts are readable through the manifest.
        if (argc > 1) {
            server_workspace_index::SkillRegistry shipped;
            const size_t count = shipped.discover_skills(argv[1]);
            CHECK(count >= 3);
            for (const auto & name : shipped.list_skill_names()) {
                server_workspace_index::SkillEntry entry;
                CHECK(shipped.load_skill(name, &entry));
                CHECK(!entry.full_instructions.empty());
                CHECK(entry.full_instructions.find("# ") != std::string::npos);
                CHECK(!entry.summary.empty());
            }
            std::string script;
            CHECK(shipped.read_skill_resource("slice-model", "slice_model.py", script, &error));
            CHECK(script.find("def ") != std::string::npos);
            // A shipped skill cannot read outside its own root.
            CHECK(!shipped.read_skill_resource("slice-model", "../ui-demo/SKILL.md", script, &error));
        }

        std::cout << "skills-runtime OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
