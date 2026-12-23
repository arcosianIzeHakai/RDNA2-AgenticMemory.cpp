#include "server-skill-macro-discovery.h"
#include "server-skill-measurement-receipts.h"
#include "server-skill-storage.h"
#include "server-runtime-hub.h"
#include "server-tools.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;
namespace discovery = server_skill_macro_discovery;
namespace storage = server_skill_storage;
using json = discovery::json;
using njson = nlohmann::json;
using server_runtime_hub::RuntimeHub;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x + ": " + error); } while (false)
static void environment(const char * key, const std::string & value) {
#if defined(_WIN32)
    if (_putenv_s(key, value.c_str())) throw std::runtime_error("fixture environment failed");
#else
    if (setenv(key, value.c_str(), 1)) throw std::runtime_error("fixture environment failed");
#endif
}

// Exercises the actual HTTP handler and echoes its complete returned content.
// The fixture never constructs a replay receipt or journals an observation.
int main(int argc, char ** argv) {
    std::string error;
    try {
        if (argc != 2) throw std::runtime_error("provide private fixture base");
        const auto base = fs::absolute(fs::u8path(argv[1]));
#if defined(_WIN32)
        CHECK(base.root_name() == L"D:");
#endif
        const auto root = base / ("external-macro-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto workspace = root / "workspace", skill = workspace / ".agents/skills/external-reads";
        fs::create_directories(skill);
        std::printf("external receipt fixture: %s\n", root.u8string().c_str());
        storage::write_new(workspace / "input.txt", "first external line\nsecond external line\n");
        storage::write_new(skill / "SKILL.md", "---\nname: external-reads\ndescription: read two lines\n---\n# Read two lines\n");
        storage::write_new(skill / "manifest.json", "{\"required_tools\":[\"read_file\"],\"allowed_paths\":[\".\"]}");
        environment("LOCALAPPDATA", (root / "local-app-data").u8string());
        environment("APPDATA", (root / "app-data").u8string());
        environment("LLAMA_RUNTIME_WORKSPACE", workspace.u8string());
        environment("LLAMA_RUNTIME_WATCH_WORKSPACE", "0");
        environment("LLAMA_RUNTIME_EXTENDED_TOOLS", "1");
        environment("LLAMA_RUNTIME_MODELS_DIR", (root / "no-models").u8string());
        for (const char * key : {"LLAMA_RUNTIME_EMBED_MODEL", "LLAMA_RUNTIME_RERANK_MODEL", "LLAMA_RUNTIME_SMALL_MODEL"})
            environment(key, (root / "no-models/absent.gguf").u8string());
        environment("LLAMA_MEMORY_ARCHIVE_DIR", (root / "archive").u8string());
        environment("LLAMA_MEMORY_ARCHIVE_RESERVE_BYTES", "0");
        server_memory_archive::archive archive(root / "archive", 32 * 1024 * 1024, 0);
        server_workspace_index::SkillRegistry catalog;
        CHECK(catalog.register_skill_dir(skill.u8string(), &error));
        server_mcp mcp; server_tools native; native.setup({"read_file"}, mcp, "");
        std::map<std::string, njson> schemas;
        for (const auto & tool : native.tools) if (tool->name == "read_file")
            schemas.emplace(tool->name, njson::parse(tool->get_definition().at("function").at("parameters").dump()));
        CHECK(schemas.size() == 1);
        const auto schema_hash = storage::sha256(njson(schemas).dump());
        const discovery::scope scoped{"external-reads", server_skill_measurement_receipts::skill_revision(skill), schema_hash, {"read_file"}};
        const std::string profile = "external-fixture-profile";
        const discovery::argument_validator validate = [&](const std::string & name, const json & args, std::string & why) {
            njson definition;
            return native.preflight_read_only({profile,"review","main",workspace.u8string()},name,njson::parse(args.dump()),definition,why);
        };
        auto http = [&](const server_memory_archive::identity & id, const json & args) {
            const std::function<bool()> never_stop = [] { return false; };
            server_http_req req{{}, {{"X-Tool-Cwd",workspace.u8string()},{"X-Llama-Profile-Id",id.profile_id},
                {"X-Conversation-Id",id.conversation_id},{"X-Llama-Branch-Id",id.branch_id}}, "/tools", {},
                json({{"tool","read_file"},{"params",args}}).dump(), {}, never_stop};
            return native.handle_post(req);
        };
        struct turn_data { server_memory_archive::identity id; json messages; std::vector<std::string> sources; std::string trajectory; };
        auto capture = [&](const std::string & conversation, bool change_result = false) {
            turn_data turn{{profile,conversation,"main"},json::array(),{}, {}};
            turn.messages.push_back({{"role","user"},{"content","Read both lines for " + conversation}});
            for (int line = 1; line <= 2; ++line) {
                const json args{{"path",(workspace / "input.txt").u8string()},{"start_line",line},{"end_line",line}};
                const auto response = http(turn.id,args);
                CHECK(response && response->status == 200 && response->headers.at("x-llama-tool-replay") == "miss");
                server_tool_replay::transcript_result_envelope envelope;
                CHECK(server_tool_replay::parse_transcript_result_envelope(json::parse(response->data),envelope,error) && envelope.present);
                CHECK(envelope.receipt_source_id == response->headers.at("x-llama-tool-replay-source"));
                CHECK(envelope.receipt_sha256 == response->headers.at("x-llama-tool-receipt"));
                CHECK(envelope.result_bytes.find(line == 1 ? "first external line" : "second external line") != std::string::npos);
                const auto repeated = http(turn.id,args);
                CHECK(repeated && repeated->status == 200 && repeated->headers.at("x-llama-tool-replay") == "hit");
                CHECK(repeated->data == response->data);
                const auto call = "external-call-" + std::to_string(line);
                turn.messages.push_back({{"role","assistant"},{"content",nullptr},{"tool_calls",json::array({
                    {{"id",call},{"type","function"},{"function",{{"name","read_file"},{"arguments",args.dump()}}}}})}});
                turn.messages.push_back({{"role","tool"},{"name","read_file"},{"tool_call_id",call},
                    {"content",json::parse(response->data)}});
            }
            turn.messages.push_back({{"role","assistant"},{"content","Both external lines were read."}});
            if (change_result) turn.messages[2]["content"] = "changed client result bytes";
            const auto captured = archive.capture_messages(turn.id,turn.messages);
            CHECK(captured.error.empty() && captured.source_ids.size() == turn.messages.size());
            turn.sources = captured.source_ids;
            const bool recorded = discovery::record_native_turn(archive,turn.id,scoped,conversation,"completed",turn.sources,validate,turn.trajectory,error);
            CHECK(recorded == !change_result);
            if (change_result) CHECK(turn.trajectory.empty());
            return turn;
        };
        const auto first = capture("external-a"), second = capture("external-b");
        std::vector<json> candidates;
        CHECK(discovery::stage_catalog_candidates(archive,scoped,{first.id,first.trajectory},validate,candidates,error) && candidates.empty());
        CHECK(discovery::stage_catalog_candidates(archive,scoped,{second.id,second.trajectory},validate,candidates,error) && candidates.size() == 1);
        const auto candidate = candidates[0];
        CHECK(candidate.at("independent_successes") == 2 && candidate.at("steps").size() == 2);
        CHECK(candidate.at("requires_review") == true && !fs::exists(skill / "macros.json"));
        // Tampering is refused in its original observation scope too, so this
        // cannot pass merely because a copied receipt names another chat.
        const auto altered = capture("external-altered-result",true);
        CHECK(altered.trajectory.empty());
        // Cross-scope receipt copying cannot become evidence.
        const server_memory_archive::identity foreign{profile,"external-tampered","main"};
        const auto bad = archive.capture_messages(foreign,first.messages);
        CHECK(bad.error.empty());
        std::string refused;
        CHECK(!discovery::record_native_turn(archive,foreign,scoped,"tampered","completed",bad.source_ids,validate,refused,error));
        CHECK(refused.empty());
        const server_memory_archive::identity branch{profile,first.id.conversation_id,"another-branch"};
        const auto moved = archive.capture_messages(branch,first.messages);
        CHECK(moved.error.empty());
        CHECK(!discovery::record_native_turn(archive,branch,scoped,"branch-copy","completed",moved.source_ids,validate,refused,error));
        std::vector<json> summaries;
        CHECK(discovery::list_catalog_candidates(archive,profile,summaries,error) && summaries.size() == 1);
        const auto source = summaries[0].at("candidate_source_id").get<std::string>();
        const auto digest = discovery::candidate_digest(candidate);
        json approved;
        CHECK(!discovery::approve_catalog_candidate(archive,profile,source,std::string(64,'0'),catalog,"read-lines","fixture-owner",
            "reviewed external receipt chain",schema_hash,workspace.u8string(),validate,64*1024,approved,error));
        CHECK(!fs::exists(skill / "macros.json"));
        CHECK(discovery::approve_catalog_candidate(archive,profile,source,digest,catalog,"read-lines","fixture-owner",
            "reviewed external receipt chain",schema_hash,workspace.u8string(),validate,64*1024,approved,error));
        CHECK(approved.at("published") == true);
        auto & hub = RuntimeHub::instance(); hub.ensure_initialized(workspace.u8string(),(root / "local-app-data").u8string());
        CHECK(hub.skill_registry().register_skill_dir(skill.u8string(),&error));
        unsigned dispatches = 0;
        struct clear_callbacks { RuntimeHub & hub; ~clear_callbacks() { hub.set_scoped_server_tools(nullptr,nullptr); } } clear{hub};
        hub.set_scoped_server_tools(
            [&](const RuntimeHub::scoped_tool_context & scope,const std::string & name,const njson & args,njson & definition,std::string & why) {
                return native.preflight_read_only({scope.profile_id,scope.conversation_id,scope.branch_id,scope.working_directory},name,args,definition,why);
            },
            [&](const RuntimeHub::scoped_tool_context & scope,const std::string & name,const njson & args) {
                ++dispatches;
                return native.invoke_read_only_scoped({scope.profile_id,scope.conversation_id,scope.branch_id,scope.working_directory},name,args);
            });
        const njson request{{"skill","external-reads"},{"macro","read-lines"},{"args",njson::object()}};
        const auto executed = hub.execute_tool(profile,"external-approved","main","run_skill_macro",request,false);
        error = executed.dump();
        CHECK(executed.value("ok",false) && executed.at("results").size() == 2 && dispatches == 2);
        CHECK(executed.at("results").at(0).dump().find("first external line") != std::string::npos);
        CHECK(executed.at("results").at(1).dump().find("second external line") != std::string::npos);
        const auto denied = hub.execute_tool("other-profile","external-denied","main","run_skill_macro",request,false);
        CHECK(!denied.value("ok",false) && dispatches == 2);
        std::printf("external macro receipts: %u checks passed (real HTTP handler; no client-fabricated receipt)\n",checks);
        return 0;
    } catch (const std::exception & ex) { std::fprintf(stderr,"%s\n",ex.what()); return 1; }
}
