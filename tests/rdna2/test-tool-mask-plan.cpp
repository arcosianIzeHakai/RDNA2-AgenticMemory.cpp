#include "server-agent-safety.h"
#include "server-argument-domain.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace server_agent_safety;
namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    const fs::path dir = fs::temp_directory_path() / "tool-mask-plan-test";
    fs::create_directories(dir / "sub");
    { std::ofstream(dir / "alpha.txt") << "alpha"; }
    { std::ofstream(dir / "sub" / "beta.txt") << "beta"; }
    try {
        const std::vector<std::string> tools = {"read_file", "write_file", "repo_search"};

        // none: everything is forbidden.
        auto plan = build_tool_mask_plan(tools, "none");
        CHECK(plan.forbid_all_tools);
        CHECK(plan.forbidden_tools.size() == tools.size());
        CHECK(plan.routed_gbnf.empty());

        // required: every tool is covered by the forced grammar.
        plan = build_tool_mask_plan(tools, "required");
        CHECK(plan.force_tool_call);
        CHECK(!plan.restrict_tools);
        CHECK(plan.allowed_tools == tools);
        CHECK(!plan.routed_gbnf.empty());
        for (const auto & tool : tools) {
            CHECK(plan.routed_gbnf.find(tool) != std::string::npos);
        }

        // auto: no restriction beyond the full set.
        plan = build_tool_mask_plan(tools, "auto");
        CHECK(!plan.force_tool_call && !plan.restrict_tools && !plan.forbid_all_tools);

        // A named function choice restricts and forces exactly one tool.
        nlohmann::json named = nlohmann::json::object();
        named["type"] = "function";
        named["function"] = nlohmann::json::object();
        named["function"]["name"] = "write_file";
        plan = build_tool_mask_plan(tools, named);
        CHECK(plan.force_tool_call && plan.restrict_tools);
        CHECK(plan.allowed_tools.size() == 1 && plan.allowed_tools[0] == "write_file");
        CHECK(plan.routed_gbnf.find("write_file") != std::string::npos);
        CHECK(plan.routed_gbnf.find("repo_search") == std::string::npos);

        // allowed_tools with mode required keeps the subset and forces a call.
        nlohmann::json allowed_tool_list = nlohmann::json::array();
        for (const char * name : {"read_file", "repo_search"}) {
            nlohmann::json item = nlohmann::json::object();
            item["name"] = name;
            allowed_tool_list.push_back(std::move(item));
        }
        const nlohmann::json allowed = {
            {"type", "allowed_tools"}, {"mode", "required"}, {"tools", allowed_tool_list}};
        plan = build_tool_mask_plan(tools, allowed);
        CHECK(plan.force_tool_call && plan.restrict_tools);
        CHECK(plan.allowed_tools.size() == 2);
        CHECK(plan.routed_gbnf.find("read_file") != std::string::npos);
        CHECK(plan.routed_gbnf.find("repo_search") != std::string::npos);
        CHECK(plan.routed_gbnf.find("write_file") == std::string::npos);

        // The domain layer enriches the grammar with the real filesystem trie
        // for an annotated path property.
        server_argument_domain::config domain_cfg;
        domain_cfg.trie_entry_cap = 4096;
        bool enum_called = false;
        server_argument_domain::resolver resolver(domain_cfg,
                [&](const std::string & source, std::string & error) -> std::vector<std::string> {
            enum_called = true;
            if (source == "features") return {"alpha", "beta"};
            error = "unknown enum source";
            return {};
        });
        resolver.set_root(dir.u8string());
        const nlohmann::json schemas = {
            {"read_file", {
                {"type", "object"},
                {"properties", {
                    {"path", {{"type", "string"}, {"x-rdna-domain", "filesystem_path"},
                              {"x-rdna-mode", "read"}}},
                    {"mode", {{"type", "string"}, {"x-rdna-domain", "live_enum"},
                              {"x-rdna-enum-source", "features"}}},
                }},
                {"required", {"path"}},
            }},
        };
        plan = build_tool_mask_plan({"read_file"}, "required", schemas, &resolver);
        CHECK(!plan.routed_gbnf.empty());
        CHECK(plan.routed_gbnf.find("alpha.txt") != std::string::npos);
        CHECK(plan.routed_gbnf.find("beta.txt") != std::string::npos);
        CHECK(enum_called);
        CHECK(plan.routed_gbnf.find("alpha") != std::string::npos);

        // A bounded trie is truncated, never silently complete: the cap comes
        // from the config, so raising it lists more.
        server_argument_domain::reset_shared_state();
        server_argument_domain::config tiny_cfg;
        tiny_cfg.trie_entry_cap = 1;
        server_argument_domain::resolver tiny(tiny_cfg, {});
        tiny.set_root(dir.u8string());
        const auto small_domain = tiny.resolve("read_file", "path", schemas["read_file"]["properties"]["path"]);
        CHECK(tiny.diag().trie_truncations >= 1);
        server_argument_domain::config large_cfg;
        large_cfg.trie_entry_cap = 4096;
        server_argument_domain::resolver large(large_cfg, {});
        large.set_root(dir.u8string());
        const auto large_domain = large.resolve("read_file", "path", schemas["read_file"]["properties"]["path"]);
        CHECK(large_domain.constrained);
        CHECK(large_domain.exact_paths.size() >= small_domain.exact_paths.size());

        fs::remove_all(dir);
        std::cout << "PASS test-tool-mask-plan checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::error_code ec;
        fs::remove_all(dir, ec);
        std::cerr << "FAIL test-tool-mask-plan checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
