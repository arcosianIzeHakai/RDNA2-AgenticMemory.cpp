// 1256 - subagent roles backed by a real model backend contract.
//
// The role schema validation, isolation identity, budgets and the tool
// allowlist are deterministic and fully tested here with a scripted backend.
// The backend itself is the runtime's inference path; this test proves the
// CPU-side contract that path must satisfy.
#include "server-subagent-roles.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_subagent;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        role_registry roles;
        role_schema role;
        // Built-in roles are real schemas.
        CHECK(roles.resolve("assistant", role));
        CHECK(role.max_steps >= 1 && role.max_steps <= 16);
        CHECK(roles.resolve("reviewer", role));
        CHECK(role.allows_tool("read_file"));
        CHECK(!role.allows_tool("pty_exec"));
        CHECK(roles.resolve("researcher", role) && role.needs_context);
        CHECK(!roles.resolve("no-such-role", role));
        CHECK(roles.names().size() == 5);
        CHECK(roles.list().at("count").get<size_t>() == 5);

        // Invalid schemas are refused with a reason, never stored.
        std::string error;
        role_schema bad;
        bad.name = "Bad Role";
        bad.description = "x";
        CHECK(!roles.register_role(bad, &error));
        bad.name = "custom";
        CHECK(roles.register_role(bad, &error));
        CHECK(!roles.register_role(bad, &error)); // duplicate
        bad.name = "custom2";
        bad.max_steps = 0;
        CHECK(!roles.register_role(bad, &error));
        CHECK(error.find("max_steps") != std::string::npos);
        bad.max_steps = 4;
        bad.allowed_tools = {"read_file", "read_file"};
        CHECK(!roles.register_role(bad, &error));
        bad.allowed_tools = {};
        bad.max_output_bytes = 8;
        CHECK(!roles.register_role(bad, &error));

        isolated_slot slot;
        delegated_request request;
        request.role = "assistant";
        request.prompt = "summarize the manifest";
        request.parent_conversation = "conv-1256";
        request.parent_branch = "main";
        request.seq = 7;

        // No backend: an explicit refusal, never a fabricated answer.
        auto result = slot.run(roles, request);
        CHECK(!result.ok && result.reason_code == "subagent_backend_unavailable");
        CHECK(result.output.empty());

        // Unknown role, empty prompt and a role that needs context are refused.
        request.role = "no-such-role";
        CHECK(slot.run(roles, request).reason_code == "role_unknown");
        request.role = "assistant";
        request.prompt.clear();
        CHECK(slot.run(roles, request).reason_code == "prompt_required");
        request.prompt = "inspect";
        request.role = "researcher";
        CHECK(slot.run(roles, request).reason_code == "context_required");
        request.context_slice = "the bounded context";
        request.role = "assistant";
        request.prompt = "summarize the manifest";

        // The model backend is the only answer source.
        std::string seen_prompt;
        std::string seen_slice;
        slot.set_backend([&](const role_schema & r, const std::string & prompt,
                const std::string & slice, const std::vector<std::string> &) {
            seen_prompt = prompt;
            seen_slice = slice;
            backend_reply reply;
            reply.ok = true;
            reply.output = "the delegated answer for " + r.name;
            return reply;
        });
        CHECK(slot.backend_available());
        request.context_slice = "ctx-1256";
        result = slot.run(roles, request);
        CHECK(result.ok);
        CHECK(result.output == "the delegated answer for assistant");
        CHECK(result.steps == 1);
        CHECK(result.conversation_id == "conv-1256/subagent/assistant/7");
        CHECK(result.branch_id == "subagent");
        CHECK(seen_prompt.find("delegated sub-agent") != std::string::npos); // role preamble
        CHECK(seen_prompt.find("summarize the manifest") != std::string::npos);
        CHECK(seen_slice == "ctx-1256");
        CHECK(result.tool_calls.empty());

        // Two turns never share an identity.
        request.seq = 8;
        CHECK(slot.run(roles, request).conversation_id == "conv-1256/subagent/assistant/8");
        request.parent_branch = "alternate";
        const auto alternate = slot.run(roles, request);
        CHECK(alternate.ok);
        CHECK(alternate.conversation_id != "conv-1256/subagent/assistant/8");
        request.parent_branch = "another";
        CHECK(slot.run(roles, request).conversation_id != alternate.conversation_id);
        request.parent_branch = "main";

        // A tool outside the role manifest never runs; the refusal is history.
        std::vector<std::string> executed;
        slot.set_tool_executor([&](const std::string & tool, const nlohmann::json &) {
            executed.push_back(tool);
            return nlohmann::json{{"ok", true}};
        });
        int round = 0;
        std::vector<std::string> second_history;
        slot.set_backend([&](const role_schema &, const std::string &,
                const std::string &, const std::vector<std::string> & history) {
            ++round;
            second_history = history;
            backend_reply reply;
            reply.ok = true;
            if (round == 1) {
                reply.wants_tool = true;
                reply.tool = "pty_exec"; // reviewer does not declare it
            } else {
                reply.output = "done";
            }
            return reply;
        });
        request.role = "reviewer";
        result = slot.run(roles, request);
        CHECK(result.ok && result.output == "done");
        CHECK(executed.empty()); // the denied tool never ran
        CHECK(result.tool_calls.empty());
        CHECK(second_history.size() == 1 &&
                second_history[0].find("refused") != std::string::npos);

        // A declared tool runs through the executor and its result joins history.
        round = 0;
        executed.clear();
        slot.set_backend([&](const role_schema &, const std::string &,
                const std::string &, const std::vector<std::string> & history) {
            ++round;
            backend_reply reply;
            reply.ok = true;
            if (round == 1) {
                reply.wants_tool = true;
                reply.tool = "read_file";
                reply.args = {{"path", "SKILL.md"}};
            } else {
                reply.output = history.empty() ? "" : "saw:" + history[0];
            }
            return reply;
        });
        result = slot.run(roles, request);
        CHECK(result.ok);
        CHECK(executed.size() == 1 && executed[0] == "read_file");
        CHECK(result.tool_calls.size() == 1 && result.tool_calls[0] == "read_file");
        CHECK(result.output.find("saw:tool read_file ->") == 0);
        // Callback failures remain typed delegated results, so the host can
        // durably record the failed role instead of losing its receipt.
        slot.set_backend([](const role_schema &, const std::string &, const std::string &,
                const std::vector<std::string> &) -> backend_reply { throw std::runtime_error("offline"); });
        result = slot.run(roles, request);
        CHECK(!result.ok && result.reason_code == "backend_failed");
        CHECK(result.output.empty());
        slot.set_backend([](const role_schema &, const std::string &, const std::string &,
                const std::vector<std::string> &) {
            backend_reply reply; reply.ok = true; reply.wants_tool = true; reply.tool = "read_file";
            return reply;
        });
        slot.set_tool_executor([](const std::string &, const nlohmann::json &) -> nlohmann::json {
            throw std::runtime_error("unavailable");
        });
        result = slot.run(roles, request);
        CHECK(!result.ok && result.reason_code == "tool_failed");
        CHECK(result.tool_calls == std::vector<std::string>{"read_file"});

        // The step budget is real: a backend that always wants a tool stops.
        slot.set_tool_executor([](const std::string &, const nlohmann::json &) {
            return nlohmann::json{{"ok", true}};
        });
        round = 0;
        role_schema bounded;
        bounded.name = "bounded";
        bounded.description = "two steps";
        bounded.allowed_tools = {"read_file"};
        bounded.max_steps = 2;
        CHECK(roles.register_role(bounded, &error));
        slot.set_backend([&](const role_schema &, const std::string &,
                const std::string &, const std::vector<std::string> &) {
            backend_reply reply;
            reply.ok = true;
            reply.wants_tool = true;
            reply.tool = "read_file";
            return reply;
        });
        request.role = "bounded";
        result = slot.run(roles, request);
        CHECK(!result.ok && result.reason_code == "budget_exhausted");
        CHECK(result.steps == 2);

        // The output is bounded by the role's byte budget.
        role_schema small;
        small.name = "small";
        small.description = "small output";
        small.max_output_bytes = 64;
        CHECK(roles.register_role(small, &error));
        slot.set_backend([&](const role_schema &, const std::string &,
                const std::string &, const std::vector<std::string> &) {
            backend_reply reply;
            reply.ok = true;
            reply.output = std::string(4096, 'x');
            return reply;
        });
        request.role = "small";
        result = slot.run(roles, request);
        CHECK(result.ok && result.output.size() == 64);

        // Backend failures surface with their reason, never as an empty success.
        slot.set_backend([](const role_schema &, const std::string &,
                const std::string &, const std::vector<std::string> &) {
            backend_reply reply;
            reply.ok = false;
            reply.error = "model ran out of memory";
            return reply;
        });
        result = slot.run(roles, request);
        CHECK(!result.ok && result.reason_code == "backend_failed");
        CHECK(result.error.find("out of memory") != std::string::npos);

        std::cout << "subagent-roles OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
