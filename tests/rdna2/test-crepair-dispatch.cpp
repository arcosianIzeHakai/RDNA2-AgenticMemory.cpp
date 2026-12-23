#include "server-agent-safety.h"

#include <iostream>
#include <stdexcept>
#include <string>

using json = nlohmann::json;
using server_agent_safety::CRepairDispatchGate;

namespace {

void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

// Model the dispatch boundary: the only path to the fake MCP counter is a
// successful result from the exact gate used by server_mcp_tool::invoke.
bool dispatch_if_verified(CRepairDispatchGate & gate, const std::string & scope,
        const json & schema, const json & args, int & dispatch_count,
        json & dispatched, json & receipt, CRepairDispatchGate::clock::time_point now) {
    json verified_args;
    if (!gate.preflight(scope, schema, args, verified_args, receipt, now)) return false;
    ++dispatch_count;
    dispatched = std::move(verified_args);
    return true;
}

json script_schema() {
    return {
        {"type", "object"},
        {"properties", {
            {"language", {{"type", "string"}, {"enum", {"python"}}}},
            {"code", {{"type", "string"}}},
            {"path", {{"type", "string"}}}
        }},
        {"required", {"language", "code", "path"}},
        {"additionalProperties", false}
    };
}

void test_invalid_never_dispatches_and_repair_is_explicit() {
    CRepairDispatchGate gate;
    const json schema = script_schema();
    const auto now = CRepairDispatchGate::clock::now();
    int dispatch_count = 0;
    json dispatched, receipt;
    const json invalid = {{"language", "python"}, {"code", "print('broken')}\n"}, {"path", "D:/safe.py"}};

    require(!dispatch_if_verified(gate, "python/run", schema, invalid, dispatch_count, dispatched, receipt, now),
            "invalid AST unexpectedly passed the live gate");
    require(dispatch_count == 0, "invalid code reached MCP dispatch");
    require(receipt.value("reason_code", std::string()) == "code_ast_validation_failed",
            "AST rejection did not provide the stable repair receipt");
    require(receipt.contains("crepair_ticket") && receipt["crepair_ticket"].is_string(),
            "AST rejection did not provide an opaque repair ticket");

    const std::string ticket = receipt["crepair_ticket"].get<std::string>();
    json corrected = invalid;
    corrected["code"] = "print('verified')\n";
    corrected["crepair_ticket"] = ticket;
    require(dispatch_if_verified(gate, "python/run", schema, corrected, dispatch_count, dispatched, receipt, now),
            "explicit valid repair candidate was not dispatched");
    require(dispatch_count == 1, "verified candidate did not reach dispatch exactly once");
    require(!dispatched.contains("crepair_ticket"), "internal repair ticket leaked to MCP");
    require(dispatched["code"] == corrected["code"], "MCP did not receive the verified candidate");
    require(receipt.value("repair_candidate_verified", false), "dispatch did not report completed verification");

    require(!dispatch_if_verified(gate, "python/run", schema, corrected, dispatch_count, dispatched, receipt, now),
            "one-time repair ticket was reusable");
    require(dispatch_count == 1, "replayed repair ticket reached MCP dispatch");
}

void test_ticket_is_bound_to_scope_and_non_code_arguments() {
    CRepairDispatchGate gate;
    const json schema = script_schema();
    const auto now = CRepairDispatchGate::clock::now();
    int dispatch_count = 0;
    json dispatched, receipt;
    const json invalid = {{"language", "python"}, {"code", "print('broken')}\n"}, {"path", "D:/safe.py"}};
    require(!dispatch_if_verified(gate, "python/run", schema, invalid, dispatch_count, dispatched, receipt, now),
            "invalid seed unexpectedly passed");
    const std::string ticket = receipt["crepair_ticket"].get<std::string>();
    json candidate = invalid;
    candidate["code"] = "print('verified')\n";
    candidate["crepair_ticket"] = ticket;

    require(!dispatch_if_verified(gate, "other/run", schema, candidate, dispatch_count, dispatched, receipt, now),
            "ticket crossed registered-tool scope");
    require(dispatch_count == 0, "cross-scope candidate reached MCP dispatch");

    candidate["path"] = "D:/other.py";
    require(!dispatch_if_verified(gate, "python/run", schema, candidate, dispatch_count, dispatched, receipt, now),
            "ticket allowed non-code arguments to change");
    require(dispatch_count == 0, "changed-argument candidate reached MCP dispatch");

    candidate["path"] = invalid["path"];
    require(dispatch_if_verified(gate, "python/run", schema, candidate, dispatch_count, dispatched, receipt, now),
            "scope and original arguments could not be restored for a valid candidate");
    require(dispatch_count == 1, "valid scoped candidate was not dispatched once");
}

void test_ticket_expiry_and_schema_extension() {
    CRepairDispatchGate gate;
    const json schema = script_schema();
    require(CRepairDispatchGate::supports_code_repair(schema), "code-capable schema was not recognized");
    const json client_schema = CRepairDispatchGate::client_schema(schema);
    require(client_schema["properties"].contains("crepair_ticket"), "repair ticket is absent from exposed schema");
    require(client_schema["required"] == schema["required"], "repair ticket was made mandatory");
    require(client_schema["additionalProperties"] == false, "closed schema was weakened");

    const auto now = CRepairDispatchGate::clock::now();
    int dispatch_count = 0;
    json dispatched, receipt;
    const json invalid = {{"language", "python"}, {"code", "print('broken')}\n"}, {"path", "D:/safe.py"}};
    require(!dispatch_if_verified(gate, "python/run", schema, invalid, dispatch_count, dispatched, receipt, now),
            "invalid seed unexpectedly passed");
    json candidate = invalid;
    candidate["code"] = "print('verified')\n";
    candidate["crepair_ticket"] = receipt["crepair_ticket"];
    require(!dispatch_if_verified(gate, "python/run", schema, candidate, dispatch_count, dispatched, receipt,
                    now + std::chrono::minutes(6)), "expired ticket was accepted");
    require(dispatch_count == 0, "expired repair ticket reached MCP dispatch");
}

void test_autonomous_detect_repair_verify() {
    CRepairDispatchGate gate;
    const json schema = script_schema();
    const auto now = CRepairDispatchGate::clock::now();
    int dispatch_count = 0;
    json dispatched, receipt;

    // Fenced code is unwrapped, revalidated and dispatched without a ticket.
    const json fenced = {{"language", "python"}, {"code", "```python\nprint('ok')\n```\n"}, {"path", "D:/safe.py"}};
    require(dispatch_if_verified(gate, "python/run", schema, fenced, dispatch_count, dispatched, receipt, now),
            "fenced valid code was not autonomously repaired");
    require(dispatch_count == 1, "autonomously repaired code did not dispatch exactly once");
    require(receipt.value("status", std::string()) == "verified" &&
            receipt.value("winning_transform", std::string()) == "strip_code_fences",
            "autonomous repair receipt missing the winning transform");
    require(dispatched["code"].get<std::string>().find("```") == std::string::npos, "code fence leaked to dispatch");

    // An unclosed delimiter is completed and verified.
    const json unbalanced = {{"language", "python"}, {"code", "def f(x):\n    if x:\n        return [x, x + 1\n"}, {"path", "D:/safe.py"}};
    require(dispatch_if_verified(gate, "python/run", schema, unbalanced, dispatch_count, dispatched, receipt, now),
            "unbalanced block was not autonomously repaired");
    require(dispatch_count == 2 && receipt.value("winning_transform", std::string()) == "balance_delimiters",
            "delimiter completion did not record its transform");
    require(!dispatched["code"].get<std::string>().empty() &&
            dispatched["code"].get<std::string>().back() == ']', "missing closer was not appended");

    // A model proposal is used only when it passes the same AST gate.
    gate.set_repair_generator([](const std::string &, const std::string &, const std::string &) {
        return std::string("print('model fixed')\n");
    });
    const json broken = {{"language", "python"}, {"code", "print('broken')}\n"}, {"path", "D:/safe.py"}};
    require(dispatch_if_verified(gate, "python/run", schema, broken, dispatch_count, dispatched, receipt, now),
            "verified model-assisted repair was not dispatched");
    require(dispatch_count == 3 && receipt.value("winning_transform", std::string()) == "model_rewrite",
            "model-assisted repair did not record its transform");

    // An invalid model proposal never dispatches; the explicit ticket path stays.
    gate.set_repair_generator([](const std::string &, const std::string &, const std::string &) {
        return std::string("print('still broken'}\n");
    });
    const json broken2 = {{"language", "python"}, {"code", "print('broken')}\n"}, {"path", "D:/safe2.py"}};
    require(!dispatch_if_verified(gate, "python/run", schema, broken2, dispatch_count, dispatched, receipt, now),
            "invalid model proposal passed the gate");
    require(dispatch_count == 3, "invalid model proposal reached dispatch");
    require(receipt.contains("crepair_ticket") && receipt.contains("autonomous_repair") &&
            receipt["autonomous_repair"].value("verified", true) == false,
            "rejected loop did not preserve the ticket path and its receipt");
}

void test_execution_feedback_is_bounded() {
    CRepairDispatchGate gate;
    const json schema = script_schema();
    const auto now = CRepairDispatchGate::clock::now();
    json receipt;

    // A successful execution is accepted and mints nothing.
    const json good = {{"language", "python"}, {"code", "print('ok')\n"}, {"path", "D:/safe.py"}};
    require(gate.postflight("python/run", schema, good, {{"ok", true}, {"exit_code", 0}}, receipt, now),
            "successful execution was rejected by postflight");
    require(receipt.value("status", std::string()) == "ok", "successful execution receipt is not ok");

    // A runtime failure opens the same bounded repair chain.
    const json failing = {{"language", "python"}, {"code", "raise SystemExit(2)\n"}, {"path", "D:/safe.py"}};
    const json execution = {{"ok", false}, {"exit_code", 2}, {"output", "boom"}};
    require(!gate.postflight("python/run", schema, failing, execution, receipt, now),
            "failed execution did not open a repair");
    require(receipt.value("reason_code", std::string()) == "code_execution_failed",
            "execution failure did not report its stable reason");
    require(receipt.contains("crepair_ticket"), "execution failure did not mint a ticket");
    require(receipt["execution"].value("exit_code", 0) == 2, "execution receipt lost the exit code");

    // The diagnostic is bounded in the receipt.
    const std::string huge(10000, 'e');
    require(!gate.postflight("python/run", schema, failing,
                    {{"ok", false}, {"exit_code", 1}, {"output", huge}}, receipt, now),
            "oversized diagnostic was not repaired");
    require(receipt["execution"]["diagnostic"].get<std::string>().size() <= 2048 + 3,
            "execution diagnostic was not bounded");

    // The execution-repair budget is finite: a third failure is terminal.
    require(!gate.postflight("python/run", schema, failing, execution, receipt, now),
            "third execution failure was not terminal");
    require(receipt.value("reason_code", std::string()) == "execution_repair_limit_reached",
            "exhausted execution repair was not reported");

    // Non-code arguments are not repaired.
    const json plain_schema = {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}};
    require(gate.postflight("fs/read", plain_schema, {{"path", "D:/x"}}, execution, receipt, now),
            "non-code failure entered the repair loop");
}

} // namespace

int main() {
    try {
        test_invalid_never_dispatches_and_repair_is_explicit();
        test_ticket_is_bound_to_scope_and_non_code_arguments();
        test_ticket_expiry_and_schema_extension();
        test_autonomous_detect_repair_verify();
        test_execution_feedback_is_bounded();
        std::cout << "CRepair dispatch gate: 5 groups passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
