#include "server-agent-safety.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_agent_safety;
namespace fs = std::filesystem;

static void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

int main(int argc, char ** argv) {
    try {
        require(argc == 2, "pass a D: scratch directory for ledger files");
        const fs::path scratch(argv[1]);
        fs::create_directories(scratch);
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path ledger_path = scratch / ("agent-ledger-" + std::to_string(nonce) + ".jsonl");
        const fs::path tampered_path = scratch / ("agent-ledger-tampered-" + std::to_string(nonce) + ".jsonl");
        const fs::path bounded_path = scratch / ("agent-ledger-bounded-" + std::to_string(nonce) + ".jsonl");

        AgentLedger ledger;
        std::string error;
        require(ledger.open_persistent(ledger_path.string(), 8, 64 * 1024, &error), "open new ledger: " + error);
        ledger.append_event("run-A", "run_start", 10, {{"model", "test"}, {"api_key", "do-not-store"}});
        ledger.append_event("run-A", "step", 11, {{"step", 1}, {"nested", {{"access_token", "also-secret"}}}});
        ledger.append_event("run-A", "tool_call", 12, {{"tool_name", "read_file"}});
        require(ledger.verify_chain(&error), "new chain invalid: " + error);
        require(ledger.events()[0].payload.at("api_key") == "[REDACTED]", "sensitive key was not redacted");
        require(ledger.events()[1].payload.at("nested").at("access_token") == "[REDACTED]", "nested sensitive key was not redacted");

        {
            std::ifstream persisted(ledger_path, std::ios::binary);
            const std::string file((std::istreambuf_iterator<char>(persisted)), std::istreambuf_iterator<char>());
            require(file.find("do-not-store") == std::string::npos && file.find("also-secret") == std::string::npos,
                    "persistent ledger contains a secret value");
        }

        AgentLedger recovered;
        require(recovered.open_persistent(ledger_path.string(), 8, 64 * 1024, &error), "recovery failed: " + error);
        require(recovered.events().size() == 3 && recovered.head_hash() == ledger.head_hash(), "recovered chain differs");
        const auto expected = ReplayEngine::replay_until(ledger, 2);
        const auto actual = ReplayEngine::replay_until(recovered, 2);
        require(actual.valid && actual.last_seq_no == expected.last_seq_no && actual.head_hash == expected.head_hash &&
                actual.active_run_id == expected.active_run_id && actual.step_count == expected.step_count &&
                actual.compaction_count == expected.compaction_count && actual.tool_calls == expected.tool_calls,
                "replay after recovery is not deterministic");

        fs::copy_file(ledger_path, tampered_path);
        {
            std::fstream edit(tampered_path, std::ios::binary | std::ios::in | std::ios::out);
            std::string tampered((std::istreambuf_iterator<char>(edit)), std::istreambuf_iterator<char>());
            edit.clear();
            edit.seekp(0);
            const size_t at = tampered.find("read_file");
            require(at != std::string::npos, "test fixture missing event payload");
            tampered.replace(at, std::string("read_file").size(), "edit_file");
            edit.write(tampered.data(), static_cast<std::streamsize>(tampered.size()));
            edit.close();
        }
        AgentLedger rejected;
        require(!rejected.open_persistent(tampered_path.string(), 8, 64 * 1024, &error), "tampered chain was accepted");
        AgentLedger tampered_replay;
        tampered_replay.append_event("run-A", "step", 10, {{"step", 1}});
        tampered_replay.mutable_events_for_testing()[0].payload["step"] = 2;
        require(!ReplayEngine::replay_until(tampered_replay, 99).valid, "replay accepted an invalid chain");

        AgentLedger bounded;
        require(bounded.open_persistent(bounded_path.string(), 1, 4096, &error), "open bounded ledger: " + error);
        bounded.append_event("run-B", "step", 20, {{"step", 1}});
        bool bound_hit = false;
        try { bounded.append_event("run-B", "step", 21, {{"step", 2}}); }
        catch (const std::length_error &) { bound_hit = true; }
        require(bound_hit && bounded.events().size() == 1, "event bound was not enforced");
        AgentLedger bounded_recovered;
        require(bounded_recovered.open_persistent(bounded_path.string(), 1, 4096, &error), "bounded chain recovery failed: " + error);
        require(bounded_recovered.events().size() == 1, "failed append altered persisted chain");

        // 1181 - Edge over CDP actions are recorded in the same hash chain,
        // and a Runtime.evaluate DOM response is parsed into HTML.
        const fs::path browser_path = scratch / ("cdp-actions-" + std::to_string(nonce) + ".jsonl");
        AgentLedger browser;
        require(browser.open_persistent(browser_path.string(), 8, 64 * 1024, &error), "open browser ledger: " + error);
        CdpActionLedger actions(browser, "edge-run");
        cdp_action_record nav;
        nav.method = "Page.navigate";
        nav.target_path = "/devtools/page/ABC";
        nav.params_summary = {{"url", "http://127.0.0.1:8000/"}, {"api_key", "do-not-log"}};
        nav.ok = true;
        nav.response_bytes = 42;
        const auto nav_event = actions.record(nav, 100);
        cdp_action_record eval;
        eval.method = "Runtime.evaluate";
        eval.ok = false;
        eval.response_bytes = 7;
        eval.error = "CDP endpoint unreachable";
        const auto eval_event = actions.record(eval, 101);
        require(nav_event.event_type == "browser_action" && eval_event.event_type == "browser_action",
                "CDP actions are not recorded as browser_action events");
        require(nav_event.payload.at("method") == "Page.navigate" && nav_event.payload.at("ok") == true &&
                nav_event.payload.at("response_bytes") == 42, "CDP action payload lost fields");
        require(nav_event.payload.at("params").at("api_key") == "[REDACTED]",
                "CDP action params were not redacted");
        require(eval_event.payload.at("ok") == false && eval_event.payload.at("error") == "CDP endpoint unreachable",
                "failed CDP action lost its error");
        require(browser.verify_chain(&error), "browser ledger chain invalid: " + error);

        std::string dom_html, dom_error;
        nlohmann::json good_eval;
        good_eval["id"] = 1;
        good_eval["result"]["result"]["type"] = "string";
        good_eval["result"]["result"]["value"] = "<p>hi</p>";
        require(CdpActionLedger::dom_html_from_evaluate_result(good_eval, dom_html, dom_error) &&
                dom_html == "<p>hi</p>", "CDP evaluate result was not extracted");
        nlohmann::json proto_err;
        proto_err["id"] = 1;
        proto_err["error"]["message"] = "no target";
        require(!CdpActionLedger::dom_html_from_evaluate_result(proto_err, dom_html, dom_error) &&
                dom_error.find("no target") != std::string::npos, "CDP protocol error was accepted");
        nlohmann::json js_err;
        js_err["id"] = 2;
        js_err["result"]["exceptionDetails"]["text"] = "boom";
        js_err["result"]["result"]["type"] = "object";
        require(!CdpActionLedger::dom_html_from_evaluate_result(js_err, dom_html, dom_error) &&
                dom_error.find("boom") != std::string::npos, "CDP JS exception was accepted");

        AgentLedger browser_recovered;
        require(browser_recovered.open_persistent(browser_path.string(), 8, 64 * 1024, &error),
                "browser ledger recovery failed: " + error);
        require(browser_recovered.events().size() == 2 && browser_recovered.head_hash() == browser.head_hash(),
                "browser ledger chain did not recover");

        // 1156 - a counterfactual projects one override event onto the
        // recorded prefix and reports the exact divergence.
        {
            AgentLedger cf_ledger;
            cf_ledger.append_event("run-CF", "step", 100, {{"prompt", "original"}});
            cf_ledger.append_event("run-CF", "tool_call", 101, {{"tool_name", "read_file"}});
            cf_ledger.append_event("run-OTHER", "step", 102, {{"ignored", true}});
            const auto plan = plan_counterfactual(cf_ledger, "run-CF", 2, {{"prompt", "changed"}});
            require(plan.valid && !plan.identical, "counterfactual plan did not diverge");
            require(plan.prefix_events == 2, "counterfactual consumed the wrong prefix");
            require(plan.projected_only.size() == 1 &&
                    plan.projected_only[0].find("counterfactual_override") == 0,
                    "counterfactual did not project exactly one override event");
            require(plan.to_json().at("override").at("payload").at("prompt") == "changed",
                    "counterfactual override payload was lost");
            require(!plan_counterfactual(cf_ledger, "run-MISSING", 2, {{"prompt", "x"}}).valid,
                    "counterfactual accepted a run with no events");
            require(!plan_counterfactual(cf_ledger, "run-CF", 2, nlohmann::json::object()).valid,
                    "counterfactual accepted an empty override");
        }

        for (const auto & path : {ledger_path, tampered_path, bounded_path, browser_path}) fs::remove(path);
        std::cout << "[PASS] AgentLedger durable recovery, chain verification, redaction, replay, bounds, CDP action records and counterfactual plans\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "[FAIL] " << ex.what() << '\n';
        return 1;
    }
}
