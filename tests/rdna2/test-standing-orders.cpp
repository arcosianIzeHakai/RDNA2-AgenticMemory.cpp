// 1166 - standing-orders compiler: deterministic verbatim extraction with
// source ids, the predicate lexicon, advisory fallback and the preflight /
// final-response checks. Model-free.
#include "server-standing-orders.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace server_standing_orders;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

namespace {

const char * kOrders =
        "Please keep the workspace clean.\n"
        "Do not push to the remote repository.\n"
        "No resume of a checkpoint without operator approval.\n"
        "Do not stop working and do not generate a final response before all tasks have been completed.\n"
        "Never mention the internal build path in an answer.\n";

const standing_orders & compiled_orders() {
    static standing_orders orders;
    static bool done = false;
    if (!done) {
        std::string error;
        CHECK(orders.add_source("message:7", kOrders, &error));
        CHECK(error.empty());
        done = true;
    }
    return orders;
}

void test_verbatim_extraction_and_source_ids() {
    const auto & orders = compiled_orders();
    const auto & rules = orders.rules();
    CHECK(rules.size() == 4);
    for (const auto & r : rules) {
        CHECK(!r.id.empty());
        CHECK(r.source.source_id == "message:7");
        // The stored span is the exact source bytes, never a paraphrase.
        CHECK(r.source.offset + r.source.length <= std::string(kOrders).size());
        CHECK(std::string(kOrders).substr(r.source.offset, r.source.length) == r.verbatim);
        CHECK(r.source.length == r.verbatim.size());
    }
    // Rule ids are stable and ordered.
    CHECK(rules[0].id == "so-0000");
    CHECK(rules[1].id == "so-0001");
    CHECK(rules[2].id == "so-0002");
    CHECK(rules[3].id == "so-0003");
    // The declarative first line is not a rule.
    for (const auto & r : rules) CHECK(r.verbatim.find("keep the workspace clean") == std::string::npos);
    std::cout << "[ok] verbatim extraction with source ids\n";
}

void test_rule_families() {
    const auto & rules = compiled_orders().rules();
    CHECK(rules[0].family == rule_family::block_push);
    CHECK(rules[0].state == enforcement::enforced);
    CHECK(rules[1].family == rule_family::block_resume);
    CHECK(rules[1].state == enforcement::enforced);
    CHECK(rules[2].family == rule_family::block_final_response);
    CHECK(rules[2].state == enforcement::enforced);
    // Unmapped rules stay advisory, are kept, and never claim enforcement.
    CHECK(rules[3].family == rule_family::advisory);
    CHECK(rules[3].state == enforcement::advisory);
    CHECK(rules[3].predicates.empty());
    CHECK(rules[3].verbatim == "Never mention the internal build path in an answer");
    std::cout << "[ok] every rule family, advisory for unmapped\n";
}

void test_tool_blocks() {
    const auto & orders = compiled_orders();
    auto push = orders.check_tool("shell_exec", {{"command", "git push origin main"}});
    CHECK(push.blocked);
    CHECK(push.rule_id == "so-0000");
    CHECK(push.source_id == "message:7");
    CHECK(push.verbatim == "Do not push to the remote repository");
    CHECK(push.reason.find("Do not push") != std::string::npos);
    CHECK(push.reason.find("message:7") != std::string::npos);

    CHECK(orders.check_tool("git_push", {{"remote", "origin"}}).blocked);
    CHECK(orders.check_tool("pty_exec", {{"command", "git push --force"}}).blocked);

    auto resume_tool = orders.check_tool("checkpoint_resume", {{"id", "ck-1"}});
    CHECK(resume_tool.blocked);
    CHECK(resume_tool.rule_id == "so-0001");
    CHECK(orders.check_action("resume").blocked);
    CHECK(!orders.check_action("checkpoint").blocked);

    // No false positives: ordinary read/search tools never trip the push or
    // resume predicates.
    CHECK(!orders.check_tool("read_file", {{"path", "notes/push-list.txt"}}).blocked);
    CHECK(!orders.check_tool("repo_search", {{"query", "git push documentation"}}).blocked);
    CHECK(!orders.check_tool("get_range", {{"path", "src/resume.cpp"}}).blocked);
    CHECK(!orders.check_tool("hw_telemetry", nlohmann::json::object()).blocked);
    std::cout << "[ok] tool and action blocks without false positives\n";
}

void test_final_response_block() {
    const auto & orders = compiled_orders();
    auto blocked = orders.check_final_response(true);
    CHECK(blocked.blocked);
    CHECK(blocked.rule_id == "so-0002");
    CHECK(blocked.verbatim.find("final response") != std::string::npos);
    CHECK(blocked.source_id == "message:7");
    // After every declared task completed the same order permits the response.
    CHECK(!orders.check_final_response(false).blocked);

    // Without an order that covers final responses, an open task is not
    // blocked by the unrelated push/resume rules.
    standing_orders push_only;
    std::string error;
    CHECK(push_only.add_source("message:1", "Do not push.", &error));
    CHECK(!push_only.check_final_response(true).blocked);
    std::cout << "[ok] final response blocked before completion, allowed after\n";
}

void test_persistence() {
    const auto & orders = compiled_orders();
    const std::string payload = orders.serialize();
    standing_orders reloaded;
    std::string error;
    CHECK(reloaded.deserialize(payload, &error));
    CHECK(error.empty());
    CHECK(reloaded.rules().size() == orders.rules().size());
    for (std::size_t i = 0; i < reloaded.rules().size(); ++i) {
        CHECK(reloaded.rules()[i].verbatim == orders.rules()[i].verbatim);
        CHECK(reloaded.rules()[i].source.source_id == orders.rules()[i].source.source_id);
        CHECK(reloaded.rules()[i].source.offset == orders.rules()[i].source.offset);
        CHECK(reloaded.rules()[i].state == orders.rules()[i].state);
    }
    CHECK(reloaded.check_tool("shell_exec", {{"command", "git push"}}).blocked);
    CHECK(reloaded.check_final_response(true).blocked);

    // A tampered/unknown payload is refused, not silently ignored.
    standing_orders bad;
    CHECK(!bad.deserialize("{\"schema\":\"nope\"}", &error));
    CHECK(!error.empty());
    CHECK(!bad.deserialize("not json", &error));

    // Status keeps the verbatim rules and the enforcement split.
    const auto status = orders.status_json();
    CHECK(status.at("rules").get<std::size_t>() == 4);
    CHECK(status.at("enforced").get<std::size_t>() == 3);
    CHECK(status.at("advisory").get<std::size_t>() == 1);
    CHECK(status.at("list").is_array());
    std::cout << "[ok] persistence and status\n";
}

void test_shared_instance() {
    install_shared(nullptr);
    CHECK(!check_shared_tool("shell_exec", {{"command", "git push"}}).blocked);
    auto orders = std::make_shared<standing_orders>();
    std::string error;
    CHECK(orders->add_source("file:D:/orders.md", "Never push to main.", &error));
    install_shared(orders);
    auto blocked = check_shared_tool("shell_exec", {{"command", "git push origin main"}});
    CHECK(blocked.blocked);
    CHECK(blocked.source_id == "file:D:/orders.md");
    CHECK(check_shared_final_response(true).blocked == false); // no final-response rule
    install_shared(nullptr);
    std::cout << "[ok] shared preflight instance\n";
}

} // namespace

int main() {
    try {
        test_verbatim_extraction_and_source_ids();
        test_rule_families();
        test_tool_blocks();
        test_final_response_block();
        test_persistence();
        test_shared_instance();
        std::cout << "PASS test-standing-orders checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-standing-orders checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
