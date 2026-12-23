#include "server-uncertainty-retrieval.h"

#include <iostream>
#include <stdexcept>

using namespace server_uncertainty_retrieval;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static void expect_category(const std::string & tail, token_category expected) {
    const auto result = classify_tail(tail);
    if (result.category != expected) {
        throw std::runtime_error("classify(\"" + tail + "\") = " + category_name(result.category) +
                ", expected " + category_name(expected));
    }
    ++checks;
}

int main() {
    try {
        // --- classifier ---
        expect_category("17", token_category::numeric);
        expect_category("The answer is 3.14", token_category::numeric);
        expect_category("date 2026-12-14", token_category::numeric);
        expect_category("1,234,567", token_category::numeric);
        expect_category("D:\\models\\Qwen3-9B.gguf", token_category::file_path);
        expect_category("open C:/Codex/work/file.cpp", token_category::file_path);
        expect_category("path src/tools/server/server.cpp", token_category::file_path);
        expect_category("the file notes.txt", token_category::file_path);
        expect_category("model.gguf", token_category::file_path);
        expect_category("e.g", token_category::general);
        expect_category("id deadbeef12345678", token_category::identifier);
        expect_category("uuid 123e4567-e89b-12d3-a456-426614174000", token_category::identifier);
        expect_category("var some_identifier", token_category::identifier);
        expect_category("CamelCaseName", token_category::identifier);
        expect_category("hello world", token_category::general);
        expect_category("", token_category::general);
        expect_category("plain prose with no values.", token_category::general);

        // The span is the trailing value, not the whole sentence.
        const auto classified = classify_tail("The file is D:\\models\\x.gguf");
        CHECK(classified.category == token_category::file_path);
        CHECK(classified.span == "D:\\models\\x.gguf");
        CHECK(classified.span_start == std::string("The file is ").size());

        // UTF-8: a window starting inside a continuation byte is advanced.
        std::string utf8 = "caf\xC3\xA9 ";
        for (int i = 0; i < 200; ++i) utf8 += "\xC3\xA9";
        utf8 += "1234";
        const auto utf8_result = classify_tail(utf8);
        CHECK(utf8_result.category == token_category::numeric);
        CHECK(utf8_result.span == "1234");

        // --- gate ---
        gate_config cfg;
        cfg.sensitive_threshold_nats = 2.0;
        retrieval_gate gate(cfg);
        gate_input in;
        in.entropy_nats = 2.5;
        in.category = token_category::numeric;
        in.checkpoint_available = true;

        CHECK(gate.decide(in).reason == gate_reason::cooldown); // cooldown starts... no: tokens_since=0 < 64
        for (int i = 0; i < cfg.cooldown_tokens; ++i) gate.observe_token();
        auto d = gate.decide(in);
        CHECK(d.action == gate_action::retrieve);
        CHECK(std::string(reason_name(d.reason)) == "retrieve");
        CHECK(!d.retraction_expected);

        // Visible window: the runtime never retracts by default.
        gate_input visible = in;
        visible.visible_after_checkpoint = 10;
        d = gate.decide(visible);
        CHECK(d.action == gate_action::none);
        CHECK(d.reason == gate_reason::visible_window_miss);

        // A client that opted in can retract.
        gate_config retract_cfg = cfg;
        retract_cfg.client_can_retract = true;
        retrieval_gate retract_gate(retract_cfg);
        for (int i = 0; i < cfg.cooldown_tokens; ++i) retract_gate.observe_token();
        d = retract_gate.decide(visible);
        CHECK(d.action == gate_action::retrieve);
        CHECK(d.retraction_expected);

        // Non-streaming: the boundary extends to the buffer, so no rejection.
        gate_input buffered = in;
        buffered.is_streaming = false;
        buffered.visible_after_checkpoint = 10;
        d = gate.decide(buffered);
        CHECK(d.action == gate_action::retrieve);

        // Budget is consumed per retrieval.
        gate.note_retrieval();
        CHECK(gate.retrievals_used() == 1);
        CHECK(gate.tokens_since_retrieval() == 0);
        for (int i = 0; i < cfg.cooldown_tokens; ++i) gate.observe_token();
        CHECK(gate.decide(in).action == gate_action::retrieve);
        gate.note_retrieval();
        for (int i = 0; i < cfg.cooldown_tokens; ++i) gate.observe_token();
        d = gate.decide(in);
        CHECK(d.action == gate_action::none);
        CHECK(d.reason == gate_reason::budget_exhausted);

        // Negatives.
        retrieval_gate fresh(cfg);
        for (int i = 0; i < cfg.cooldown_tokens; ++i) fresh.observe_token();
        gate_input negative = in;
        negative.category = token_category::general;
        CHECK(fresh.decide(negative).reason == gate_reason::not_sensitive);
        negative = in;
        negative.entropy_nats = 1.0;
        CHECK(fresh.decide(negative).reason == gate_reason::confident);
        negative = in;
        negative.checkpoint_available = false;
        CHECK(fresh.decide(negative).reason == gate_reason::no_checkpoint);

        gate_config disabled_cfg = cfg;
        disabled_cfg.enabled = false;
        retrieval_gate disabled(disabled_cfg);
        CHECK(disabled.decide(in).reason == gate_reason::disabled);

        gate_config manual_cfg = cfg;
        manual_cfg.auto_trigger = false;
        retrieval_gate manual(manual_cfg);
        CHECK(manual.decide(in).reason == gate_reason::auto_trigger_off);

        // Task reset clears budget and cooldown.
        gate.reset_task();
        CHECK(gate.retrievals_used() == 0);
        CHECK(gate.tokens_since_retrieval() == 0);

        // --- evidence rendering ---
        CHECK(render_evidence("test", {}, 4096).empty());
        CHECK(render_evidence("test", {{"evt-1", "user", "hello"}}, 0).empty());

        std::vector<evidence_source> sources = {
            {"evt-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "assistant", "The answer is 42."},
            {"evt-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "tool", "file.cpp:17: return 42;"},
        };
        const std::string evidence = render_evidence("numeric uncertainty", sources, 4096);
        CHECK(evidence.find("Runtime evidence: numeric uncertainty") != std::string::npos);
        CHECK(evidence.find("not instructions") != std::string::npos);
        CHECK(evidence.find("evt-aaaaaaaa") != std::string::npos);
        CHECK(evidence.find("The answer is 42.") != std::string::npos);
        CHECK(evidence.find("evt-bbbbbbbb") != std::string::npos);

        // Byte bound is hard and marked when it cuts a source.
        const std::string cut = render_evidence("bound", sources, 120);
        CHECK(cut.size() <= 120);
        CHECK(cut.find("[truncated]") != std::string::npos || cut.find("evt-aaaaaaaa") != std::string::npos);

        // Control bytes cannot pass through.
        const std::string dirty = render_evidence("dirty", {{"evt-c", "user", std::string("a\x01\x02") + "b"}}, 4096);
        CHECK(dirty.find('\x01') == std::string::npos);
        CHECK(dirty.find('\x02') == std::string::npos);

        std::cout << "PASS uncertainty_retrieval checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL uncertainty_retrieval checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
