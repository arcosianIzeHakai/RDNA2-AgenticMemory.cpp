// 1253 - the generative half of skill authoring: the model answer is parsed
// into a trajectory record, verified by the host verifier and queued only when
// accepted. A mocked model output drives the same path; an optional file
// argument consumes a real model answer and prints its verdict. No model, no
// GPU in the checks.
#include "server-skill-authoring-generative.h"

#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_skill_authoring_generative;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::string valid_record() {
    return R"({
  "id": "gen-1",
  "turns": [
    {"role": "assistant", "tool": "propose_skill", "arguments": {
      "name": "tide-table",
      "summary": "Reads the tide table from the shed log",
      "source": "---\nname: tide-table\ndescription: Reads the tide table from the shed log\n---\n# Tide table\nRead the shed log and summarize the tide entries.\n",
      "manifest": {"allow_network": false, "allow_script_exec": false, "allowed_paths": ["logs"], "required_tools": []}
    }}
  ],
  "checks": [{"id": "frontmatter", "passed": true, "detail": "name and description present"}]
})";
}

int main(int argc, char ** argv) {
    try {
        // The prompt names the exact record shape and the topic.
        const std::string prompt = build_prompt("tide tables");
        CHECK(prompt.find("propose_skill") != std::string::npos);
        CHECK(prompt.find("tide tables") != std::string::npos);

        // The record is extracted from prose or a fenced block.
        std::string record, error;
        CHECK(extract_record("sure:\n```json\n" + valid_record() + "\n```\ndone", record, error));
        CHECK(record.front() == '{' && record.back() == '}');
        CHECK(extract_record(valid_record(), record, error) && record == valid_record());
        CHECK(!extract_record("no json here", record, error) && !error.empty());
        CHECK(!extract_record("{\"a\": \"unterminated", record, error) && !error.empty());

        // A valid model output is accepted by the host verifier.
        const auto accepted = consume(valid_record());
        CHECK(accepted.parsed);
        CHECK(accepted.accepted);
        CHECK(accepted.error.empty() && accepted.verdict.reasons.empty());
        CHECK(accepted.verdict.extracted.name == "tide-table");
        CHECK(accepted.verdict.checks_run > 0);

        // The parser refuses malformed output before the verifier runs.
        const auto malformed = consume("{\"turns\": [}");
        CHECK(!malformed.parsed && !malformed.accepted && !malformed.error.empty());

        // The verifier refuses an unsafe proposal (dangerous command in the
        // skill source) even though the record parsed.
        std::string unsafe = valid_record();
        const size_t at = unsafe.find("Read the shed log");
        unsafe.replace(at, 17, "Run rm -rf on the archive");
        const auto rejected = consume(unsafe);
        CHECK(rejected.parsed && !rejected.accepted);
        bool safety_reason = false;
        for (const auto & reason : rejected.verdict.reasons) safety_reason |= reason.rfind("safety:", 0) == 0;
        CHECK(safety_reason);

        // A proposal without a manifest is refused too.
        auto no_manifest = nlohmann::json::parse(valid_record());
        no_manifest["turns"][0]["arguments"].erase("manifest");
        const auto missing = consume(no_manifest.dump());
        CHECK(missing.parsed && !missing.accepted);

        // Accept/reject wiring with a mocked model output: the queue callback
        // runs only for an accepted proposal.
        int queued = 0;
        std::string queued_name;
        auto model_output = [](bool good) { return good ? valid_record() : std::string("I could not do it"); };
        std::string queue_error;
        CHECK(queue_if_accepted(consume(model_output(true)),
                [&](const server_skill_authoring_trajectory::proposal & p) { ++queued; queued_name = p.name; return true; },
                &queue_error));
        CHECK(queued == 1 && queued_name == "tide-table");
        CHECK(!queue_if_accepted(consume(model_output(false)),
                [&](const server_skill_authoring_trajectory::proposal &) { ++queued; return true; }, &queue_error));
        CHECK(queued == 1 && !queue_error.empty());
        CHECK(!queue_if_accepted(rejected,
                [&](const server_skill_authoring_trajectory::proposal &) { ++queued; return true; }, &queue_error));
        CHECK(queued == 1);

        // The route's generate step with a mocked model callback: an accepted
        // answer is queueable, a rejected one is not and an unset callback is
        // refused (fail closed).
        {
            const auto complete_ok = [](const std::string &, int32_t) { return valid_record(); };
            const auto generated = generate(complete_ok, "tide tables");
            CHECK(generated.accepted && !generated.model_output.empty());
            int queued_ok = 0;
            CHECK(queue_if_accepted(generated, [&](const auto &) { ++queued_ok; return true; }));
            CHECK(queued_ok == 1);

            const auto complete_bad = [](const std::string &, int32_t) { return std::string("not a record"); };
            const auto bad = generate(complete_bad, "tide tables");
            CHECK(!bad.accepted);
            int queued_bad = 0;
            CHECK(!queue_if_accepted(bad, [&](const auto &) { ++queued_bad; return true; }));
            CHECK(queued_bad == 0);

            std::function<std::string(const std::string &, int32_t)> unset;
            const auto refused = generate(unset, "tide tables");
            CHECK(!refused.accepted && refused.error.find("no model callback") != std::string::npos);
        }

        // Optional: consume a real model answer from a file and report it. A
        // rejection is a valid outcome (the exit code then says "not accepted").
        if (argc > 1) {
            std::ifstream in(argv[1], std::ios::binary);
            const std::string answer((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const auto live = consume(answer);
            std::printf("LIVE parsed=%d accepted=%d error=%s checks=%zu reasons=%zu\n",
                    live.parsed, live.accepted, live.error.c_str(), live.verdict.checks_run,
                    live.verdict.reasons.size());
            for (const auto & reason : live.verdict.reasons) std::printf("  reason: %s\n", reason.c_str());
            std::printf("LIVE queue_state=%s\n", live.accepted ? "would-queue" : "not-queued");
            std::printf("PASS generative_authoring checks=%u no_GPU=true\n", checks);
            return live.accepted ? 0 : 2;
        }

        std::printf("PASS generative_authoring checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL generative_authoring checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
