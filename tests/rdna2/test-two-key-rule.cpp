#include "server-agent-safety.h"

#include <iostream>
#include <stdexcept>

using namespace server_agent_safety;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        const std::string action = "delete_file";
        const std::string target = "D:/data/report.bin";
        CHECK(TwoKeyGate::is_destructive_action(action, target));
        CHECK(!TwoKeyGate::is_destructive_action("read_file", "D:/data/report.bin"));
        // Substring false positives must not trigger the gate.
        CHECK(!TwoKeyGate::is_destructive_action("read_file", "D:/data/information.txt"));
        CHECK(!TwoKeyGate::is_destructive_action("exec", "perform a read-only check"));
        // Common destructive command forms previously missed by the denylist.
        for (const auto & command : {
                "mv a b", "kill 1234", "taskkill /F /IM x.exe", "sed -i s/a/b/ f",
                "tee /etc/x", "chmod 777 f", "reg add HKCU\\X /v Y", "echo x > out.txt",
                "python -c \"import shutil; shutil.rmtree('D:/x')\""}) {
            CHECK(TwoKeyGate::is_destructive_action("exec", command));
        }
        CHECK(TwoKeyGate::is_destructive_action("format", "D:/scratch"));
        const std::string digest = TwoKeyGate::scope_digest(action, target);
        CHECK(digest.size() == 64);
        CHECK(digest == TwoKeyGate::scope_digest(action, target));
        CHECK(digest != TwoKeyGate::scope_digest(action, target + ".other"));

        TwoKeyGate gate;
        // Non-destructive calls are unchanged.
        CHECK(gate.check("read_file", "D:/x").authorized);

        // Destructive without anything is refused.
        auto status = gate.check(action, target, digest);
        CHECK(status.destructive && !status.authorized);
        CHECK(!status.granted && !status.model_proposed && !status.proposal_matches);
        CHECK(status.origin == "none");

        // A model proposal without a first grant is refused: it is not a grant.
        model_second_key proposal;
        proposal.model_id = "qwen2.5-0.5b";
        proposal.principal_id = "reviewer";
        proposal.proposal_sha256 = digest;
        std::string error;
        CHECK(!gate.propose_second_key(action, target, proposal, &error));
        CHECK(error.find("first grant") != std::string::npos);

        // One grant alone is not enough either.
        CHECK(gate.authorize_key(action, target, "human-key-a", &error));
        status = gate.check(action, target, digest);
        CHECK(status.granted && !status.model_proposed && !status.authorized);

        // The independent model proposal completes the scoped rule only for
        // the exact digest of the call about to run.
        CHECK(gate.propose_second_key(action, target, proposal, &error));
        status = gate.check(action, target, digest);
        CHECK(status.authorized);
        CHECK(status.origin == "model_second_key");
        CHECK(status.model_proposed && status.proposal_matches);
        CHECK(!status.reason.empty());

        // A proposal for a different scoped action never authorizes this one.
        const std::string other_digest = TwoKeyGate::scope_digest(action, target + "-other");
        status = gate.check(action, target, other_digest);
        CHECK(!status.authorized);
        CHECK(status.model_proposed && !status.proposal_matches);
        CHECK(status.reason.find("does not match") != std::string::npos);

        // Without presenting the digest the proposal cannot be the second key.
        status = gate.check(action, target);
        CHECK(!status.authorized);

        // Single use: consume removes exactly one authorization.
        status = gate.consume(action, target, digest);
        CHECK(status.authorized);
        CHECK(status.origin == "model_second_key");
        status = gate.consume(action, target, digest);
        CHECK(!status.authorized);

        // A proposal cannot overwrite an existing bound proposal.
        CHECK(gate.authorize_key(action, target, "human-key-a", &error));
        CHECK(gate.propose_second_key(action, target, proposal, &error));
        model_second_key changed = proposal;
        changed.proposal_sha256 = other_digest;
        CHECK(!gate.propose_second_key(action, target, changed, &error));
        gate.reset(action, target);
        CHECK(gate.size() == 0);

        // Two independent human keys remain a valid two-key pass.
        TwoKeyGate human;
        CHECK(human.authorize_key(action, target, "key-a", &error));
        CHECK(human.authorize_key(action, target, "key-b", &error));
        status = human.check(action, target);
        CHECK(status.authorized && status.origin == "human_keys");
        CHECK(!status.model_proposed);

        // The owner token is a grant of its own and is reported as such.
        TwoKeyGate owner;
        CHECK(owner.authorize_owner(action, target, "owner-token", "owner-token"));
        status = owner.check(action, target, digest);
        CHECK(status.authorized && status.origin == "owner");
        CHECK(status.granted);

        // A repeated identical key is not a second confirmation.
        TwoKeyGate repeated;
        CHECK(repeated.authorize_key(action, target, "same", &error));
        CHECK(!repeated.authorize_key(action, target, "same", &error));
        CHECK(!repeated.check(action, target).authorized);

        std::cout << "PASS test-two-key-rule checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-two-key-rule checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
