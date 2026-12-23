// 1134 - Persona by adapter: CPU-side contract.
//
// Covers the per-persona / per-skill adapter selection, the order-sensitive
// adapter identity, its binding into snapshot keys (both the auto-SSD
// environment lock and the checkpoint registry), and the registry lifecycle.
#include "../../common/environment-lock.h"
#include "../../tools/server/server-checkpoint-registry.h"
#include "../../tools/server/server-persona-adapters.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_persona_adapters;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static persona make_persona(const std::string & name, std::vector<adapter_ref> adapters,
        const std::string & cvec = {}, float cvec_scale = 0.0f) {
    persona p;
    p.name = name;
    p.adapters = std::move(adapters);
    p.control_vector_id = cvec;
    p.control_vector_scale = cvec_scale;
    return p;
}

int main() {
    try {
        registry reg;
        std::string error;

        // Lifecycle and validation.
        CHECK(!reg.register_persona(make_persona("", {{"a"}}), &error));
        CHECK(error.find("non-empty") != std::string::npos);
        CHECK(!reg.register_persona(make_persona("dup", {{"a"}, {"a"}}), &error));
        CHECK(error.find("duplicate") != std::string::npos);
        CHECK(!reg.register_persona(make_persona("nan", {{"a", "", "", std::nanf("")}}), &error));
        CHECK(!reg.bind_skill("search", "missing", &error));
        CHECK(!reg.set_default_persona("missing"));

        CHECK(reg.register_persona(make_persona("coder",
                {{"lora-code-a", "code-a.gguf", "aaaa", 1.0f}, {"lora-code-b", "code-b.gguf", "bbbb", 0.5f}}),
                &error));
        CHECK(reg.register_persona(make_persona("writer", {{"lora-write", "write.gguf", "cccc", 0.75f}},
                "cvec-formal", 0.25f), &error));
        CHECK(reg.register_persona(make_persona("reviewer", {{"lora-review", "", "dddd", 1.0f}}), &error));
        CHECK(reg.list_personas().size() == 3);
        CHECK(reg.bind_skill("code_review", "reviewer", &error));
        CHECK(reg.bind_skill("write_docs", "writer", &error));
        CHECK(reg.set_default_persona("coder"));
        CHECK(reg.default_persona() == "coder");

        // Selection precedence: request > first bound skill > default.
        {
            const selection by_request = reg.select("writer", {"code_review"});
            CHECK(by_request.source == selection_source::request);
            CHECK(by_request.persona == "writer");
            CHECK(by_request.adapters.size() == 1);
            CHECK(by_request.control_vector_id == "cvec-formal");
            CHECK(!by_request.request_missed);

            const selection by_skill = reg.select("", {"unknown_skill", "code_review"});
            CHECK(by_skill.source == selection_source::skill);
            CHECK(by_skill.persona == "reviewer");
            CHECK(by_skill.source_detail == "code_review");

            const selection by_default = reg.select("", {});
            CHECK(by_default.source == selection_source::default_persona);
            CHECK(by_default.persona == "coder");
            CHECK(by_default.adapters.size() == 2);

            const selection missed = reg.select("ghost", {});
            CHECK(missed.request_missed);
            CHECK(missed.persona == "coder"); // fell through to default
            CHECK(missed.source == selection_source::default_persona);

            CHECK(reg.select("", {}).empty() == false);

            reg.set_default_persona("");
            const selection none = reg.select("ghost", {});
            CHECK(none.empty());
            CHECK(none.source == selection_source::none);
            reg.set_default_persona("coder");
        }

        // Identity is order- and scale-sensitive and stable otherwise.
        {
            const selection coder = reg.select("coder", {});
            const selection writer = reg.select("writer", {});
            CHECK(adapter_identity(coder) == adapter_identity(reg.select("coder", {})));
            CHECK(adapter_identity(coder) != adapter_identity(writer));
            CHECK(adapter_identity(coder).size() == 64);

            registry reordered;
            CHECK(reordered.register_persona(make_persona("coder",
                    {{"lora-code-b", "code-b.gguf", "bbbb", 0.5f}, {"lora-code-a", "code-a.gguf", "aaaa", 1.0f}})));
            CHECK(adapter_identity(reordered.select("coder", {})) != adapter_identity(coder));

            registry rescaled;
            CHECK(rescaled.register_persona(make_persona("coder",
                    {{"lora-code-a", "code-a.gguf", "aaaa", 1.0f}, {"lora-code-b", "code-b.gguf", "bbbb", 0.25f}})));
            CHECK(adapter_identity(rescaled.select("coder", {})) != adapter_identity(coder));

            // A different adapter *content* under the same id forks the identity.
            registry rehashed;
            CHECK(rehashed.register_persona(make_persona("coder",
                    {{"lora-code-a", "code-a.gguf", "zzzz", 1.0f}, {"lora-code-b", "code-b.gguf", "bbbb", 0.5f}})));
            CHECK(adapter_identity(rehashed.select("coder", {})) != adapter_identity(coder));

            const selection empty;
            CHECK(adapter_identity(empty) == "none");

            // Snapshot key: base identity participates, equal stacks agree.
            const std::string base = "model-abc:chat:steer:7";
            CHECK(snapshot_key(base, coder) == snapshot_key(base, reg.select("coder", {})));
            CHECK(snapshot_key(base, coder) != snapshot_key(base, writer));
            CHECK(snapshot_key(base, coder) != snapshot_key("model-abc:chat:steer:8", coder));
            CHECK(snapshot_key(base, coder).size() == 64);

            // Environment-lock adapter strings are the persona's stack.
            const auto coder_env = environment_adapter_strings(coder);
            CHECK(coder_env.size() == 2);
            CHECK(coder_env[0].find("lora-code-a@1.000000#aaaa") == 0);
            const auto writer_env = environment_adapter_strings(writer);
            CHECK(writer_env.size() == 2); // one adapter + one control vector
            CHECK(writer_env.back().find("cvec:cvec-formal@0.250000") == 0);
        }

        // Binding into the real auto-SSD environment-lock key: adapters are a
        // hashed component, so a persona change must change the key, and an
        // identical persona must reproduce it exactly.
        {
            common_environment_manifest manifest;
            manifest.model = "model-identity";
            manifest.chat_template = "template-identity";
            manifest.tool_manifest = "tools-identity";
            manifest.runtime = "runtime-identity";
            manifest.adapters = environment_adapter_strings(reg.select("coder", {}));
            const std::string coder_key = common_environment_lock_key(manifest);

            manifest.adapters = environment_adapter_strings(reg.select("writer", {}));
            const std::string writer_key = common_environment_lock_key(manifest);
            CHECK(coder_key.size() == 64);
            CHECK(coder_key != writer_key);

            manifest.adapters = environment_adapter_strings(reg.select("coder", {}));
            CHECK(common_environment_lock_key(manifest) == coder_key);

            // Dropping the persona must return the no-adapter lock.
            manifest.adapters.clear();
            const std::string plain_key = common_environment_lock_key(manifest);
            CHECK(plain_key != coder_key && plain_key != writer_key);
        }

        // Checkpoint registry: a KV snapshot is bound to the adapter stack it
        // was written under and cannot be restored or forked under another.
        {
            server_checkpoint_registry::registry checkpoints;
            const std::string coder_id = adapter_identity(reg.select("coder", {}));
            const std::string writer_id = adapter_identity(reg.select("writer", {}));

            checkpoints.set_active_adapter_identity(coder_id);
            CHECK(checkpoints.active_adapter_identity() == coder_id);

            server_checkpoint_registry::entry e;
            e.conversation_id = "conv";
            e.branch_id = "main";
            e.token_position = 128;
            e.k = server_checkpoint_registry::kind::prompt_boundary;
            e.adapter_identity = coder_id;
            const std::string id = checkpoints.add(e);
            CHECK(!id.empty());

            std::string rerr;
            server_checkpoint_registry::error_code code = server_checkpoint_registry::error_code::none;
            CHECK(checkpoints.request_restore(id, rerr, &code));
            CHECK(code == server_checkpoint_registry::error_code::none);
            CHECK(checkpoints.pop_restore(id));

            // Hot-swapping to another persona refuses the restore.
            checkpoints.set_active_adapter_identity(writer_id);
            CHECK(!checkpoints.request_restore(id, rerr, &code));
            CHECK(code == server_checkpoint_registry::error_code::adapter_mismatch);
            CHECK(rerr.find("adapter_mismatch") != std::string::npos);
            server_checkpoint_registry::fork_request fork;
            fork.fork_branch = "alt";
            CHECK(!checkpoints.request_fork(id, fork, rerr, &code));
            CHECK(code == server_checkpoint_registry::error_code::adapter_mismatch);

            // A legacy entry without identity is never refused.
            server_checkpoint_registry::entry legacy;
            legacy.conversation_id = "conv";
            legacy.branch_id = "old";
            legacy.token_position = 1;
            const std::string legacy_id = checkpoints.add(legacy);
            CHECK(checkpoints.request_restore(legacy_id, rerr, &code));
            CHECK(checkpoints.pop_restore(legacy_id));

            // Back on the original persona the checkpoint restores again,
            // and the list exposes its binding.
            checkpoints.set_active_adapter_identity(coder_id);
            code = server_checkpoint_registry::error_code::none;
            CHECK(checkpoints.request_restore(id, rerr, &code));
            CHECK(code == server_checkpoint_registry::error_code::none);
            const auto listed = checkpoints.list("conv");
            bool saw_binding = false;
            for (const auto & row : listed) {
                if (row.value("id", std::string()) == id) {
                    saw_binding = row.value("adapter_identity", std::string()) == coder_id;
                }
            }
            CHECK(saw_binding);
        }

        // Removing a persona clears its default and skill bindings.
        CHECK(reg.remove_persona("reviewer"));
        CHECK(reg.skill_persona("code_review").empty());
        CHECK(!reg.remove_persona("reviewer"));

        std::cout << "PASS persona-adapters checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL persona-adapters checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
