#pragma once
// 1273: staged candidates cross authenticated fixture, isolated replay, review,
// and immutable artifact registration boundaries. This component never compiles,
// loads, or invokes native code. Trusted host verifiers must authenticate receipts;
// caller-provided identity strings are not authentication.
#include "nlohmann/json.hpp"
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace server_tool_evolution {
enum class candidate_state : uint8_t {
    discovered = 0, replay_failed = 1, replayed = 2, approved = 3,
    rejected = 4, promoted = 5, replaying = 6, reviewing = 7, promoting = 8,
};
const char * state_name(candidate_state value);
struct replay_fixture {
    nlohmann::json args = nlohmann::json::object();
    nlohmann::json expected_result;
    nlohmann::json provenance = nlohmann::json::object();
};
struct candidate {
    std::string id, name, description, source, capability;
    std::vector<replay_fixture> fixtures;
    candidate_state state = candidate_state::discovered;
    std::string replay_detail, reviewer, review_note;
    int64_t created_ms = 0, promoted_ms = 0;
    uint64_t version = 1;
    std::string source_sha256, content_sha256, fixtures_sha256;
    std::vector<nlohmann::json> replay_receipts;
    nlohmann::json review_receipt = nlohmann::json::object();
    nlohmann::json promotion_receipt = nlohmann::json::object();
    uint64_t verification_epoch = 0;
    nlohmann::json to_json() const;
};
struct execution_result {
    nlohmann::json result;
    nlohmann::json receipt = nlohmann::json::object();
};
class evolution_loop {
public:
    // Source compatibility only: legacy callbacks lack isolation/provenance
    // receipts and are refused before invocation. Use the explicit worker APIs.
    using replay_executor = std::function<bool(const candidate &, const nlohmann::json &, nlohmann::json &, std::string &)>;
    using promoter = std::function<bool(const candidate &, std::string &)>;
    // Worker receipt binds candidate_sha256, fixtures_sha256, fixture_sha256,
    // result_sha256, artifact_sha256 and runner_identity. The host verifier must
    // authenticate the receipt and the actual isolation/permission policy.
    using isolated_executor = std::function<bool(const candidate &, const replay_fixture &, execution_result &, std::string &)>;
    // Register an immutable worker artifact; this callback must not execute it.
    using artifact_registrar = std::function<bool(const candidate &, nlohmann::json & receipt, std::string &)>;
    using fixture_verifier = std::function<bool(const candidate &, const replay_fixture &, std::string &)>;
    using replay_verifier = std::function<bool(const candidate &, const replay_fixture &, const execution_result &, std::string &)>;
    using review_verifier = std::function<bool(const candidate &, bool, const std::string &, const std::string &, const nlohmann::json &, std::string &)>;
    using recovery_verifier = std::function<bool(const candidate &, const nlohmann::json &, std::string &)>;
    using promotion_verifier = std::function<bool(const candidate &, const nlohmann::json &, std::string &)>;
    // Optional durable control store. Configure trusted verifiers before using
    // restored approvals. In-flight states remain blocked after restart until
    // the trusted host reconciles its worker; no orphan is guessed complete.
    bool open(const std::string & path, std::string * error = nullptr);
    nlohmann::json storage_status() const;
    void set_fixture_verifier(fixture_verifier fn);
    void set_replay_verifier(replay_verifier fn);
    void set_review_verifier(review_verifier fn);
    void set_promotion_verifier(promotion_verifier fn);
    void set_recovery_verifier(recovery_verifier fn);
    // A trusted host must prove the interrupted worker is stopped. Recovery
    // resets to discovery and never preserves a partial replay or approval.
    bool recover_interrupted(const std::string &, const nlohmann::json & receipt, std::string * error);
    static std::string fixture_hash(const replay_fixture & fixture);
    static std::string replay_receipts_hash(const candidate & value);
    bool discover(candidate value, std::string * id, std::string * error);
    bool add_fixture(const std::string & id, replay_fixture fixture, std::string * error);
    bool replay(const std::string &, const replay_executor &, std::string * error);
    bool replay_isolated(const std::string &, const isolated_executor &, std::string * error);
    bool review(const std::string &, bool, const std::string &, const std::string &, std::string * error);
    bool review(const std::string &, bool, const std::string &, const std::string &, const nlohmann::json & receipt, std::string * error);
    bool promote(const std::string &, const promoter &, std::string * error);
    bool promote_isolated(const std::string &, const artifact_registrar &, std::string * error);
    // Invocation must use this guard, not a name-only loader lookup.
    bool get_promoted(const std::string &, candidate & out, std::string * error) const;
    bool get(const std::string &, candidate & out) const;
    nlohmann::json list() const;
    size_t size() const;
    void set_max_candidates(size_t value);
    // 1273 - startup republish. The registry is in-process only, so after a
    // restart every durably promoted candidate is reauthenticated through
    // get_promoted() (the manifest is not authority) and published again.
    // Candidates whose artifact or proof chain no longer authenticates are
    // skipped with a reason and never published (fail closed).
    struct republish_report {
        std::string error;                                        // store failure, if any
        std::vector<std::string> published;                        // candidate ids
        std::vector<std::pair<std::string, std::string>> skipped;  // candidate id, reason
    };
    republish_report republish_promoted();
private:
    bool begin_locked(std::shared_ptr<void> & lock, std::string * error) const;
    bool persist_locked(std::string * error);
    bool commit_locked(const std::function<void()> & mutate, std::string * error);
    bool finish(const candidate &, candidate_state busy, candidate_state success, uint64_t epoch,
            const std::string & failure, const std::function<void(candidate &)> & commit, std::string * error);
    mutable std::mutex mu_;
    mutable std::map<std::string, candidate> candidates_;
    size_t max_candidates_ = 32;
    mutable uint64_t seq_ = 0;
    uint64_t verification_epoch_ = 1;
    std::string store_path_;
    mutable std::string store_hash_;
    mutable bool store_healthy_ = true;
    mutable std::string store_error_;
    fixture_verifier fixture_verifier_;
    replay_verifier replay_verifier_;
    review_verifier review_verifier_;
    promotion_verifier promotion_verifier_;
    recovery_verifier recovery_verifier_;
};

// 1273 - the runtime-visible registry of promoted tools. A successful
// promote_isolated() whose artifact receipt was authenticated is the only
// writer; the runtime tool manifest, capability manifest and dispatcher are
// the readers. Appearance here is a manifest entry, never authority: the
// dispatcher still reauthenticates the candidate through get_promoted().
struct promoted_tool {
    std::string candidate_id, name, description, capability;
    nlohmann::json parameters = nlohmann::json::object();
    std::string content_sha256;
    nlohmann::json promotion_receipt = nlohmann::json::object();
};
std::vector<promoted_tool> list_promoted_tools();
bool get_promoted_tool(const std::string & name, promoted_tool & out);
nlohmann::json promoted_tool_declarations();
// 1273 - test hook: a restart is a new process with an empty in-memory
// registry. This empties it so the startup republish path can be exercised.
void clear_promoted_tools_for_tests();
} // namespace server_tool_evolution
