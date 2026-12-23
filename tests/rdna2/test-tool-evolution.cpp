// 1273 deterministic contract tests. All execution and attestation are explicit
// scripted test doubles; no generated source is compiled, loaded or executed.
#include "server-tool-evolution.h"
#include "server-skill-storage.h"
#include <algorithm>
#include <future>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
using namespace server_tool_evolution;
using json = nlohmann::json;
namespace durable = server_skill_storage;
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while(false)
struct trust_fixture {
    std::set<std::string> issued;
    json attest(json value) { issued.insert(value.dump()); return value; }
    bool trusted(const json & value) const { return issued.count(value.dump()) != 0; }
    replay_fixture fixture(std::string text) {
        replay_fixture f; f.args = {{"text", text}}; f.expected_result = {{"bytes", text.size()}};
        f.provenance = attest({{"test_source_id", "recorded:" + text}, {"args_sha256", durable::sha256(f.args.dump())},
                               {"expected_sha256", durable::sha256(f.expected_result.dump())}});
        return f;
    }
    evolution_loop::fixture_verifier fixture_check() { return [this](const candidate &, const replay_fixture & f, std::string &) {
        return trusted(f.provenance) && f.provenance.value("args_sha256", std::string()) == durable::sha256(f.args.dump()) &&
                f.provenance.value("expected_sha256", std::string()) == durable::sha256(f.expected_result.dump());
    }; }
    void bind(evolution_loop & loop) {
        loop.set_fixture_verifier(fixture_check());
        loop.set_replay_verifier([this](const candidate &, const replay_fixture &, const execution_result & r, std::string &) { return trusted(r.receipt); });
        loop.set_review_verifier([this](const candidate &, bool, const std::string &, const std::string &, const json & receipt, std::string &) { return trusted(receipt); });
        loop.set_recovery_verifier([this](const candidate &, const json & receipt, std::string &) { return trusted(receipt); });
        loop.set_promotion_verifier([this](const candidate &, const json & receipt, std::string &) { return trusted(receipt); });
    }
    json worker_receipt(const candidate & c, const replay_fixture & f, const json & result) {
        return attest({{"candidate_sha256", c.content_sha256}, {"fixtures_sha256", c.fixtures_sha256},
            {"fixture_sha256", evolution_loop::fixture_hash(f)}, {"result_sha256", durable::sha256(result.dump())},
            {"artifact_sha256", durable::sha256("scripted-test-artifact:" + c.source_sha256)}, {"runner_identity", "scripted-unit-test-worker"}});
    }
    evolution_loop::isolated_executor worker() { return [this](const candidate & c, const replay_fixture & f, execution_result & out, std::string &) {
        out.result = {{"bytes", f.args.at("text").get<std::string>().size()}};
        out.receipt = worker_receipt(c, f, out.result); return true;
    }; }
    json review_receipt(const candidate & c, bool approve, const std::string & note) {
        return attest({{"candidate_sha256", c.content_sha256}, {"fixtures_sha256", c.fixtures_sha256},
            {"replay_receipts_sha256", evolution_loop::replay_receipts_hash(c)}, {"reviewer", "trusted-test-reviewer"},
            {"approve", approve}, {"note_sha256", durable::sha256(note)}});
    }
    evolution_loop::artifact_registrar registrar() { return [this](const candidate & c, json & receipt, std::string &) {
        receipt = attest({{"candidate_sha256", c.content_sha256}, {"fixtures_sha256", c.fixtures_sha256},
            {"replay_receipts_sha256", evolution_loop::replay_receipts_hash(c)},
            {"review_receipt_sha256", durable::sha256(c.review_receipt.dump())},
            {"artifact_sha256", c.replay_receipts.at(0).at("artifact_sha256")}}); return true;
    }; }
};
static candidate base(std::string name) {
    candidate c; c.name = name; c.description = "bounded test specification";
    c.source = "scripted fixture spec, never compiled"; c.capability = "read_only"; return c;
}
int main(int argc, char ** argv) {
try {
    evolution_loop loop; trust_fixture trust; std::string id, error; candidate view;
    auto invalid = base("Bad Name"); CHECK(!loop.discover(invalid, &id, &error));
    invalid = base("invalid"); invalid.capability = "unrestricted"; CHECK(!loop.discover(invalid, &id, &error));
    auto forged = base("word_count"); forged.state = candidate_state::promoted; forged.reviewer = "spoof";
    forged.version = 800; forged.source_sha256 = "forged";
    CHECK(loop.discover(forged, &id, &error)); CHECK(loop.get(id, view));
    CHECK(view.state == candidate_state::discovered && view.reviewer.empty() && view.version == 1);
    CHECK(view.source_sha256 == durable::sha256(forged.source));
    CHECK(!loop.get_promoted(id, view, &error));
    int legacy_calls = 0;
    CHECK(!loop.replay(id, [&](const candidate &, const json &, json &, std::string &) { ++legacy_calls; return true; }, &error));
    CHECK(!loop.promote(id, [&](const candidate &, std::string &) { ++legacy_calls; return true; }, &error));
    CHECK(legacy_calls == 0);
    auto fixture = trust.fixture("abcd");
    CHECK(loop.add_fixture(id, fixture, &error)); CHECK(loop.get(id, view));
    const auto source_identity = view.source_sha256, content_identity = view.content_sha256;
    CHECK(view.version == 2);
    int calls = 0;
    CHECK(!loop.replay_isolated(id, [&](const candidate &, const replay_fixture &, execution_result &, std::string &) { ++calls; return true; }, &error));
    CHECK(calls == 0); // no verifier: refuse before any generated execution
    trust.bind(loop);
    CHECK(loop.replay_isolated(id, trust.worker(), &error)); CHECK(loop.get(id, view));
    CHECK(view.state == candidate_state::replayed && view.replay_receipts.size() == 1);
    CHECK(!loop.review(id, true, "body-supplied-reviewer", "note", &error));
    auto review = trust.review_receipt(view, true, "note"); auto spoof = review; spoof["extra"] = "unissued";
    CHECK(!loop.review(id, true, "trusted-test-reviewer", "note", spoof, &error));
    CHECK(loop.review(id, true, "trusted-test-reviewer", "note", review, &error));
    CHECK(!loop.get_promoted(id, view, &error));
    CHECK(loop.add_fixture(id, trust.fixture("xy"), &error)); CHECK(loop.get(id, view));
    CHECK(view.version == 3 && view.source_sha256 == source_identity && view.content_sha256 != content_identity);
    CHECK(view.replay_receipts.empty() && view.review_receipt.empty() && view.reviewer.empty());
    CHECK(!loop.promote_isolated(id, trust.registrar(), &error));
    CHECK(loop.replay_isolated(id, trust.worker(), &error)); CHECK(loop.get(id, view));
    CHECK(loop.review(id, true, "trusted-test-reviewer", "approved", trust.review_receipt(view, true, "approved"), &error));
    int registrations = 0;
    CHECK(loop.promote_isolated(id, [&](const candidate & c, json & receipt, std::string & err) {
        ++registrations; return trust.registrar()(c, receipt, err);
    }, &error));
    CHECK(registrations == 1 && loop.get_promoted(id, view, &error));
    // 1273 - the authenticated promotion publishes the tool into the runtime
    // registry that the model's tool manifest is built from. Appearance is a
    // manifest entry, not authority: dispatch still calls get_promoted().
    promoted_tool published;
    CHECK(get_promoted_tool("word_count", published));
    CHECK(published.candidate_id == id && published.content_sha256 == view.content_sha256);
    CHECK(published.capability == "read_only" && !published.description.empty());
    CHECK(published.parameters.at("type") == "object");
    CHECK(published.parameters.at("properties").contains("text"));
    CHECK(published.parameters.at("properties").at("text").at("type") == "string");
    CHECK(published.parameters.at("required") == json::array({"text"}));
    CHECK(published.parameters.at("additionalProperties").get<bool>());
    CHECK(!get_promoted_tool("changed_policy", published));
    const auto declarations = promoted_tool_declarations();
    const auto declared = std::find_if(declarations.begin(), declarations.end(),
            [](const json & d) { return d.at("function").value("name", std::string()) == "word_count"; });
    CHECK(declared != declarations.end() && declared->at("function").at("parameters") == published.parameters);
    CHECK(view.state == candidate_state::promoted && view.promoted_ms > 0);
    CHECK(!loop.promote_isolated(id, trust.registrar(), &error));
    CHECK(!loop.add_fixture(id, trust.fixture("no"), &error));
    loop.set_fixture_verifier([](const candidate &, const replay_fixture &, std::string &) { return false; });
    CHECK(!loop.get_promoted(id, view, &error));
    loop.set_fixture_verifier(trust.fixture_check()); // changed trust policy revokes eligibility

    std::string rejected;
    CHECK(loop.discover(base("rejected"), &rejected, &error));
    CHECK(loop.add_fixture(rejected, trust.fixture("a"), &error));
    CHECK(loop.replay_isolated(rejected, trust.worker(), &error)); CHECK(loop.get(rejected, view));
    CHECK(loop.review(rejected, false, "trusted-test-reviewer", "reject", trust.review_receipt(view, false, "reject"), &error));
    CHECK(!loop.replay_isolated(rejected, trust.worker(), &error));
    CHECK(!loop.promote_isolated(rejected, trust.registrar(), &error));
    CHECK(!loop.add_fixture(rejected, trust.fixture("x"), &error));
    CHECK(!get_promoted_tool("rejected", published));

    std::string bad_provenance;
    CHECK(loop.discover(base("bad_provenance"), &bad_provenance, &error));
    CHECK(loop.add_fixture(bad_provenance, trust.fixture("good"), &error));
    auto unrecorded = trust.fixture("bad"); unrecorded.expected_result = {{"bytes", 999}};
    CHECK(loop.add_fixture(bad_provenance, unrecorded, &error)); calls = 0;
    CHECK(!loop.replay_isolated(bad_provenance, [&](const candidate &, const replay_fixture &, execution_result &, std::string &) { ++calls; return true; }, &error));
    CHECK(calls == 0); // complete provenance preflight, not run-first-fixture then fail

    std::string race;
    CHECK(loop.discover(base("race"), &race, &error)); CHECK(loop.add_fixture(race, trust.fixture("race"), &error));
    bool mutation_refused = false, recursion_refused = false;
    CHECK(loop.replay_isolated(race, [&](const candidate & c, const replay_fixture & f, execution_result & out, std::string & err) {
        std::string nested;
        mutation_refused = !loop.add_fixture(race, trust.fixture("racing"), &nested);
        recursion_refused = !loop.replay_isolated(race, trust.worker(), &nested);
        return trust.worker()(c, f, out, err);
    }, &error));
    CHECK(mutation_refused && recursion_refused);
    CHECK(loop.get(race, view));
    CHECK(loop.review(race, true, "trusted-test-reviewer", "race", trust.review_receipt(view, true, "race"), &error));
    // A real concurrent promotion attempt cannot call a second registrar.
    std::promise<void> entered, release; auto released = release.get_future(); bool first_ok = false;
    std::thread worker([&] { std::string local; first_ok = loop.promote_isolated(race, [&](const candidate & c, json & receipt, std::string & err) {
        entered.set_value(); released.wait(); return trust.registrar()(c, receipt, err);
    }, &local); });
    entered.get_future().wait();
    CHECK(!loop.promote_isolated(race, trust.registrar(), &error));
    CHECK(!loop.add_fixture(race, trust.fixture("during_promotion"), &error));
    release.set_value(); worker.join(); CHECK(first_ok);

    std::string changed;
    CHECK(loop.discover(base("changed_policy"), &changed, &error)); CHECK(loop.add_fixture(changed, trust.fixture("x"), &error));
    CHECK(!loop.replay_isolated(changed, [&](const candidate & c, const replay_fixture & f, execution_result & out, std::string & err) {
        loop.set_fixture_verifier(trust.fixture_check()); return trust.worker()(c, f, out, err);
    }, &error));
    CHECK(loop.get(changed, view) && view.state == candidate_state::discovered);
    CHECK(!loop.get_promoted(changed, view, &error));
    CHECK(!loop.replay_isolated(changed, [](const candidate &, const replay_fixture &, execution_result &, std::string &) -> bool { throw std::runtime_error("worker failed"); }, &error));
    CHECK(loop.get(changed, view) && view.state == candidate_state::replay_failed);
    CHECK(loop.replay_isolated(changed, trust.worker(), &error)); CHECK(loop.get(changed, view));
    auto stale_review = trust.review_receipt(view, true, "stale");
    CHECK(loop.add_fixture(changed, trust.fixture("second"), &error));
    CHECK(loop.replay_isolated(changed, trust.worker(), &error));
    CHECK(!loop.review(changed, true, "trusted-test-reviewer", "stale", stale_review, &error));
    CHECK(loop.list().at("count") == loop.size());
    // Durable restarts reauthenticate actual stored proof chains using current
    // trusted verifiers; persisted state alone cannot authorize invocation.
    namespace fs = std::filesystem;
    const auto root = (argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path()) /
            ("evolution-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root); const auto path = root / "candidates.json";
    evolution_loop durable_loop; trust.bind(durable_loop);
    CHECK(durable_loop.open(path.u8string(), &error)); std::string durable_id;
    CHECK(durable_loop.discover(base("durable_tool"), &durable_id, &error));
    CHECK(durable_loop.add_fixture(durable_id, trust.fixture("persisted"), &error));
    CHECK(durable_loop.replay_isolated(durable_id, trust.worker(), &error)); CHECK(durable_loop.get(durable_id, view));
    CHECK(durable_loop.review(durable_id, true, "trusted-test-reviewer", "durable", trust.review_receipt(view, true, "durable"), &error));
    evolution_loop restarted; CHECK(restarted.open(path.u8string(), &error));
    int no_verifier_install = 0;
    CHECK(!restarted.promote_isolated(durable_id, [&](const candidate &, json &, std::string &) { ++no_verifier_install; return true; }, &error));
    CHECK(no_verifier_install == 0);
    trust.bind(restarted); CHECK(restarted.promote_isolated(durable_id, trust.registrar(), &error));
    CHECK(durable_loop.get_promoted(durable_id, view, &error)); // external worker commit refresh
    evolution_loop final_restart; trust.bind(final_restart); CHECK(final_restart.open(path.u8string(), &error));
    CHECK(final_restart.get_promoted(durable_id, view, &error));
    final_restart.set_review_verifier([](const candidate &, bool, const std::string &, const std::string &, const json &, std::string &) { return false; });
    CHECK(!final_restart.get_promoted(durable_id, view, &error)); // revoked reviewer fails after restart
    CHECK(get_promoted_tool("durable_tool", published)); // still a manifest entry, never an authority bypass
    std::string interrupted;
    CHECK(restarted.discover(base("interrupted"), &interrupted, &error));
    CHECK(restarted.add_fixture(interrupted, trust.fixture("interrupted"), &error));
    CHECK(restarted.replay_isolated(interrupted, [&](const candidate & c, const replay_fixture & f, execution_result & out, std::string & err) {
        // Snapshot the durably reserved transition to model a process stopping
        // at this exact boundary. No actual worker/native code is running.
        fs::copy_file(path, root / "interrupted.json");
        return trust.worker()(c, f, out, err);
    }, &error));
    evolution_loop orphan; trust.bind(orphan); CHECK(orphan.open((root / "interrupted.json").u8string(), &error));
    CHECK(orphan.get(interrupted, view) && view.state == candidate_state::replaying);
    CHECK(!orphan.replay_isolated(interrupted, trust.worker(), &error));
    CHECK(!orphan.get_promoted(interrupted, view, &error));
    auto recovery = json{{"candidate_sha256", view.content_sha256}, {"fixtures_sha256", view.fixtures_sha256},
                         {"worker_stopped", true}, {"interrupted_state", "replaying"}};
    CHECK(!orphan.recover_interrupted(interrupted, recovery, &error));
    CHECK(orphan.recover_interrupted(interrupted, trust.attest(recovery), &error));
    CHECK(orphan.get(interrupted, view) && view.state == candidate_state::discovered && view.review_receipt.empty());
    CHECK(orphan.replay_isolated(interrupted, trust.worker(), &error));

    // 1273 - startup republish. A restart is a new process with an empty
    // in-memory registry: the promoted candidates are reloaded from the durable
    // store, reauthenticated through get_promoted() and published again. The
    // non-promoted candidate (interrupted, replayed) stays absent.
    clear_promoted_tools_for_tests();
    CHECK(!get_promoted_tool("durable_tool", published));
    evolution_loop republish_loop; trust.bind(republish_loop);
    CHECK(republish_loop.open(path.u8string(), &error));
    auto republished = republish_loop.republish_promoted();
    CHECK(republished.error.empty() && republished.skipped.empty());
    CHECK(republished.published == std::vector<std::string>({durable_id}));
    CHECK(get_promoted_tool("durable_tool", published));
    CHECK(published.candidate_id == durable_id);
    {
        // Listed from the manifest and still dispatchable only through the
        // reauthenticating preflight.
        const auto declarations = promoted_tool_declarations();
        CHECK(std::any_of(declarations.begin(), declarations.end(), [](const json & d) {
            return d.at("function").value("name", std::string()) == "durable_tool";
        }));
        candidate dispatchable;
        CHECK(republish_loop.get_promoted(durable_id, dispatchable, &error));
    }
    CHECK(!get_promoted_tool("interrupted", published));

    // A revoked reviewer verifier refuses the republish: nothing is published
    // and the reason is reported (fail closed, the manifest is not authority).
    clear_promoted_tools_for_tests();
    evolution_loop revoked; trust.bind(revoked);
    revoked.set_review_verifier([](const candidate &, bool, const std::string &, const std::string &,
            const json &, std::string &) { return false; });
    CHECK(revoked.open(path.u8string(), &error));
    const auto refused = revoked.republish_promoted();
    CHECK(refused.published.empty());
    CHECK(refused.skipped.size() == 1 && refused.skipped[0].first == durable_id && !refused.skipped[0].second.empty());
    CHECK(!get_promoted_tool("durable_tool", published));

    {
        durable::writer_lock busy(root);
        CHECK(!restarted.add_fixture(interrupted, trust.fixture("busy"), &error));
    }
    CHECK(restarted.storage_status().at("healthy").get<bool>());
    auto corrupted = json::parse(durable::read(path, 4 * 1024 * 1024));
    corrupted["payload"]["candidates"][0]["source"] = "different source";
    corrupted["sha256"] = durable::sha256(corrupted["payload"].dump());
    durable::write_atomic(root / "corrupted.json", corrupted.dump());
    evolution_loop corrupt; CHECK(!corrupt.open((root / "corrupted.json").u8string(), &error));
    CHECK(!corrupt.get_promoted(durable_id, view, &error));
    CHECK(!corrupt.storage_status().at("healthy").get<bool>());

    // 1273 - a tampered promotion receipt in the durable store is not
    // republished: the stored artifact proof no longer authenticates.
    {
        auto tampered = json::parse(durable::read(path, 4 * 1024 * 1024));
        for (auto & row : tampered["payload"]["candidates"])
            if (row.at("id") == durable_id) row["promotion_receipt"]["artifact_sha256"] = std::string(64, 'a');
        tampered["sha256"] = durable::sha256(tampered["payload"].dump());
        durable::write_atomic(root / "tampered.json", tampered.dump());
        evolution_loop tampered_loop; trust.bind(tampered_loop);
        CHECK(tampered_loop.open((root / "tampered.json").u8string(), &error));
        clear_promoted_tools_for_tests();
        const auto tampered_report = tampered_loop.republish_promoted();
        CHECK(tampered_report.published.empty());
        CHECK(tampered_report.skipped.size() == 1 && tampered_report.skipped[0].first == durable_id);
        CHECK(!get_promoted_tool("durable_tool", published));
    }

    std::cout << "tool-evolution OK checks=" << checks << " scripted_receipts=true native_execution=false\n";
    return 0;
} catch (const std::exception & ex) { std::cerr << "FAIL: " << ex.what() << "\n"; return 1; }
}
