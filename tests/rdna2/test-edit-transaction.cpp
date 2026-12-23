// 1172 two-phase edits: plan -> preview diff -> commit with an undo point.
// Deterministic and offline: the journal operates on a real temp directory.
#include "server-edit-transaction.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static std::string read(const fs::path & p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static void write(const fs::path & p, const std::string & data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

int main() {
    try {
        const fs::path root = fs::temp_directory_path() /
                ("rdna2-edit-txn-" + std::to_string(
                        std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);
        const fs::path file = root / "sample.txt";
        const std::string original = "alpha\nbeta\ngamma\ndelta\n";
        write(file, original);

        server_edit_transaction::journal journal(4);

        // A missing or ambiguous old_text is refused at plan time, and the
        // file is untouched.
        auto bad = journal.plan(file.string(), {{"nope", "x"}});
        CHECK(!bad.ok && bad.error.find("does not occur") != std::string::npos);
        bad = journal.plan(file.string(), {{"a", "x"}}); // multiple occurrences of 'a'
        CHECK(!bad.ok);
        CHECK(read(file) == original);

        // Overlapping edits are refused.
        auto overlap = journal.plan(file.string(), {{"beta", "B"}, {"beta\ngamma", "BG"}});
        CHECK(!overlap.ok);

        // A valid plan produces a bounded unified diff and changes nothing.
        auto plan = journal.plan(file.string(), {{"beta", "BETA"}, {"delta", "DELTA"}});
        CHECK(plan.ok);
        CHECK(plan.plan_id.rfind("plan-", 0) == 0);
        CHECK(plan.preview.find("@@") != std::string::npos);
        CHECK(plan.preview.find("-beta") != std::string::npos);
        CHECK(plan.preview.find("+BETA") != std::string::npos);
        CHECK(plan.applied == 2);
        CHECK(plan.before_sha256.size() == 64 && plan.after_sha256.size() == 64);
        CHECK(read(file) == original);

        // Commit writes the planned content and returns an undo id.
        auto commit = journal.commit(plan.plan_id);
        CHECK(commit.ok);
        CHECK(commit.undo_id.rfind("undo-", 0) == 0);
        CHECK(read(file) == "alpha\nBETA\ngamma\nDELTA\n");
        CHECK(journal.commit(plan.plan_id).ok == false); // consumed

        // Undo restores the pre-image exactly.
        std::string error;
        CHECK(journal.undo(commit.undo_id, false, &error));
        CHECK(read(file) == original);
        CHECK(!journal.undo(commit.undo_id, false, &error)); // already undone

        // A plan whose file changed behind its back is refused at commit.
        plan = journal.plan(file.string(), {{"gamma", "GAMMA"}});
        CHECK(plan.ok);
        write(file, original + "extra\n");
        commit = journal.commit(plan.plan_id);
        CHECK(!commit.ok && commit.error.find("changed") != std::string::npos);
        write(file, original);

        // Undo refuses a post-commit change unless forced.
        plan = journal.plan(file.string(), {{"alpha", "ALPHA"}});
        CHECK(plan.ok);
        commit = journal.commit(plan.plan_id);
        CHECK(commit.ok);
        write(file, "ALPHA\nbeta\ngamma\ndelta\npost\n");
        CHECK(!journal.undo(commit.undo_id, false, &error));
        CHECK(error.find("force") != std::string::npos);
        CHECK(journal.undo(commit.undo_id, true, &error));
        CHECK(read(file) == original);

        // Staged (already resolved) content follows the same two phases.
        auto staged = journal.stage(file.string(), "one\ntwo\n");
        CHECK(staged.ok && staged.applied == 0);
        CHECK(read(file) == original);
        commit = journal.commit(staged.plan_id);
        CHECK(commit.ok);
        CHECK(read(file) == "one\ntwo\n");
        CHECK(journal.undo(commit.undo_id, false, &error));
        CHECK(read(file) == original);

        // Staging identical content is refused.
        CHECK(!journal.stage(file.string(), original).ok);

        // The list view is metadata only (no file content), and retention is
        // bounded by max_entries.
        const auto listed = journal.list();
        CHECK(listed.is_array() && !listed.empty());
        CHECK(!listed.at(0).contains("content"));
        server_edit_transaction::journal small(1);
        const auto p1 = small.plan(file.string(), {{"alpha", "A"}});
        CHECK(p1.ok);
        const auto p2 = small.plan(file.string(), {{"beta", "B"}});
        CHECK(p2.ok);
        CHECK(small.list().size() == 1);
        CHECK(!small.commit(p1.plan_id).ok); // evicted

        fs::remove_all(root);
        std::cout << "edit-transaction OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
