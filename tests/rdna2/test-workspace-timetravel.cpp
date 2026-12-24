// 1171 workspace time travel: shadow-FS checkpoint paired with a KV checkpoint.
// Deterministic and offline: real files in a temp directory.
#include "server-workspace-timetravel.h"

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
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

int main() {
    try {
        const fs::path root = fs::temp_directory_path() /
                ("rdna2-timetravel-" + std::to_string(
                        std::chrono::steady_clock::now().time_since_epoch().count()));
        const fs::path workspace = root / "workspace";
        const fs::path shadows = root / "shadows";
        fs::create_directories(workspace);
        const fs::path file_a = workspace / "a.txt";
        const fs::path file_b = workspace / "sub" / "b.txt";
        write(file_a, "original-a\n");

        server_workspace_timetravel::journal journal(shadows.string());
        journal.set_workspace_root(workspace.string());

        std::string error;
        // A turn needs a KV pairing id only as metadata; an empty one is allowed.
        const std::string turn = journal.begin("conv", "main", "ckpt-123", &error);
        CHECK(turn == "tt-1");
        CHECK(journal.active_turn_id() == turn);
        // Only one turn is open at a time.
        CHECK(journal.begin("conv", "main", "", &error).empty());
        CHECK(error.find("already open") != std::string::npos);

        // Record the pre-image, modify, and record again: the first copy wins.
        CHECK(journal.record(turn, file_a.string(), &error));
        write(file_a, "changed-a\n");
        CHECK(journal.record(turn, file_a.string(), &error));

        // A file that does not exist yet is recorded as absent.
        CHECK(journal.record(turn, file_b.string(), &error));
        write(file_b, "created-b\n");

        // Outside the workspace is refused.
        const fs::path outside = root / "outside.txt";
        write(outside, "outside\n");
        CHECK(!journal.record(turn, outside.string(), &error));
        CHECK(error.find("outside") != std::string::npos);

        CHECK(journal.commit(turn, &error));
        CHECK(journal.active_turn_id().empty());
        CHECK(!journal.commit(turn, &error)); // already closed

        // A committed turn can still be recorded? No: it is closed.
        write(file_a, "changed-again\n");
        CHECK(!journal.record(turn, file_a.string(), &error));

        // Rewind restores the pre-images, removes the created file, and hands
        // back the paired KV checkpoint id.
        auto rewind = journal.rewind(turn);
        CHECK(rewind.ok);
        CHECK(rewind.kv_checkpoint_id == "ckpt-123");
        CHECK(rewind.restored == 1);
        CHECK(rewind.removed == 1);
        CHECK(rewind.overwritten_after_turn == 1); // changed after commit
        CHECK(read(file_a) == "original-a\n");
        CHECK(!fs::exists(file_b));

        // A second rewind is refused; the turn is consumed.
        CHECK(!journal.rewind(turn).ok);

        // The list view is metadata only and keeps the turn history.
        const auto listed = journal.list();
        CHECK(listed.is_array() && listed.size() == 1);
        CHECK(listed.at(0).at("rewound").get<bool>());

        // record_active is a no-op success without an open turn, and records
        // into the open turn otherwise.
        CHECK(journal.record_active(file_a.string()));
        write(file_a, "second-original\n");
        const std::string turn2 = journal.begin("conv", "main", "", &error);
        CHECK(!turn2.empty());
        CHECK(journal.record_active(file_a.string())); // pre-image is the current content
        write(file_a, "second-changed\n");
        CHECK(journal.commit(turn2, &error));
        auto rewind2 = journal.rewind(turn2);
        CHECK(rewind2.ok && rewind2.kv_checkpoint_id.empty());
        CHECK(read(file_a) == "second-original\n");

        // Discard drops the shadow copies: the turn can no longer be rewound.
        const std::string turn3 = journal.begin("conv", "main", "", &error);
        CHECK(journal.discard(turn3, &error));
        CHECK(!journal.rewind(turn3).ok);

        // Defaults are unlimited (0, 0, 0): multiple turns and larger files are retained.
        server_workspace_timetravel::journal::limits unlimited;
        CHECK(unlimited.max_turns == 0 && unlimited.max_file_bytes == 0 && unlimited.max_shadow_bytes == 0);
        journal.set_limits(unlimited);
        const std::string turn_u1 = journal.begin("conv", "main", "", &error);
        write(file_a, "unlimited-default-turn-1\n");
        CHECK(journal.record(turn_u1, file_a.string(), &error));
        CHECK(journal.commit(turn_u1, &error));
        CHECK(journal.discard(turn_u1, &error));

        // Retention is bounded when explicitly configured: the oldest turn is evicted with its shadows.
        server_workspace_timetravel::journal::limits one_turn;
        one_turn.max_turns = 1;
        journal.set_limits(one_turn);
        const std::string turn4 = journal.begin("conv", "main", "", &error);
        CHECK(journal.commit(turn4, &error));
        const std::string turn5 = journal.begin("conv", "main", "", &error);
        CHECK(journal.commit(turn5, &error));
        CHECK(!journal.rewind(turn4).ok); // evicted
        CHECK(journal.rewind(turn5).ok);

        // The per-file bound refuses an oversized pre-image instead of
        // keeping a partial copy.
        server_workspace_timetravel::journal::limits small;
        small.max_file_bytes = 8;
        journal.set_limits(small);
        const std::string turn6 = journal.begin("conv", "main", "", &error);
        write(file_a, "this is larger than eight bytes\n");
        CHECK(!journal.record(turn6, file_a.string(), &error));
        CHECK(error.find("bound") != std::string::npos);
        journal.discard(turn6, &error);

        fs::remove_all(root);
        std::cout << "workspace-timetravel OK checks=" << checks << "\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
