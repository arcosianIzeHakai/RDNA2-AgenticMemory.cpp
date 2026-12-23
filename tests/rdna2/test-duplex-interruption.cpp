#include "server-duplex.h"

#include <iostream>
#include <stdexcept>

using namespace server_duplex;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        int64_t fake_now = 1000;
        server_preemptive_scheduler::scheduler scheduler([&]() { return fake_now; });

        std::string archived_response;
        std::string archived_partial;
        std::string archived_status;
        int saves = 0;
        bool fail_save = true;

        session duplex(&scheduler);
        duplex.set_partial_save([&](const std::string & content, const std::string &,
                const std::string & terminal_status, std::string & error) {
            if (fail_save) { error = "archive unavailable"; return false; }
            ++saves;
            archived_response = terminal_status;
            archived_partial = content;
            archived_status = terminal_status;
            return true;
        });

        std::string error;
        CHECK(duplex.begin("resp-1", "generation:slot:1", 3, "explain the cache", &error));
        CHECK(duplex.current_state() == state::streaming);
        CHECK(duplex.append_output("The cache stores ", &error));
        CHECK(duplex.append_output("KV blocks.", &error));

        // Barge-in: stream stops, partial is snapshotted, lease is paused.
        auto receipt = duplex.barge_in("actually, focus on the SSD cache");
        CHECK(receipt.stopped);
        CHECK(receipt.partial_bytes == std::string("The cache stores KV blocks.").size());
        CHECK(receipt.partial_sha256.size() == 64);
        CHECK(!receipt.partial_archived); // first save fails
        CHECK(receipt.archive_error == "archive unavailable");
        CHECK(receipt.lease_paused);
        CHECK(duplex.current_state() == state::interrupted);
        CHECK(duplex.merged_input() == "actually, focus on the SSD cache");

        server_preemptive_scheduler::lease lease_record;
        CHECK(scheduler.get("generation:slot:1", lease_record));
        CHECK(lease_record.state == server_preemptive_scheduler::lease_state::paused);

        // A stopped stream can never be extended.
        CHECK(!duplex.append_output(" more", &error));
        CHECK(error.find("not live") != std::string::npos);

        // The same snapshot can be retried with the same stable response id.
        fail_save = false;
        receipt = duplex.barge_in("ignored: already interrupted");
        CHECK(!receipt.stopped);
        CHECK(duplex.resume_prompt().find("The cache stores KV blocks.") != std::string::npos);
        CHECK(duplex.resume_prompt().find("actually, focus on the SSD cache") != std::string::npos);

        // Resume: the lease stays available and a new response id starts.
        CHECK(duplex.resume("resp-2", &error));
        CHECK(duplex.current_state() == state::resumed);
        CHECK(duplex.append_output("SSD cache.", &error));
        CHECK(duplex.finish());
        CHECK(duplex.current_state() == state::finished);
        CHECK(!scheduler.get("generation:slot:1", lease_record)); // lease retired

        // A second barge-in on the resumed stream archives the full partial.
        session second(&scheduler);
        second.set_partial_save([&](const std::string & content, const std::string &,
                const std::string &, std::string &) {
            archived_partial = content;
            return true;
        });
        CHECK(second.begin("resp-3", "generation:slot:2", 1, "start", &error));
        CHECK(second.append_output("partial answer", &error));
        const auto second_receipt = second.barge_in("new direction");
        CHECK(second_receipt.partial_archived);
        CHECK(archived_partial == "partial answer");
        CHECK(second.status().at("interruptions").get<size_t>() == 1);
        CHECK(second.status().at("state").get<std::string>() == "interrupted");

        // Bounded partial buffer: an oversized stream is truncated, never grown.
        config small;
        small.max_partial_bytes = 8;
        session bounded(&scheduler, small);
        CHECK(bounded.begin("resp-4", "generation:slot:3", 1, "in", &error));
        CHECK(!bounded.append_output("123456789", &error));
        CHECK(bounded.partial().size() == 8);
        CHECK(bounded.status().at("truncated").get<bool>());

        // No scheduler: begin refuses instead of silently dropping the lease.
        session unleased(nullptr);
        CHECK(!unleased.begin("resp-5", "lease", 1, "in", &error));
        CHECK(error == "no scheduler is installed");

        // Beginning the same lease twice is refused by the scheduler.
        session duplicate(&scheduler);
        CHECK(duplicate.begin("resp-6", "generation:slot:4", 1, "in", &error));
        CHECK(!duplicate.begin("resp-7", "generation:slot:4", 1, "in", &error));

        std::cout << "PASS test-duplex-interruption checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-duplex-interruption checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
