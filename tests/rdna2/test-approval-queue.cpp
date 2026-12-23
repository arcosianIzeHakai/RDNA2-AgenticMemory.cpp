#include "server-approval-queue.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace server_approval_queue;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
}

int main() {
    try {
        std::vector<request> notified;
        queue approvals([&](const request & r) {
            notified.push_back(r);
            return true;
        });

        const int64_t t0 = now_ms();
        request r;
        r.action = "delete_file";
        r.target = "D:/data/report.bin";
        r.reason = "destructive tool needs a second key";
        r.scope = "profile|chat|branch";
        r.requested_by = "execute_tool";
        r.id = make_id(r.scope, r.action, r.target);
        const std::string id = approvals.submit(r, t0);
        CHECK(id == r.id);
        CHECK(id.rfind("apr-", 0) == 0);
        CHECK(notified.size() == 1);

        // Resubmitting the same pending request is idempotent and fires no
        // second toast.
        CHECK(approvals.submit(r, t0) == id);
        CHECK(notified.size() == 1);
        CHECK(approvals.pending().size() == 1);

        // Non-dependent work continues while the approval waits: the wait
        // runs on its own thread and the main thread keeps working.
        std::atomic<bool> waiter_done{false};
        state observed = state::pending;
        std::thread waiter([&]() {
            observed = approvals.wait(id, 5000);
            waiter_done.store(true);
        });
        CHECK(!waiter_done.load()); // still pending, nothing blocks the main thread
        // Main thread does unrelated work while the request waits.
        int unrelated = 0;
        for (int i = 0; i < 1000; ++i) unrelated += i;
        CHECK(unrelated == 499500);
        CHECK(approvals.decide(id, true, "operator", "confirmed the target is disposable", now_ms()));
        waiter.join();
        CHECK(observed == state::approved);
        CHECK(waiter_done.load());

        // A decision is terminal and cannot be flipped.
        CHECK(!approvals.decide(id, false, "operator", "second thought", now_ms()));
        request stored;
        CHECK(approvals.get(id, stored));
        CHECK(stored.st == state::approved);
        CHECK(stored.decided_by == "operator");
        CHECK(stored.decision_reason == "confirmed the target is disposable");

        // Scoped single use: one approval authorizes exactly one call.
        CHECK(approvals.take_approved(r.action, r.target, true));
        CHECK(!approvals.take_approved(r.action, r.target, false));
        CHECK(!approvals.get(id, stored)); // take_approved(consume) removed it

        // Expiry: a pending request past its deadline is expired, not approved.
        request late = r;
        late.id = make_id(r.scope, "git_push", "origin main");
        late.action = "git_push";
        late.target = "origin main";
        late.deadline_unix_ms = t0 + 10;
        const std::string late_id = approvals.submit(late, t0);
        CHECK(!late_id.empty());
        CHECK(approvals.poll(late_id, t0 + 11) == state::expired);
        CHECK(!approvals.decide(late_id, true, "operator", "too late", now_ms()));

        // Denial is a decision too.
        request denied = r;
        denied.id = make_id(r.scope, "overwrite", "file.txt");
        denied.action = "overwrite";
        denied.target = "file.txt";
        const std::string denied_id = approvals.submit(denied, t0);
        CHECK(approvals.decide(denied_id, false, "operator", "not this time", now_ms()));
        CHECK(approvals.poll(denied_id, now_ms()) == state::denied);
        CHECK(!approvals.take_approved("overwrite", "file.txt", false));

        // JSON round trip keeps the decision context.
        request round = stored;
        round.context = {{"ticket", "abc"}, {"tool", "delete_file"}};
        const auto encoded = round.to_json();
        request decoded;
        std::string error;
        CHECK(request::from_json(encoded, decoded, error));
        CHECK(decoded.id == round.id && decoded.st == round.st);
        CHECK(decoded.context == round.context);
        CHECK(!request::from_json({{"action", "x"}}, decoded, error));
        CHECK(!error.empty());

        // Bounded queue: a new entry is refused when nothing can be evicted.
        queue bounded;
        bounded.set_limits(2, 60000);
        request a = r; a.id = "a"; a.action = "a"; a.target = "a";
        request b = r; b.id = "b"; b.action = "b"; b.target = "b";
        request c = r; c.id = "c"; c.action = "c"; c.target = "c";
        CHECK(!bounded.submit(a, t0).empty());
        CHECK(!bounded.submit(b, t0).empty());
        std::string full_error;
        CHECK(bounded.submit(c, t0, &full_error).empty());
        CHECK(full_error == "approval queue is full");

        // A failing notifier is counted but never blocks the decision.
        queue failing([](const request &) { return false; });
        request f = r; f.id = "f"; f.action = "f"; f.target = "f";
        const std::string failing_id = failing.submit(f, t0);
        CHECK(failing.status().notifier_failures == 1);
        CHECK(failing.decide(failing_id, true, "operator", "ok", now_ms()));

        // Status JSON is bounded and lists only pending requests.
        const auto status = approvals.status_json();
        CHECK(status.contains("pending") && status.contains("requests"));
        CHECK(status.at("notifier_calls").get<size_t>() == notified.size());

        approvals.reset();
        CHECK(approvals.pending().empty());

        std::cout << "PASS test-approval-queue checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL test-approval-queue checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
