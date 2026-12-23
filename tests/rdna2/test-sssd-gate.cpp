// The acceptance-adaptive SSSD gate: EMA-based suspension (no single accept
// resets it, unproductive rounds count), suspension at sustained low
// acceptance, probes with doubling backoff 64..512, resume only after sustained
// good probes, and never a suspension at high acceptance. No model, no GPU.
#include "speculative.h"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace common_speculative_gate;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

// The gate's whole mutable state, fed the way the speculative impl feeds it.
struct gate_state {
    bool suspended = false;
    uint32_t probe_rounds = 0, probe_backoff = 64, resume_streak = 0, rounds = 0;
    double ema = 0.5;
    uint64_t win_drafted = 0, win_accepted = 0, n_suspend = 0, n_probe = 0;

    void feed(uint16_t n_acc, uint32_t last) {
        gate_after_accept(suspended, probe_rounds, probe_backoff, ema, resume_streak, rounds,
                win_drafted, win_accepted, n_suspend, n_acc, last);
    }
    bool before() {
        return gate_before_draft(suspended, probe_rounds, probe_backoff, n_probe);
    }
};

int main() {
    try {
        // High acceptance never suspends, even over many rounds.
        {
            gate_state g;
            for (int i = 0; i < 200; ++i) {
                CHECK(g.before());
                g.feed(8, 8);
            }
            CHECK(!g.suspended && g.n_suspend == 0 && g.n_probe == 0);
            CHECK(g.ema > 0.9);
        }
        // Zero acceptance suspends within a bounded number of rounds.
        {
            gate_state g;
            int n = 0;
            while (!g.suspended && n < 20) { g.feed(0, 8); ++n; }
            CHECK(g.suspended && g.n_suspend == 1 && n <= 8);
            CHECK(g.probe_backoff == 64 && g.probe_rounds == 64);
        }
        // The measured failure case: 10% acceptance (1 of 10) must suspend too.
        {
            gate_state g;
            int n = 0;
            while (!g.suspended && n < 40) { g.feed(1, 10); ++n; }
            CHECK(g.suspended && g.n_suspend == 1 && n <= 12);
        }
        // Unproductive rounds (nothing drafted) still pull the EMA down and
        // suspend: the live low-acceptance case where the drafter finds almost
        // nothing but keeps searching.
        {
            gate_state g;
            int n = 0;
            while (!g.suspended && n < 20) { g.feed(0, 0); ++n; }
            CHECK(g.suspended && g.n_suspend == 1 && n <= 10);
        }
        // One accepted token among rejects does not keep it running forever.
        {
            gate_state g;
            int n = 0;
            while (!g.suspended && n < 40) { g.feed((n % 4 == 0) ? 1 : 0, 8); ++n; }
            CHECK(g.suspended && g.n_suspend == 1);
        }
        // Suspended rounds are skipped; the probe is scheduled after the backoff count
        // and the backoff doubles on every further probe, capped at 512.
        {
            gate_state g;
            g.suspended = true;
            g.probe_rounds = 64;
            int skipped = 0;
            while (g.probe_rounds > 0) { CHECK(!g.before()); ++skipped; }
            CHECK(skipped == 64);
            CHECK(g.before()); // probe
            CHECK(g.n_probe == 1 && g.probe_rounds == 64 && g.probe_backoff == 128);
            g.probe_rounds = 0; CHECK(g.before()); CHECK(g.n_probe == 2 && g.probe_backoff == 256);
            g.probe_rounds = 0; CHECK(g.before()); CHECK(g.probe_backoff == 512);
            g.probe_rounds = 0; CHECK(g.before()); CHECK(g.probe_backoff == 512);
            g.probe_rounds = 0; CHECK(g.before()); CHECK(g.probe_backoff == 512); // cap
        }
        // Resume needs sustained acceptance: one good probe is not enough.
        {
            gate_state g;
            g.suspended = true;
            g.probe_backoff = 512;
            g.ema = 0.1;
            g.feed(8, 8);
            CHECK(g.suspended && g.resume_streak == 1);
            g.feed(8, 8);
            CHECK(!g.suspended && g.resume_streak == 0 && g.probe_backoff == 64 && g.probe_rounds == 0);
        }
        // A bad probe in between resets the streak.
        {
            gate_state g;
            g.suspended = true;
            g.probe_backoff = 64;
            g.ema = 0.1;
            g.feed(8, 8);
            CHECK(g.suspended && g.resume_streak == 1);
            g.feed(0, 8);
            CHECK(g.suspended && g.resume_streak == 0);
            g.feed(8, 8);
            CHECK(g.suspended && g.resume_streak == 1);
        }
        // A single accepted token in a non-probe round does not resume either.
        {
            gate_state g;
            g.suspended = true;
            g.ema = 0.1;
            g.feed(1, 8);
            CHECK(g.suspended);
        }
        // The read-path type carries exactly the fields the helpers update, so a
        // stats snapshot can be asserted after a synthetic stream.
        {
            gate_stats stats;
            for (int i = 0; i < 6 && !stats.suspended; ++i) {
                CHECK(gate_before_draft(stats.suspended, stats.probe_rounds, stats.probe_backoff, stats.n_probe));
                gate_after_accept(stats.suspended, stats.probe_rounds, stats.probe_backoff,
                        stats.ema_accept, stats.resume_streak, stats.rounds,
                        stats.win_drafted, stats.win_accepted, stats.n_suspend, 0, 8);
            }
            CHECK(stats.suspended && stats.n_suspend == 1 && stats.n_probe == 0);
            CHECK(stats.probe_backoff == 64 && stats.probe_rounds == 64);
            CHECK(stats.ema_accept < 0.3 && stats.rounds == 0);
            // Suspended rounds are skipped, not drafted.
            CHECK(!gate_before_draft(stats.suspended, stats.probe_rounds, stats.probe_backoff, stats.n_probe));
            CHECK(stats.probe_rounds == 63);
        }
        std::printf("PASS sssd_gate checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL sssd_gate: %s\n", e.what());
        return 1;
    }
}
