// 1183 DMA dual-pulse scheduler: directed work preempts undirected, the
// undirected share is capped per window, and the clock is bounded.
#include "server-dma-scheduler.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_dma;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

int main() {
    try {
        config cfg;
        cfg.pulse_period_ms = 1000;
        cfg.directed_burst = 2;
        cfg.undirected_burst = 1;
        cfg.window_periods = 4;
        cfg.max_undirected_per_window = 1;
        scheduler sched(cfg);

        // Idle: no work, no pulses (one period consumed at t=1000).
        CHECK(sched.tick(1000).empty());

        // Queue both kinds. Directed work must drain first.
        for (int i = 0; i < 4; ++i) sched.enqueue_directed("goal-" + std::to_string(i));
        for (int i = 0; i < 4; ++i) sched.enqueue_undirected("explore-" + std::to_string(i));
        const auto first = sched.tick(3000); // periods 2000 and 3000, burst 2 each
        CHECK(sched.directed_pending() == 0);
        CHECK(sched.undirected_pending() == 4);
        size_t directed = 0;
        for (const auto & p : first) {
            if (p.kind == pulse_kind::directed) ++directed;
            else CHECK(false); // undirected must never run while directed work is pending
        }
        CHECK(directed == 4);

        // Idle afterwards: undirected runs at a rate of one per 4 periods.
        const auto second = sched.tick(11000); // 8 more periods (index 3..10)
        size_t undirected = 0;
        for (const auto & p : second) {
            if (p.kind == pulse_kind::undirected) ++undirected;
        }
        CHECK(undirected == 2); // floor(10 / 4) total allowance, none used before
        CHECK(sched.undirected_pending() == 2);

        // Measured duty cycle stays at or below the 25% cap.
        std::printf("DMA pulses: directed=%zu undirected=%zu duty=%d%%\n",
                sched.directed_pulses(), sched.undirected_pulses(), sched.undirected_share_percent());
        CHECK(sched.undirected_share_percent() <= 25);

        // Deterministic: a second scheduler fed the same sequence has the same history.
        scheduler twin(cfg);
        for (int i = 0; i < 4; ++i) twin.enqueue_directed("goal-" + std::to_string(i));
        for (int i = 0; i < 4; ++i) twin.enqueue_undirected("explore-" + std::to_string(i));
        twin.tick(1000);
        twin.tick(3000);
        twin.tick(11000);
        CHECK(twin.history().size() == sched.history().size());

        // Bounded per tick: a long gap cannot exceed max_pulses_per_tick.
        scheduler bounded(cfg);
        for (int i = 0; i < 100; ++i) bounded.enqueue_directed("g" + std::to_string(i));
        CHECK(bounded.tick(1000000).size() <= (size_t) cfg.max_pulses_per_tick);

        // Empty ids and invalid configs are refused.
        bool threw = false;
        try { sched.enqueue_directed(""); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
        threw = false;
        try { scheduler bad(config{ 0 }); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);

        std::printf("PASS dma_scheduler checks=%u no_GPU=true\n", checks);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL dma_scheduler checks=%u: %s\n", checks, e.what());
        return 1;
    }
}
