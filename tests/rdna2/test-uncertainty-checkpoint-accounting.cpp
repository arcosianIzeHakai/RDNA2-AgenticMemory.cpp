#include "server-uncertainty-checkpoint.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct guard_history {
    std::vector<int> tokens;
    int checks = 0;
};
struct guard_event {
    std::string action;
    int position = 0;
};
static void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    try {
        server_uncertainty_checkpoint_accounting<guard_history, guard_event> early, late;
        guard_history guard{{1, 2, 3}, 2};
        guard_event event{"force-close", 3};
        int32_t interventions = 1, reasoning = 2, visible = 1;
        early.capture(guard, event, interventions, reasoning, visible, 12, 3, 2, 5, 7);

        // A later checkpoint is independent of the earlier guard and event.
        guard.tokens.push_back(4); ++guard.checks;
        event = {"stop", 4};
        interventions = 2; reasoning = 2; visible = 2;
        late.capture(guard, event, interventions, reasoning, visible, 17, 4, 6, 8, 10);
        guard.tokens.push_back(5); ++guard.checks;
        event = {"discarded", 5};
        interventions = 3; reasoning = 4; visible = 3;

        early.restore(guard, event, interventions, reasoning, visible);
        check(guard.tokens == std::vector<int>({1, 2, 3}) && guard.checks == 2, "guard history not restored");
        check(event.action == "force-close" && event.position == 3, "event not restored");
        check(interventions == 1 && reasoning == 2 && visible == 1, "token accounting not restored");
        check(early.output_bytes == 12 && early.output_tokens == 3 && early.output_probs == 2 &&
            early.suffix_tokens == 5 && early.generated_count == 7, "early output boundary changed");

        // Restoring again must use the snapshot, not the subsequently mutated state.
        guard.tokens.push_back(99); event.action = "mutated";
        interventions = 7; reasoning = 8; visible = 9;
        early.restore(guard, event, interventions, reasoning, visible);
        check(guard.tokens == std::vector<int>({1, 2, 3}) && event.action == "force-close" &&
            interventions == 1 && reasoning == 2 && visible == 1, "repeated restore changed snapshot");
        late.restore(guard, event, interventions, reasoning, visible);
        check(guard.tokens == std::vector<int>({1, 2, 3, 4}) && guard.checks == 3 &&
            event.action == "stop" && event.position == 4, "later snapshot was not independent");
        check(interventions == 2 && reasoning == 2 && visible == 2 && late.output_bytes == 17 &&
            late.output_tokens == 4 && late.output_probs == 6 && late.suffix_tokens == 8 &&
            late.generated_count == 10, "later accounting not restored");
        std::cout << "Uncertainty checkpoint accounting passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
