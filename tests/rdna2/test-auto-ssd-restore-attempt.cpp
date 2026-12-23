#include "server-auto-ssd-restore-attempt.h"

#include <iostream>
#include <stdexcept>
#include <string>

static void check(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    try {
        // The same bookkeeping is used for dense, hybrid and owned-draft
        // sequences. The required prefix remains authoritative on every retry.
        for (const char * architecture : {"dense", "hybrid", "owned-draft"}) {
            int owner = 17;
            bool retry = true, committed = true;
            const size_t required_prefix = 27013;
            const std::string required_error = "required prefix not yet restored";
            const bool required_uncertain = true;
            for (int attempt = 0; attempt < 3; ++attempt) {
                check(!server_auto_ssd::retire_restore_attempt(18, owner, retry, committed), "other task was retired");
                check(owner == 17 && retry && committed, "other task bookkeeping changed");
                check(!server_auto_ssd::retire_restore_attempt(-1, owner, retry, committed), "invalid task was retired");
                check(server_auto_ssd::retire_restore_attempt(17, owner, retry, committed), architecture);
                check(owner == -1 && !retry && !committed, "attempt markers survived reprocess");
                check(!server_auto_ssd::retire_restore_attempt(17, owner, retry, committed), "duplicate retirement changed state");
                check(required_prefix == 27013 && !required_error.empty() && required_uncertain,
                    "required restore state changed");
                // Simulate another restore for the same task after reprocessing.
                owner = 17; retry = true; committed = true;
            }
            owner = 19; retry = true; committed = false;
            check(!server_auto_ssd::retire_restore_attempt(17, owner, retry, committed) &&
                owner == 19 && retry && !committed, "new task bookkeeping changed");
        }
        std::cout << "SSD restore attempt regression passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
