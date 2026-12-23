#include "../../tools/server/server-draft-width-trial.h"

#include <cstdio>
#include <cstdlib>

namespace {

void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", reason);
        std::exit(1);
    }
}

} // namespace

int main() {
    using server_draft_width_trial::parse_plan;
    const std::string fingerprint(64, 'a');
    nlohmann::json config = {{"schema", 1}, {"cache_fingerprint", fingerprint},
                             {"allocation_salt", std::string(64, 'b')},
                             {"baseline_cap", 12}, {"candidate_cap", 4}};
    const auto good = parse_plan(config.dump());
    const auto formatted = parse_plan(config.dump(2));
    require(good && formatted && good->sha256 != formatted->sha256, "valid plan or receipt failed");
    require(good->assign(std::string(64, 'c'), 12, "profile", "chat").width == 0, "model fingerprint mismatch enrolled");
    require(good->assign(fingerprint, 16, "profile", "chat").width == 0, "unexpected baseline enrolled");
    require(good->assign(fingerprint, 12, "profile", "").width == 0, "missing conversation enrolled");
    require(good->assign(fingerprint, 12, "", "chat").width == 0, "missing profile enrolled");

    unsigned variants = 0;
    for (unsigned i = 0; i < 64; ++i) {
        const std::string chat = "chat-" + std::to_string(i);
        const auto assigned = good->assign(fingerprint, 12, "profile", chat);
        const auto repeated = formatted->assign(fingerprint, 12, "profile", chat);
        require(assigned.width == repeated.width && assigned.candidate == repeated.candidate,
                "formatting changed a conversation's assignment");
        require(assigned.width == (assigned.candidate ? 4u : 12u), "assignment outside declared envelope");
        variants |= assigned.candidate ? 2u : 1u;
    }
    require(variants == 3, "only one arm received assignments");

    auto invalid = config;
    invalid["context"] = 512;
    require(!parse_plan(invalid.dump()), "plan allowed a context override");
    invalid = config;
    invalid["candidate_cap"] = 13;
    require(!parse_plan(invalid.dump()), "plan exceeded baseline width");
    invalid["candidate_cap"] = 0;
    require(!parse_plan(invalid.dump()), "zero-width candidate was accepted");
    require(!parse_plan(config.dump().substr(0, config.dump().size() - 1) + ",\"candidate_cap\":2}"),
            "ambiguous duplicate keys accepted");
    require(!parse_plan(std::string(4097, ' ')), "oversize plan was accepted");
    std::puts("draft width trial: both arms, sticky assignment and scope checks passed");
    return 0;
}
