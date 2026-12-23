// 1246 - Neurosymbolic hybrid architecture: the routing boundary.
//
// The model output is untrusted text. The test feeds realistic model-shaped
// text (prose + one fenced intent) through the boundary, proves that only a
// closed-schema validated intent reaches the deterministic engines, that the
// engines derive/decide the expected results, that execution is reproducible,
// and that injection attempts and out-of-bound intents are rejected rather
// than executed.
#include "../../tools/server/server-neurosymbolic.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace server_neurosymbolic;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static intent must_parse(const std::string & text) {
    const auto r = parse_intent(text);
    if (!r.ok) throw std::runtime_error("expected a valid intent, got: " + r.error);
    return r.value;
}

int main() {
    try {
        // 1. A datalog intent inside prose is routed and executed symbolically.
        {
            const std::string model_output =
                "I checked the graph and the transitive closure is consistent.\n"
                "```neurosym\n"
                "{\"engine\":\"datalog\","
                "\"facts\":[[\"edge\",\"a\",\"b\"],[\"edge\",\"b\",\"c\"],[\"edge\",\"c\",\"d\"],[\"p\",\"q\"],[\"q\",\"q\"]],"
                "\"rules\":[\"path(X,Y) :- edge(X,Y).\",\"path(X,Y) :- path(X,Z), edge(Z,Y).\","
                "\"contradiction(X) :- p(X), q(X).\"],"
                "\"query\":\"path\"}\n"
                "```\n";
            const intent in = must_parse(model_output);
            CHECK(in.kind == engine::datalog);
            CHECK(in.datalog.facts.size() == 5);
            CHECK(in.datalog.rules.size() == 3);
            CHECK(in.datalog.query == "path");

            const auto result = execute(in);
            CHECK(result.ok);
            CHECK(result.derived.size() == 6);
            bool saw_ac = false, saw_ad = false;
            for (const auto & row : result.derived) {
                if (row == std::vector<std::string>{"a", "c"}) saw_ac = true;
                if (row == std::vector<std::string>{"a", "d"}) saw_ad = true;
            }
            CHECK(saw_ac); // derived, never asserted
            CHECK(saw_ad);
            CHECK(result.contradictions.size() == 1 && result.contradictions[0] == std::vector<std::string>{"q"});
            // Deterministic: a fresh execution yields byte-identical JSON.
            CHECK(execute(in).to_json() == result.to_json());
        }

        // 2. A SAT intent is decided and its assignment actually satisfies the
        //    formula.
        {
            const intent in = must_parse(
                "```neurosym {\"engine\":\"sat\",\"clauses\":[[1,2],[-1,3],[-2,-3]]} ```");
            CHECK(in.kind == engine::sat);
            const auto result = execute(in);
            CHECK(result.ok && result.satisfiable);
            for (const auto & clause : in.sat.clauses) {
                bool satisfied = false;
                for (int lit : clause) {
                    const auto it = result.assignment.find(std::abs(lit));
                    if (it != result.assignment.end() && it->second == (lit > 0)) satisfied = true;
                }
                CHECK(satisfied);
            }
            CHECK(execute(in).to_json() == result.to_json());

            const intent unsat = must_parse("```neurosym {\"engine\":\"sat\",\"clauses\":[[1],[-1]]}```");
            const auto unsat_result = execute(unsat);
            CHECK(unsat_result.ok && !unsat_result.satisfiable);
        }

        // 3. Rejections at the boundary: nothing reaches an engine.
        {
            auto rejected = [](const std::string & text) {
                const auto r = parse_intent(text);
                return !r.ok && !r.error.empty();
            };
            CHECK(rejected("no intent here"));
            CHECK(rejected("```neurosym {\"engine\":\"datalog\",\"facts\":[]}``` "
                           "```neurosym {\"engine\":\"datalog\",\"facts\":[]}```"));
            CHECK(rejected("```neurosym {\"engine\":\"datalog\",\"facts\":[]} ")); // unclosed
            CHECK(rejected("```neurosym not json```"));
            // Unknown executor: the engine set is closed.
            CHECK(rejected("```neurosym {\"engine\":\"powershell\",\"cmd\":\"whoami\"}```"));
            // Extra key smuggled next to a valid engine is rejected.
            CHECK(rejected("```neurosym {\"engine\":\"datalog\",\"facts\":[],\"cmd\":\"whoami\"}```"));
            // Wrong types and non-string constants.
            CHECK(rejected("```neurosym {\"engine\":\"datalog\",\"facts\":[[\"p\",1]]}```"));
            CHECK(rejected("```neurosym {\"engine\":\"datalog\",\"facts\":\"p(a)\"}```"));
            CHECK(rejected("```neurosym {\"engine\":\"datalog\",\"facts\":[[\"not an id\",\"a\"]]}```"));
            // SAT bounds: zero and out-of-range variables, empty clauses.
            CHECK(rejected("```neurosym {\"engine\":\"sat\",\"clauses\":[[0]]}```"));
            CHECK(rejected("```neurosym {\"engine\":\"sat\",\"clauses\":[[65]]}```"));
            CHECK(rejected("```neurosym {\"engine\":\"sat\",\"clauses\":[[]]}```"));
            CHECK(rejected("```neurosym {\"engine\":\"sat\",\"clauses\":[]}```"));
            // Byte bound.
            CHECK(rejected("```neurosym {\"engine\":\"datalog\",\"facts\":[[\"p\",\"" +
                    std::string(limits::max_output_bytes, 'x') + "\"]]}```"));
        }

        // 4. The model's strings stay inert data. A fact constant that looks
        //    like Datalog/shell code is returned verbatim as a constant and
        //    never changes the program or the process.
        {
            const std::string payload = "x). shell(rm -rf /) :-";
            const intent in = must_parse(
                "```neurosym {\"engine\":\"datalog\","
                "\"facts\":[[\"cmd\",\"" + payload + "\"],[\"cmd\",\"safe\"]],"
                "\"query\":\"cmd\"}```");
            const auto result = execute(in);
            CHECK(result.ok);
            CHECK(result.derived.size() == 2);
            bool exact = false;
            for (const auto & row : result.derived) {
                if (row.size() == 1 && row[0] == payload) exact = true;
            }
            CHECK(exact); // byte-identical constant, not interpreted

            // A malformed rule is a semantic error reported by the engine, not
            // executed and not thrown.
            const intent bad_rule = must_parse(
                "```neurosym {\"engine\":\"datalog\",\"facts\":[[\"p\",\"a\"]],"
                "\"rules\":[\"this is not datalog\"]}```");
            const auto bad_result = execute(bad_rule);
            CHECK(!bad_result.ok);
            CHECK(bad_result.error.find("rule rejected") == 0);

            // Unstratifiable negation is refused by the fixed-point evaluator.
            const intent cycle = must_parse(
                "```neurosym {\"engine\":\"datalog\",\"facts\":[[\"seed\",\"a\"]],"
                "\"rules\":[\"p(X) :- seed(X), not q(X).\",\"q(X) :- p(X).\"]}```");
            const auto cycle_result = execute(cycle);
            CHECK(!cycle_result.ok);
            CHECK(cycle_result.error.find("unstratifiable") != std::string::npos);
        }

        // 5. The boundary type carries no model text: an executed intent is
        //    equal regardless of the prose around it.
        {
            const std::string block = "{\"engine\":\"sat\",\"clauses\":[[1,-2],[2]]}";
            const auto a = parse_intent("Sure, here is the plan:\n```neurosym " + block + "```\nDone.");
            const auto b = parse_intent("```neurosym\n" + block + "\n```");
            CHECK(a.ok && b.ok);
            CHECK(execute(a.value).to_json() == execute(b.value).to_json());
        }

        std::cout << "PASS neurosymbolic checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL neurosymbolic checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
