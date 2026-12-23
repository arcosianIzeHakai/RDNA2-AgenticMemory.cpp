#pragma once
// 1246 - Neurosymbolic hybrid architecture: the routing boundary between the
// non-deterministic semantic parser (the model) and the deterministic engines.
//
// The model only ever produces *untrusted text*. `parse_intent` turns that
// text into a closed-schema, bounded, typed `intent` - or rejects it. Nothing
// else from the model output crosses the boundary. `execute` runs only a
// validated `intent` on the symbolic engines (Datalog fixed point or DPLL), so
// the logical operations are deterministic and reproducible: the same intent
// always produces the same result, independent of the model.
//
// The intent block is one fenced ```neurosym JSON object inside the model
// output:
//
//   {"engine":"datalog",
//    "facts":[["edge","a","b"],["edge","b","c"]],
//    "rules":["path(X,Y) :- edge(X,Y).","path(X,Y) :- path(X,Z), edge(Z,Y)."],
//    "query":"path"}
//
//   {"engine":"sat","clauses":[[1,2],[-1,3],[-2,-3]]}

#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace server_neurosymbolic {

using json = nlohmann::json;

enum class engine {
    datalog = 0,
    sat,
};

const char * engine_name(engine value);

struct datalog_program {
    std::vector<std::vector<std::string>> facts; // [predicate, constants...]
    std::vector<std::string> rules;
    std::string query;
};

struct sat_formula {
    std::vector<std::vector<int>> clauses; // 1-indexed literals, sign = polarity
};

struct intent {
    engine kind = engine::datalog;
    datalog_program datalog;
    sat_formula sat;
};

// Hard bounds enforced at the boundary, before any engine sees the data.
struct limits {
    static constexpr size_t max_output_bytes = 64 * 1024;
    static constexpr size_t max_facts        = 256;
    static constexpr size_t max_fact_arity   = 8;
    static constexpr size_t max_rules        = 64;
    static constexpr size_t max_rule_bytes   = 1024;
    static constexpr size_t max_query_bytes  = 256;
    static constexpr size_t max_clauses      = 256;
    static constexpr size_t max_clause_len   = 16;
    static constexpr int    max_sat_var      = 64;
};

struct parse_result {
    bool ok = false;
    intent value;
    std::string error;
};

// Extracts and validates exactly one ```neurosym block. Pure: no engine runs
// here. Rejects missing/duplicate blocks, malformed JSON, unknown or extra
// keys, wrong types, out-of-bounds values and any engine name outside the
// closed set {datalog, sat}.
parse_result parse_intent(const std::string & model_output);

struct execution_result {
    bool ok = false;
    engine kind = engine::datalog;
    std::string error;
    // datalog
    std::vector<std::vector<std::string>> derived;
    std::vector<std::vector<std::string>> contradictions;
    // sat
    bool satisfiable = false;
    std::map<int, bool> assignment;
    int decisions = 0;
    int unit_propagations = 0;

    json to_json() const;
};

// Deterministic: runs the validated intent on the symbolic engine only.
// A semantic error (bad Datalog syntax, unstratifiable negation) is reported
// in `error`, never thrown.
execution_result execute(const intent & value);

} // namespace server_neurosymbolic
