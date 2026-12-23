#include "server-neurosymbolic.h"

#include "server-agent-safety.h"

#include <algorithm>
#include <cctype>
#include <set>

namespace server_neurosymbolic {

namespace {

bool identifier_like(const std::string & s) {
    if (s.empty() || s.size() > 64) {
        return false;
    }
    if (!std::isalpha(static_cast<unsigned char>(s[0])) && s[0] != '_') {
        return false;
    }
    for (char c : s) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') {
            return false;
        }
    }
    return true;
}

bool reject(const std::string & error, parse_result & out) {
    out.ok = false;
    out.error = error;
    return false;
}

// Closed key set: an unknown key is a rejection, never ignored.
bool check_keys(const json & value, const std::set<std::string> & allowed, const char * where, parse_result & out) {
    if (!value.is_object()) {
        return reject(std::string(where) + " must be an object", out);
    }
    for (const auto & item : value.items()) {
        if (!allowed.count(item.key())) {
            return reject(std::string(where) + " has unknown key '" + item.key() + "'", out);
        }
    }
    return true;
}

bool parse_datalog(const json & body, intent & value, parse_result & out) {
    if (!check_keys(body, {"engine", "facts", "rules", "query"}, "datalog intent", out)) {
        return false;
    }
    if (!body.contains("facts") || !body["facts"].is_array()) {
        return reject("datalog.facts must be an array", out);
    }
    if (body["facts"].size() > limits::max_facts) {
        return reject("datalog.facts exceeds the fact bound", out);
    }
    for (const auto & fact : body["facts"]) {
        if (!fact.is_array() || fact.empty() || fact.size() > limits::max_fact_arity + 1) {
            return reject("each fact is an array [predicate, constants...] within the arity bound", out);
        }
        for (size_t i = 0; i < fact.size(); ++i) {
            if (!fact[i].is_string()) {
                return reject("fact terms must be strings", out);
            }
            if (fact[i].get<std::string>().size() > 512) {
                return reject("fact term exceeds 512 bytes", out);
            }
        }
        if (!identifier_like(fact[0].get<std::string>())) {
            return reject("fact predicate is not an identifier", out);
        }
        value.datalog.facts.push_back(fact.get<std::vector<std::string>>());
    }
    size_t rule_bytes = 0;
    if (body.contains("rules")) {
        if (!body["rules"].is_array() || body["rules"].size() > limits::max_rules) {
            return reject("datalog.rules must be an array within the rule bound", out);
        }
        for (const auto & rule : body["rules"]) {
            if (!rule.is_string() || rule.get<std::string>().size() > limits::max_rule_bytes) {
                return reject("each rule must be a bounded string", out);
            }
            rule_bytes += rule.get<std::string>().size();
            value.datalog.rules.push_back(rule.get<std::string>());
        }
    }
    if (rule_bytes > limits::max_output_bytes / 2) {
        return reject("datalog rules exceed the total byte bound", out);
    }
    if (body.contains("query")) {
        if (!body["query"].is_string() || body["query"].get<std::string>().size() > limits::max_query_bytes ||
                !identifier_like(body["query"].get<std::string>())) {
            return reject("datalog.query must be a bounded identifier", out);
        }
        value.datalog.query = body["query"].get<std::string>();
    }
    return true;
}

bool parse_sat(const json & body, intent & value, parse_result & out) {
    if (!check_keys(body, {"engine", "clauses"}, "sat intent", out)) {
        return false;
    }
    if (!body.contains("clauses") || !body["clauses"].is_array() || body["clauses"].empty() ||
            body["clauses"].size() > limits::max_clauses) {
        return reject("sat.clauses must be a non-empty array within the clause bound", out);
    }
    for (const auto & clause : body["clauses"]) {
        if (!clause.is_array() || clause.empty() || clause.size() > limits::max_clause_len) {
            return reject("each clause is a non-empty array within the length bound", out);
        }
        std::vector<int> parsed;
        for (const auto & lit : clause) {
            if (!lit.is_number_integer()) {
                return reject("clause literals must be integers", out);
            }
            const int v = lit.get<int>();
            if (v == 0 || std::abs(v) > limits::max_sat_var) {
                return reject("clause literal out of the variable bound", out);
            }
            parsed.push_back(v);
        }
        value.sat.clauses.push_back(std::move(parsed));
    }
    return true;
}

} // namespace

const char * engine_name(engine value) {
    switch (value) {
        case engine::datalog: return "datalog";
        case engine::sat:     return "sat";
    }
    return "unknown";
}

parse_result parse_intent(const std::string & model_output) {
    parse_result out;
    if (model_output.size() > limits::max_output_bytes) {
        reject("model output exceeds the intent byte bound", out);
        return out;
    }
    const std::string open_tag = "```neurosym";
    const size_t open = model_output.find(open_tag);
    if (open == std::string::npos) {
        reject("no ```neurosym intent block", out);
        return out;
    }
    if (model_output.find(open_tag, open + open_tag.size()) != std::string::npos) {
        reject("more than one intent block", out);
        return out;
    }
    size_t body_start = open + open_tag.size();
    while (body_start < model_output.size() &&
            std::isspace(static_cast<unsigned char>(model_output[body_start]))) {
        ++body_start;
    }
    const size_t fence_end = model_output.find("```", body_start);
    if (fence_end == std::string::npos) {
        reject("intent block is not closed", out);
        return out;
    }
    const std::string body_text = model_output.substr(body_start, fence_end - body_start);

    json body;
    try {
        body = json::parse(body_text);
    } catch (const std::exception & e) {
        reject(std::string("intent is not valid JSON: ") + e.what(), out);
        return out;
    }
    if (!body.is_object() || !body.contains("engine") || !body["engine"].is_string()) {
        reject("intent must be an object with a string engine", out);
        return out;
    }
    const std::string name = body["engine"].get<std::string>();
    intent value;
    bool ok = false;
    if (name == "datalog") {
        value.kind = engine::datalog;
        ok = parse_datalog(body, value, out);
    } else if (name == "sat") {
        value.kind = engine::sat;
        ok = parse_sat(body, value, out);
    } else {
        // The engine is a closed set. A model cannot name a new executor.
        reject("unknown engine '" + name + "' (allowed: datalog, sat)", out);
        return out;
    }
    if (!ok) {
        return out;
    }
    out.ok = true;
    out.value = std::move(value);
    return out;
}

json execution_result::to_json() const {
    json out = {{"ok", ok}, {"engine", engine_name(kind)}};
    if (!error.empty()) {
        out["error"] = error;
    }
    if (kind == engine::datalog) {
        out["derived"] = derived;
        out["contradictions"] = contradictions;
    } else {
        out["satisfiable"] = satisfiable;
        json assignment_json = json::object();
        for (const auto & kv : assignment) {
            assignment_json[std::to_string(kv.first)] = kv.second;
        }
        out["assignment"] = std::move(assignment_json);
        out["decisions"] = decisions;
        out["unit_propagations"] = unit_propagations;
    }
    return out;
}

execution_result execute(const intent & value) {
    execution_result out;
    out.kind = value.kind;
    if (value.kind == engine::datalog) {
        server_agent_safety::DatalogEngine datalog;
        std::string error;
        for (const auto & fact : value.datalog.facts) {
            if (fact.empty()) {
                continue;
            }
            const std::vector<std::string> constants(fact.begin() + 1, fact.end());
            if (!datalog.add_fact(fact[0], constants, &error)) {
                out.error = "fact rejected: " + error;
                return out;
            }
        }
        for (const auto & rule : value.datalog.rules) {
            if (!datalog.load_program(rule, &error)) {
                out.error = "rule rejected: " + error;
                return out;
            }
        }
        if (!datalog.evaluate(&error)) {
            out.error = "evaluation rejected: " + error;
            return out;
        }
        if (!value.datalog.query.empty()) {
            out.derived = datalog.query(value.datalog.query);
        }
        out.contradictions = datalog.contradictions();
        out.ok = true;
        return out;
    }

    server_agent_safety::DPLLVerifier::cnf_formula formula;
    for (const auto & clause : value.sat.clauses) {
        formula.push_back(clause);
    }
    const auto result = server_agent_safety::DPLLVerifier::solve(formula);
    out.satisfiable = result.satisfiable;
    out.assignment = result.assignment;
    out.decisions = result.decisions;
    out.unit_propagations = result.unit_propagations;
    out.ok = true;
    return out;
}

} // namespace server_neurosymbolic
