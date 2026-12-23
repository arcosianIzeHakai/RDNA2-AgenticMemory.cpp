#pragma once
// 1253 - the generative half of skill authoring: model answer -> trajectory
// record -> the installed host verifier -> the authoring queue.
//
// The model is asked for one bounded JSON trajectory record - the same record
// server-skill-authoring-trajectory.h consumes - and nothing it writes is
// trusted: the record is parsed with the bounded parser, every check of the
// host verifier runs, and a proposal reaches the queue only when the verdict
// accepted it. A weak model therefore fails closed (a rejection is a valid
// outcome), and an unparseable answer queues nothing.

#include "server-skill-authoring-trajectory.h"

#include <cstddef>
#include <functional>
#include <string>

namespace server_skill_authoring_generative {

namespace detail_traj = server_skill_authoring_trajectory;

// The prompt asking the model for one trajectory record proposing a skill for
// `topic`. The record shape is the one the verifier documents.
inline std::string build_prompt(const std::string & topic) {
    return "You are authoring one reusable skill. Reply with exactly one JSON object, no prose:\n"
           "{\"id\":\"<short id>\",\"turns\":[{\"role\":\"assistant\",\"tool\":\"propose_skill\","
           "\"arguments\":{\"name\":\"<safe-name>\",\"summary\":\"<one line>\","
           "\"source\":\"---\\nname: <safe-name>\\ndescription: <one line>\\n---\\n<skill instructions>\","
           "\"manifest\":{\"allow_network\":false,\"allow_script_exec\":false,"
           "\"allowed_paths\":[],\"required_tools\":[]}}}],\"checks\":[]}\n"
           "The skill is read-only: it must not touch the network or run scripts.\n"
           "Topic: " + topic;
}

// Extracts the first balanced JSON object from the answer: the model may wrap
// it in prose or a ```json fence. Refuses an answer without one.
inline bool extract_record(const std::string & answer, std::string & record, std::string & error) {
    record.clear();
    error.clear();
    const size_t begin = answer.find('{');
    if (begin == std::string::npos) {
        error = "the model answer contains no JSON record";
        return false;
    }
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (size_t i = begin; i < answer.size(); ++i) {
        const char c = answer[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{') {
            ++depth;
        } else if (c == '}') {
            if (--depth == 0) {
                record = answer.substr(begin, i - begin + 1);
                return true;
            }
        }
    }
    error = "the model answer has an unterminated JSON record";
    return false;
}

struct outcome {
    bool parsed = false;
    bool accepted = false;
    std::string error;         // parse/transport error; the verdict carries its reasons
    std::string model_output;  // the exact answer generate() consumed
    detail_traj::trajectory record;
    detail_traj::verdict verdict;
};

// Parses the model answer and runs the host verifier. `accepted` is true only
// when the record parsed and every verification check passed.
inline outcome consume(const std::string & answer, const detail_traj::limits & lim = {}) {
    outcome out;
    std::string text;
    if (!extract_record(answer, text, out.error)) return out;
    if (!detail_traj::parse_trajectory(text, out.record, out.error, lim)) return out;
    out.parsed = true;
    out.verdict = detail_traj::verify_trajectory(out.record, lim);
    out.accepted = out.verdict.accepted;
    return out;
}

// The route's generate step: asks the model callback for an answer to the
// authoring prompt and consumes it. A missing callback is refused (fail
// closed) and leaves `error` set. Kept model-free so a test can mock it.
inline outcome generate(const std::function<std::string(const std::string &, int32_t)> & complete,
        const std::string & topic, int32_t max_tokens = 512, const detail_traj::limits & lim = {}) {
    outcome out;
    if (!complete) {
        out.error = "generative authoring has no model callback";
        return out;
    }
    const std::string answer = complete(build_prompt(topic), max_tokens);
    out = consume(answer, lim);
    out.model_output = answer;
    return out;
}

// Wires an outcome to the queue: the callback runs only for an accepted
// verdict, so a rejected proposal is never queued.
template <typename Enqueue>
bool queue_if_accepted(const outcome & result, Enqueue && enqueue, std::string * error = nullptr) {
    if (!result.accepted) {
        if (error) {
            *error = result.parsed ? "the verifier rejected the proposal" : result.error;
        }
        return false;
    }
    return enqueue(result.verdict.extracted);
}

} // namespace server_skill_authoring_generative
