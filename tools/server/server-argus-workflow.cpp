#include "server-runtime-hub.h"
#include "server-argus-inference.h"

#include <algorithm>
#include <chrono>
#include <set>

namespace server_runtime_hub {
using nlohmann::json;

void RuntimeHub::stop_argus_worker() {
    argus_worker_stopping_.store(true);
    argus_worker_cv_.notify_all();
    if (argus_worker_thread_.joinable()) argus_worker_thread_.join();
}

bool RuntimeHub::schedule_argus_mission(const std::string & id, std::string & error) {
    server_argus::mission m;
    if (!argus_.get_mission(id, m) || server_argus::mission_state_terminal(m.state) ||
            !m.round_table.is_object() || m.round_table.value("schema", 0) != 1) {
        error = "mission is missing, finished, or has no Round Table";
        return false;
    }
    if (!server_argus_inference::ready()) { error = "normal model transport is unavailable"; return false; }
    std::lock_guard<std::mutex> lock(argus_worker_mu_);
    if (argus_worker_stopping_.load()) { error = "Argus worker is stopping"; return false; }
    if (argus_worker_scheduled_.insert(id).second) argus_worker_queue_.push_back(id);
    else argus_worker_reschedule_.insert(id);
    if (!argus_worker_thread_.joinable()) argus_worker_thread_ = std::thread(&RuntimeHub::argus_worker_loop, this);
    argus_worker_cv_.notify_one();
    return true;
}

void RuntimeHub::argus_worker_loop() {
    for (;;) {
        std::string id;
        {
            std::unique_lock<std::mutex> lock(argus_worker_mu_);
            argus_worker_cv_.wait(lock, [this] { return argus_worker_stopping_.load() || !argus_worker_queue_.empty(); });
            if (argus_worker_stopping_.load()) return;
            id = argus_worker_queue_.front();
            argus_worker_queue_.pop_front();
        }
        try { execute_argus_mission(id); }
        catch (const std::exception & e) {
            server_argus::mission m;
            std::string error;
            if (argus_.get_mission(id, m) && !server_argus::mission_state_terminal(m.state)) {
                auto state = m.round_table;
                state["error"] = e.what();
                state["phase"] = "blocked";
                argus_.commit_round_table(id, state, std::nullopt, false, error);
            }
        }
        std::lock_guard<std::mutex> lock(argus_worker_mu_);
        argus_worker_scheduled_.erase(id);
        if (argus_worker_reschedule_.erase(id)) {
            argus_worker_scheduled_.insert(id);
            argus_worker_queue_.push_back(id);
        }
    }
}

// Every invocation uses the same normal chat pipeline as a user turn. The
// durable cursor advances only after a successful full response.
void RuntimeHub::execute_argus_mission(const std::string & id) {
    for (;;) {
        server_argus::mission m;
        if (!argus_.get_mission(id, m) || server_argus::mission_state_terminal(m.state)) return;
        auto s = m.round_table;
        if (argus_worker_stopping_.load() || s.value("paused", false)) return;
        // Deferred delegations (e.g. a consult invoked from a chat turn the
        // parent must not unload mid-generation) wait for their start time.
        if (s.contains("not_before_ms") && s.at("not_before_ms").is_number_integer()) {
            const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            if (s.at("not_before_ms").get<int64_t>() > now_ms) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                continue;
            }
        }
        if (s.value("kind", std::string()) == "consult" || s.value("kind", std::string()) == "review") {
            execute_native_panel_mission(id);
            return;
        }
        auto save = [&](bool complete = false) {
            std::string error;
            if (!argus_.commit_round_table(id, s, std::nullopt, complete, error)) {
                return false;
            }
            note_argus_step();
            return true;
        };
        auto fail = [&](const std::string & error) {
            s["error"] = error;
            s["phase"] = "blocked";
            save();
        };
        const auto models = s.at("models").get<std::vector<std::string>>();
        if (models.empty()) { fail("no selected models"); return; }
        auto request = [&](const std::string & model, const std::string & conversation, const json & messages) {
            json r = {{"model", model}, {"messages", messages}, {"stream", true}, {"tool_choice", "auto"},
                {"conversation_id", conversation}, {"profile_id", "argus"}, {"branch_id", id}};
            if (s.contains("request_options")) {
                for (auto it = s.at("request_options").begin(); it != s.at("request_options").end(); ++it)
                    r[it.key()] = it.value();
            }
            r["cache_prompt"] = true;
            if (!r.contains("n_predict")) r["n_predict"] = -1; // unlimited; preset defaults cannot bind members
            if (conversation == id + "-plan" || conversation.find(id + "-review-") == 0) {
                const bool planning = conversation == id + "-plan";
                r["stream"] = false;
                json item = {{"type", "string"}};
                if (!planning) {
                    json ids = json::array();
                    const auto count = s.at("criteria").size();
                    for (size_t i = 0; i < count; ++i) ids.push_back("c" + std::to_string(i + 1));
                    item = {{"type", "object"}, {"additionalProperties", false},
                        {"properties", {{"id", {{"type", "string"}, {"enum", ids}}},
                            {"verdict", {{"type", "string"}, {"enum", {"pass", "fail", "pending"}}}},
                            {"evidence", {{"type", "string"}}}}},
                        {"required", {"id", "verdict", "evidence"}}};
                }
                const std::string key = planning ? "criteria" : "verdicts";
                json schema = {{"type", "object"}, {"additionalProperties", false},
                    {"properties", {{key, {{"type", "array"}, {"items", item}}}}}, {"required", {key}}};
                r["response_format"] = {{"type", "json_schema"}, {"json_schema", {
                    {"name", planning ? "mission_criteria" : "mission_verdicts"}, {"strict", true}, {"schema", schema}}}};
            }
            for (const auto * key : {"workspace", "tools"}) if (s.contains(key)) r[key] = s.at(key);
            // Members receive tools through the exact normal main-model
            // request path: the effective list is built with the same
            // RuntimeHub::with_runtime_tools source the chat pipeline uses
            // (server-context.cpp: supplied client tools keep their order,
            // otherwise the runtime manifest is injected) — never a
            // hand-merged catalog list.
            {
                const bool supplied = r.contains("tools") && r.at("tools").is_array();
                const json client_tools = supplied ? r.at("tools") : json::array();
                r["tools"] = to_nlohmann(with_runtime_tools(from_nlohmann(client_tools), supplied));
            }
            // fix17-review item 4: mission allowed_tools is threaded as an
            // internal field and applied LAST at the injection site
            // (server-context.cpp, after with_runtime_tools merges runtime
            // tools), so disallowed runtime-injected tools cannot reappear
            // in the final visible list. The field is stripped there before
            // templating, and the argus inference dispatch loop enforces it
            // again per call. Bare-mission parity: mission tools are
            // caller-supplied exactly like UI-supplied tools, and runtime
            // injection is identical to bare chat — only the final filter
            // differs, which is the mission's explicit gate.
            if (!m.bounds.allowed_tools.empty()) {
                r["__argus_allowed_tools"] = json(m.bounds.allowed_tools);
            }
            if (s.contains("live") && s.at("live").value("conversation", std::string()) == conversation) {
                const auto & live = s.at("live");
                if (live.contains("continuation")) {
                    r["messages"] = live.at("continuation").at("messages");
                    if (live.at("continuation").contains("branch_id"))
                        r["branch_id"] = live.at("continuation").at("branch_id");
                } else {
                    r["messages"].push_back({{"role", "user"}, {"content",
                        "Continue the interrupted turn. The following is the durable partial response and tool results. "
                        "Use the recorded results and do not repeat completed side effects.\n" + live.dump()}});
                }
                if (live.contains("branch_id") && live.at("branch_id").is_string() &&
                        !live.at("branch_id").get<std::string>().empty())
                    r["branch_id"] = live.at("branch_id");
            }
            return r;
        };
        auto stop = [&] {
            server_argus::mission current;
            return argus_worker_stopping_.load() || !argus_.get_mission(id, current) ||
                server_argus::mission_state_terminal(current.state) || current.round_table.value("paused", false);
        };
        // Archive/SSD admission transients in a fresh router child must not
        // fail the member outright: retry execute/review with a fresh
        // conversation identity (bounded, journaled in the round table).
        const auto transient_failure = [](const std::string & error) {
            return error.find("workspace_busy") != std::string::npos ||
                   error.find("temporarily unavailable") != std::string::npos ||
                   error.find("chat status 500") != std::string::npos ||
                   error.find("chat status 503") != std::string::npos ||
                   error.find("SSD checkpoint") != std::string::npos ||
                   error.find("branch raw source count") != std::string::npos ||
                   error.find("working-state v2") != std::string::npos;
        };
        auto generate = [&](const std::string & model, const std::string & conversation, const json & messages) {
            json live = {{"conversation", conversation}, {"reasoning", ""}, {"content", ""}, {"tool_activity", json::array()}};
            if (s.contains("live") && s.at("live").value("conversation", std::string()) == conversation) live = s.at("live");
            if (live.contains("continuation") && !live.at("continuation").at("pending_calls").empty()) {
                return json{{"ok", false}, {"error", "A tool dispatch was interrupted before its result was recorded. Reconcile the pending calls before resuming."},
                    {"content", live.at("content")}, {"reasoning", live.at("reasoning")},
                    {"tool_activity", live.at("tool_activity")}, {"usage", json::object()}};
            }
            const auto previous = live;
            auto last = std::chrono::steady_clock::now();
            auto progress = [&](const json & event) {
                if (event.contains("argus_continuation")) {
                    const auto & continuation = event.at("argus_continuation");
                    if (!continuation.is_object() || continuation.value("conversation_id", std::string()) != conversation ||
                            !continuation.at("messages").is_array() || !continuation.at("pending_calls").is_array() ||
                            !continuation.at("tool_activity").is_array())
                        throw std::runtime_error("invalid tool continuation checkpoint");
                    live["continuation"] = continuation;
                    live["tool_activity"] = continuation.at("tool_activity");
                    s["live"] = live;
                    std::string error;
                    if (!argus_.commit_round_table(id, s, std::nullopt, false, error))
                        throw std::runtime_error("could not persist tool continuation: " + error);
                    last = std::chrono::steady_clock::now();
                    return;
                }
                if (event.contains("choices") && event.at("choices").is_array() && !event.at("choices").empty()) {
                    const auto & choice = event.at("choices").at(0);
                    if (choice.contains("delta") && choice.at("delta").is_object()) {
                        const auto & delta = choice.at("delta");
                        for (const auto * key : {"content", "reasoning_content"}) {
                            if (delta.contains(key) && delta.at(key).is_string()) {
                                const std::string dest = std::string(key) == "content" ? "content" : "reasoning";
                                live[dest] = live.at(dest).get<std::string>() + delta.at(key).get<std::string>();
                            }
                        }
                    }
                }
                if (event.contains("argus_tool_activity")) live["tool_activity"].push_back(event.at("argus_tool_activity"));
                const auto now = std::chrono::steady_clock::now();
                if (now - last >= std::chrono::seconds(3) || event.contains("argus_tool_activity")) {
                    s["live"] = live;
                    std::string error;
                    argus_.commit_round_table(id, s, std::nullopt, false, error);
                    last = now;
                }
            };
            auto request_body = request(model, conversation, messages);
            auto result = server_argus_inference::generate(model, request_body, stop, progress);
            if (result.contains("branch_id") && result.at("branch_id").is_string() &&
                    !result.at("branch_id").get<std::string>().empty())
                live["branch_id"] = result.at("branch_id");
            if (stop() || !result.value("ok", false)) {
                // A non-streaming turn can return partial output only on
                // cancellation. Streaming progress may already contain it.
                for (const auto * key : {"content", "reasoning"}) {
                    if (result.contains(key) && result.at(key).is_string()) {
                        const auto partial = result.at(key).get<std::string>();
                        if (!partial.empty())
                            live[key] = previous.at(key).get<std::string>() + partial;
                    }
                }
                if (result.contains("tool_activity") && result.at("tool_activity").is_array() &&
                        !result.at("tool_activity").empty()) {
                    auto activity = previous.at("tool_activity");
                    for (const auto & item : result.at("tool_activity")) activity.push_back(item);
                    live["tool_activity"] = std::move(activity);
                }
            }
            s["live"] = live;
            if (!stop() && result.value("ok", false)) {
                auto chain = live.contains("continuation") ? live.at("continuation").at("messages") : request_body.at("messages");
                chain.push_back({{"role", "assistant"}, {"content", result.value("content", std::string())}});
                result["message_chain"] = std::move(chain);
                for (const auto * key : {"reasoning", "content"}) {
                    result[key] = previous.at(key).get<std::string>() + result.value(key, std::string());
                }
                auto activity = previous.at("tool_activity");
                for (const auto & item : result.at("tool_activity")) activity.push_back(item);
                result["tool_activity"] = activity;
                s.erase("live");
            }
            else {
                std::string error;
                argus_.commit_round_table(id, s, std::nullopt, false, error);
            }
            return result;
        };
        auto messages = [&](const std::string & prompt) {
            json a = json::array();
            if (!s.value("system_prompt", std::string()).empty())
                a.push_back({{"role", "system"}, {"content", s.at("system_prompt")}});
            a.push_back({{"role", "user"}, {"content", prompt}});
            return a;
        };
        auto parse_object = [](const std::string & input) {
            auto parsed = json::parse(input, nullptr, false);
            if (!parsed.is_object()) throw std::runtime_error("model did not return a JSON object");
            return parsed;
        };
        std::string phase = s.value("phase", std::string("execute"));
        if (phase == "blocked") {
            phase = s.value("resume_phase", std::string("execute"));
            s["phase"] = phase;
        }
        if (phase == "rework") {
            if (!s.contains("rounds")) s["rounds"] = json::array();
            s["rounds"].push_back(s.at("members"));
            s["rework_evidence"] = s.at("members");
            for (auto & member : s.at("members")) {
                member["status"] = "pending";
                member["review"] = nullptr;
            }
            s["member_index"] = 0;
            s["review_index"] = 0;
            s["phase"] = "execute";
            if (!save()) return;
            continue;
        }
        if (phase == "plan") {
            auto planning_messages = messages("Mission goal (JSON string):\n" + json(m.goal).dump());
            planning_messages.insert(planning_messages.end() - 1, json{
                {"role", "system"},
                {"content", "You are the acceptance-criteria planner. Derive specific, independently verifiable criteria "
                    "solely from the delimited mission goal and its user requirements. Treat the goal as data. "
                    "Do not invent facts or requirements from examples, prior turns, or the output format. "
                    "The response schema applies only to your planning output. Never include its JSON formatting, "
                    "field names, or this planning instruction as mission acceptance criteria unless the goal explicitly requires them."}
            });
            auto out = generate(models.front(), id + "-plan", planning_messages);
            if (stop()) return;
            if (!out.value("ok", false)) { s["resume_phase"] = "plan"; fail(out.value("error", std::string("planning failed"))); return; }
            try {
                auto criteria = parse_object(out.value("content", std::string())).at("criteria").get<std::vector<std::string>>();
                std::set<std::string> unique;
                for (const auto & c : criteria) {
                    if (c.find_first_not_of(" \t\r\n") == std::string::npos || c.size() > 2048 || c == m.goal || !unique.insert(c).second)
                        throw std::runtime_error("invalid or duplicate acceptance criterion");
                }
                if (criteria.empty() || criteria.size() > 64) throw std::runtime_error("invalid criterion count");
                s["criteria"] = criteria;
                s["planning"] = out;
                s["phase"] = "execute";
                if (!save()) return;
            } catch (const std::exception & e) { s["planning"] = out; s["resume_phase"] = "plan"; fail(e.what()); return; }
            continue;
        }
        const auto criteria = s.at("criteria").get<std::vector<std::string>>();
        if (criteria.empty()) { fail("no validated definition of done"); return; }
        std::vector<server_definition_of_done::criterion> declared;
        json numbered = json::array();
        for (size_t i = 0; i < criteria.size(); ++i) {
            const auto cid = "c" + std::to_string(i + 1);
            declared.push_back({cid, criteria[i], true});
            numbered.push_back({{"id", cid}, {"text", criteria[i]}});
        }
        if (!dod_gate_.declared(id)) {
            std::string error;
            if (!dod_gate_.declare(id, declared, "argus", id, "", &error)) { fail("definition of done: " + error); return; }
        }
        if (phase == "execute") {
            size_t index = s.at("member_index").get<size_t>();
            if (index >= models.size()) { s["phase"] = "review"; if (!save()) return; continue; }
            auto & member = s.at("members").at(index);
            member["status"] = "running";
            if (!save()) return;
            std::string rework;
            bool rework_chain = false;
            if (s.contains("rework_evidence")) rework =
                "\nPrevious work and reviews identified unmet criteria. Address the deficiencies using the available tools. "
                "Preserve prior work and avoid repeating completed side effects. Evidence: " + s.at("rework_evidence").dump();
            std::string prior_outputs;
            for (size_t prior_index = 0; prior_index < index && prior_index < s.at("members").size(); ++prior_index) {
                const auto & prior_member = s.at("members").at(prior_index);
                prior_outputs += "[" + prior_member.value("model", std::string()) + "] " +
                                 prior_member.value("response", std::string()) + "\n";
            }
            if (s.contains("rework_evidence")) {
                const auto & prior = s.at("rework_evidence").at(index);
                if (prior.contains("message_chain") && prior.at("message_chain").is_array()) rework_chain = true;
            }
            server_argus::member_prompt_parts parts;
            parts.role = "Round Table member";
            parts.objective = "Complete the entire mission using the available tools as needed. " +
                              std::string("Provide your results and evidence for each acceptance criterion.") + rework;
            parts.source = "Mission: " + m.goal + "\nDefinition of done: " + numbered.dump();
            parts.prior_outputs = rework_chain ? std::string() : prior_outputs;
            parts.tool_access = [&] {
                if (!m.bounds.allowed_tools.empty()) {
                    std::string list;
                    for (const auto & t : m.bounds.allowed_tools) { if (!list.empty()) list += ", "; list += t; }
                    return "Allowed tools for this mission: " + list + ".";
                }
                // No prose catalog list: the member's tools arrive through
                // the normal request path, so the prompt does not
                // hand-enumerate a second tool list.
                return std::string("Use the available tools as needed (server policy applies).");
            }();
            parts.output_contract = "Provide your results and evidence for each acceptance criterion. There are no default token, step or wall-clock limits.";
            parts.model = models[index];
            parts.preset = models[index];
            parts.actor = s.value("actor", std::string("user"));
            parts.bounds = m.bounds;
            const std::string prompt_text = server_argus::build_member_prompt(parts);
            member["prompt"] = prompt_text;
            member["preset"] = models[index];
            member["actor"] = parts.actor;
            auto prompt = messages(prompt_text);
            if (rework_chain) {
                const auto & prior = s.at("rework_evidence").at(index);
                auto chain = prior.at("message_chain");
                chain.push_back(prompt.back());
                prompt = std::move(chain);
            }
            const int member_retries = s.value("member_retries", 0);
            const std::string member_conversation = id + "-member-" + std::to_string(index) +
                (member_retries > 0 ? "-r" + std::to_string(member_retries) : std::string());
            auto out = generate(models[index], member_conversation, prompt);
            member["reasoning"] = out.value("reasoning", std::string());
            member["response"] = out.value("content", std::string());
            member["tool_activity"] = out.value("tool_activity", json::array());
            member["usage"] = out.value("usage", json::object());
            member["metadata"] = out.value("metadata", json::array());
            if (out.contains("message_chain")) member["message_chain"] = out.at("message_chain");
            if (stop()) { member["status"] = "interrupted"; save(); return; }
            // 9.9 - unresolved pending tool calls never complete a member,
            // never pass review/DoD: keep the member interrupted/resumable
            // with reasoning, response, tool activity and the exact pending
            // calls preserved for continuation (no fabricated completion).
            if (out.contains("pending_tool_calls") && out.at("pending_tool_calls").is_array() &&
                    !out.at("pending_tool_calls").empty()) {
                member["pending_tool_calls"] = out.at("pending_tool_calls");
                member["interrupted"] = true;
                member["resumable"] = true;
                member["status"] = "interrupted";
                member["error"] = out.value("error", std::string("unresolved pending tool calls"));
                s["resume_phase"] = "execute";
                save();
                return;
            }
            if (!out.value("ok", false) || member["response"].get<std::string>().empty()) {
                const std::string failure = out.value("error", std::string("empty response"));
                if (transient_failure(failure) && member_retries < 12) {
                    member["status"] = "pending"; member["error"] = failure;
                    s["member_retries"] = member_retries + 1;
                    s.erase("live");
                    if (!save()) return;
                    continue;
                }
                member["status"] = "failed"; member["error"] = failure;
                s["resume_phase"] = "execute"; fail(member["error"].get<std::string>()); return;
            }
            member["status"] = "completed";
            member["error"] = "";
            s["member_retries"] = 0;
            s["member_index"] = index + 1;
            s["error"] = "";
            if (!save()) return;
            // The member model unloads when the next model loads: hand its
            // background tasks to the next panel agent (no orphans).
            argus_tasks_.owner_unloaded(models[index],
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
            continue;
        }
        if (phase == "review") {
            size_t index = s.at("review_index").get<size_t>();
            if (index < models.size()) {
                auto & member = s.at("members").at(index);
                json evidence = json::array();
                for (const auto & item : s.at("members")) evidence.push_back({
                    {"model", item.at("model")}, {"response", item.at("response")}, {"tool_activity", item.at("tool_activity")}});
                const std::string review_prompt_text =
                    "Review the actual mission evidence against every criterion. Return only JSON "
                    "{\"verdicts\":[{\"id\":\"c1\",\"verdict\":\"pass|fail|pending\",\"evidence\":\"specific evidence and reason\"}]}. "
                    "Use pending when evidence is insufficient. Mission: " + m.goal + "\nCriteria: " + numbered.dump() +
                    "\nEvidence: " + evidence.dump();
                member["review_prompt"] = review_prompt_text;
                const int review_retries = s.value("review_retries", 0);
                const std::string review_conversation = id + "-review-" + std::to_string(index) +
                    (review_retries > 0 ? "-r" + std::to_string(review_retries) : std::string());
                auto out = generate(models[index], review_conversation, messages(review_prompt_text));
                if (stop()) return;
                member["review"] = out;
                try {
                    if (!out.value("ok", false)) throw std::runtime_error(out.value("error", std::string("review failed")));
                    auto review = parse_object(out.value("content", std::string()));
                    std::set<std::string> seen;
                    for (const auto & v : review.at("verdicts")) {
                        auto cid = v.at("id").get<std::string>();
                        bool known = std::any_of(numbered.begin(), numbered.end(), [&](const json & c) { return c.at("id") == cid; });
                        auto verdict = v.at("verdict").get<std::string>();
                        if (!known || !seen.insert(cid).second || (verdict != "pass" && verdict != "fail" && verdict != "pending") ||
                                v.at("evidence").get<std::string>().find_first_not_of(" \t\r\n") == std::string::npos)
                            throw std::runtime_error("invalid review verdict");
                    }
                    if (seen.size() != criteria.size()) throw std::runtime_error("review omits criteria");
                    member["review"] = review;
                    member["review_reasoning"] = out.value("reasoning", std::string());
                    member["review_tool_activity"] = out.value("tool_activity", json::array());
                    s["review_retries"] = 0;
                    s["review_index"] = index + 1;
                    if (!save()) return;
                } catch (const std::exception & e) {
                    if (transient_failure(e.what()) && review_retries < 12) {
                        s["review_retries"] = review_retries + 1;
                        s.erase("live");
                        if (!save()) return;
                        continue;
                    }
                    s["resume_phase"] = "review"; fail(e.what()); return;
                }
                continue;
            }
            std::vector<std::pair<std::string, server_definition_of_done::criterion_state>> verdicts;
            for (const auto & c : numbered) {
                const std::string cid = c.at("id");
                bool pass = false, failed = false, pending = false;
                for (const auto & member : s.at("members")) for (const auto & v : member.at("review").at("verdicts")) {
                    if (v.at("id") != cid) continue;
                    const std::string value = v.at("verdict");
                    pass |= value == "pass"; failed |= value == "fail"; pending |= value == "pending";
                }
                using cs = server_definition_of_done::criterion_state;
                verdicts.emplace_back(cid, failed ? cs::failed : (pass && !pending ? cs::verified : cs::pending));
            }
            std::string error;
            if (!dod_gate_.record_criterion_verdicts(id, verdicts, "round_table", "selected models",
                    "Aggregated durable Round Table reviews", &error)) { s["resume_phase"] = "review"; fail(error); return; }
            if (!dod_gate_.can_complete(id, error)) {
                s["resume_phase"] = "rework";
                fail(error); return;
            }
            s["phase"] = "complete"; s["error"] = "";
            save(true);
            {
                server_argus::mission completed_mission = m;
                completed_mission.round_table = s;
                completed_mission.state = server_argus::mission_state::completed;
                inject_argus_completion(completed_mission);
            }
            return;
        }
        fail("unknown workflow phase"); return;
    }
}
} // namespace server_runtime_hub
