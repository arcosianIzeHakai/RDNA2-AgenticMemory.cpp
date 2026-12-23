#include "server-queue.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static unsigned checks = 0;
#define CHECK(value) do { ++checks; if (!(value)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #value); \
    throw std::runtime_error("response reader check failed"); \
} } while (0)

struct fixture_result : server_task_result {
    std::string label;
    bool terminal = false;
    bool failed = false;

    bool is_stop() override { return terminal; }
    bool is_error() override { return failed; }
    json to_json() override { return {{"label", label}}; }
};

struct throwing_fixture_result : server_task_result {
    std::string raw;
    bool * destroyed = nullptr;
    ~throwing_fixture_result() override { if (destroyed) *destroyed = true; }
    bool is_stop() override { return false; }
    json to_json() override { return {{"raw", raw}}; }
    void update(task_result_state &) override { throw std::runtime_error("synthetic parser failure"); }
};

static std::unique_ptr<fixture_result> make_result(int id, size_t index,
        const char * label, bool terminal = false, bool failed = false) {
    auto result = std::make_unique<fixture_result>();
    result->id = id;
    result->index = index;
    result->label = label;
    result->terminal = terminal;
    result->failed = failed;
    return result;
}

static void post_one(server_response_reader & reader, int id) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = id;
    reader.post_task(std::move(task));
}

int main() {
    ggml_time_init();
    try {
        {
            // Non-terminal events reach the observer in queue order, and the
            // terminal result remains the aggregate result for that task.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            post_one(reader, 10);
            results.send(make_result(10, 0, "partial-1"));
            results.send(make_result(10, 0, "partial-2"));
            results.send(make_result(10, 0, "final", true));
            std::vector<std::string> observed;
            const auto batch = reader.wait_for_all([] { return false; }, [&](const server_task_result & value) {
                observed.push_back(dynamic_cast<const fixture_result &>(value).label);
            });
            CHECK(!batch.is_terminated);
            CHECK(!batch.error);
            CHECK(batch.results.size() == 1);
            CHECK(batch.results[0] && batch.results[0]->is_stop());
            CHECK((observed == std::vector<std::string>{"partial-1", "partial-2"}));
            CHECK(batch.results[0]->to_json().at("label") == "final");
        }

        {
            // Stop is checked between continuously available partial events;
            // capture completed before Stop remains available to the caller.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            post_one(reader, 20);
            results.send(make_result(20, 0, "captured"));
            results.send(make_result(20, 0, "must-not-starve-stop"));
            bool stop = false;
            std::vector<std::string> captured;
            const auto batch = reader.wait_for_all([&] { return stop; }, [&](const server_task_result & value) {
                captured.push_back(dynamic_cast<const fixture_result &>(value).label);
                stop = true;
            });
            CHECK(batch.is_terminated);
            CHECK(batch.results[0] == nullptr);
            CHECK((captured == std::vector<std::string>{"captured"}));
        }

        {
            // Multi-choice aggregation remains indexed by choice, regardless
            // of partials and terminal results arriving out of order.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            std::vector<server_task> batch_tasks;
            for (int id : {30, 31}) {
                server_task task(SERVER_TASK_TYPE_COMPLETION);
                task.id = id;
                batch_tasks.push_back(std::move(task));
            }
            reader.post_tasks(std::move(batch_tasks));
            results.send(make_result(30, 0, "choice-0-partial"));
            results.send(make_result(31, 1, "choice-1-final", true));
            results.send(make_result(30, 0, "choice-0-final", true));
            std::vector<std::string> observed;
            const auto batch = reader.wait_for_all([] { return false; }, [&](const server_task_result & value) {
                observed.push_back(dynamic_cast<const fixture_result &>(value).label);
            });
            CHECK(!batch.is_terminated && !batch.error);
            CHECK(batch.results.size() == 2);
            CHECK(batch.results[0]->to_json().at("label") == "choice-0-final");
            CHECK(batch.results[1]->to_json().at("label") == "choice-1-final");
            CHECK((observed == std::vector<std::string>{"choice-0-partial"}));
        }

        {
            // A terminal error after observed output is returned as an error;
            // the caller retains the already captured partial event.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            post_one(reader, 40);
            results.send(make_result(40, 0, "before-error"));
            results.send(make_result(40, 0, "synthetic-error", false, true));
            std::vector<std::string> captured;
            const auto batch = reader.wait_for_all([] { return false; }, [&](const server_task_result & value) {
                captured.push_back(dynamic_cast<const fixture_result &>(value).label);
            });
            CHECK(batch.error && batch.error->is_error());
            CHECK((captured == std::vector<std::string>{"before-error"}));
        }

        {
            // Observer failure propagates; it cannot be mistaken for a normal
            // terminal result after partially capturing the output.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            post_one(reader, 50);
            results.send(make_result(50, 0, "durability-failure"));
            std::vector<std::string> captured;
            bool propagated = false;
            try {
                (void) reader.wait_for_all([] { return false; }, [&](const server_task_result & value) {
                    captured.push_back(dynamic_cast<const fixture_result &>(value).label);
                    throw std::runtime_error("synthetic capture failure");
                });
            } catch (const std::runtime_error & error) {
                propagated = std::string(error.what()) == "synthetic capture failure";
            }
            CHECK(propagated);
            CHECK((captured == std::vector<std::string>{"durability-failure"}));
        }

        {
            // A failing parser exposes the still-live raw result exactly once,
            // before cancellation and destruction; the original parse error
            // then propagates and the reader cannot continue successfully.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            post_one(reader, 55);
            bool destroyed = false;
            auto raw = std::make_unique<throwing_fixture_result>();
            raw->id = 55; raw->index = 0; raw->raw = std::string("raw partial \0 bytes", 19); raw->destroyed = &destroyed;
            results.send(std::move(raw));
            unsigned callbacks = 0;
            bool propagated = false;
            try {
                (void) reader.wait_for_all([] { return false; }, {}, [&](const server_task_result & item, std::exception_ptr error) {
                    ++callbacks;
                    CHECK(!destroyed && !reader.cancelled);
                    const auto & failing = dynamic_cast<const throwing_fixture_result &>(item);
                    CHECK(failing.raw == std::string("raw partial \0 bytes", 19));
                    bool original_seen = false;
                    try { std::rethrow_exception(error); }
                    catch (const std::runtime_error & cause) { original_seen = std::string(cause.what()) == "synthetic parser failure"; }
                    CHECK(original_seen);
                });
            } catch (const std::runtime_error & error) {
                propagated = std::string(error.what()) == "synthetic parser failure";
            }
            CHECK(propagated && callbacks == 1);
            CHECK(destroyed && reader.cancelled);
        }

        {
            // If the raw-result durability callback fails too, the surfaced
            // typed error retains both original exception causes.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            post_one(reader, 56);
            auto raw = std::make_unique<throwing_fixture_result>();
            raw->id = 56; raw->index = 0; raw->raw = "must-not-be-lost";
            results.send(std::move(raw));
            unsigned callbacks = 0;
            bool both_causes = false;
            try {
                (void) reader.next([] { return false; }, [&](const server_task_result & item, std::exception_ptr original) {
                    ++callbacks;
                    CHECK(dynamic_cast<const throwing_fixture_result &>(item).raw == "must-not-be-lost");
                    CHECK(bool(original));
                    throw std::runtime_error("synthetic archive failure");
                });
            } catch (const server_response_parse_failure & error) {
                bool parse_ok = false, callback_ok = false;
                try { std::rethrow_exception(error.parse_error()); }
                catch (const std::runtime_error & cause) { parse_ok = std::string(cause.what()) == "synthetic parser failure"; }
                try { std::rethrow_exception(error.callback_error()); }
                catch (const std::runtime_error & cause) { callback_ok = std::string(cause.what()) == "synthetic archive failure"; }
                both_causes = parse_ok && callback_ok;
            }
            CHECK(both_causes && callbacks == 1 && reader.cancelled);
        }

        {
            // A completed choice remains in the aggregate when Stop arrives
            // while another choice is still streaming.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            std::vector<server_task> batch_tasks;
            for (int id : {57, 58}) {
                server_task task(SERVER_TASK_TYPE_COMPLETION);
                task.id = id;
                batch_tasks.push_back(std::move(task));
            }
            reader.post_tasks(std::move(batch_tasks));
            results.send(make_result(58, 1, "completed-choice", true));
            results.send(make_result(57, 0, "streaming-choice"));
            bool stop = false;
            const auto batch = reader.wait_for_all([&] { return stop; }, [&](const server_task_result &) { stop = true; });
            CHECK(batch.is_terminated);
            CHECK(batch.results.size() == 2 && batch.results[0] == nullptr);
            CHECK(batch.results[1] && batch.results[1]->to_json().at("label") == "completed-choice");
        }

        {
            // Existing aggregate callers must reject unexpected partials
            // cleanly rather than placing one in the final-result slot.
            server_queue tasks;
            server_response results;
            server_response_reader reader(tasks, results, 0);
            post_one(reader, 60);
            results.send(make_result(60, 0, "unexpected-partial"));
            const auto batch = reader.wait_for_all([] { return false; });
            CHECK(batch.error && batch.error->is_error());
            CHECK(batch.error->to_json().dump().find("non-terminal") != std::string::npos);
        }

        for (auto protocol : {TASK_RESPONSE_TYPE_OAI_CHAT,TASK_RESPONSE_TYPE_OAI_RESP,TASK_RESPONSE_TYPE_ANTHROPIC}) {
            // The actual native parser sees each byte once; final raw content
            // and requested token metadata remain available in nonstream mode.
            server_queue tasks;server_response results;
            server_response_reader reader(tasks,results,0);
            post_one(reader,70);
            auto partial=std::make_unique<server_task_result_cmpl_partial>();
            partial->id=70;partial->content=common_chat_input("Exact ");
            results.send(std::move(partial));
            auto final=std::make_unique<server_task_result_cmpl_final>();
            final->id=70;final->content=common_chat_input("Exact answer");
            final->previously_delivered_bytes=6;
            final->tokens={11,12};final->res_type=protocol;final->stream=false;
            final->stop=STOP_TYPE_EOS;
            results.send(std::move(final));
            unsigned observed=0;
            auto batch=reader.wait_for_all([]{return false;},[&](const server_task_result & item){
                const auto & part=dynamic_cast<const server_task_result_cmpl_partial &>(item);
                CHECK(part.is_updated);CHECK(part.content.text=="Exact ");++observed;
            });
            CHECK(observed==1 && !batch.error && !batch.is_terminated);
            auto & completed=dynamic_cast<server_task_result_cmpl_final &>(*batch.results[0]);
            CHECK(completed.oaicompat_msg.content=="Exact answer");
            CHECK(completed.content.text=="Exact answer");
            CHECK(completed.tokens==llama_tokens({11,12}));
            CHECK(!completed.stream && !completed.generation_params.stream);
            const auto wire=completed.to_json();
            if(protocol==TASK_RESPONSE_TYPE_OAI_CHAT)CHECK(wire.at("choices")[0].at("message").at("content")=="Exact answer");
            if(protocol==TASK_RESPONSE_TYPE_OAI_RESP)CHECK(wire.at("output")[0].at("content")[0].at("text")=="Exact answer");
            if(protocol==TASK_RESPONSE_TYPE_ANTHROPIC)CHECK(wire.at("content")[0].at("text")=="Exact answer");
        }
        std::printf("response reader partial observation: %u model-free checks passed\n", checks);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
