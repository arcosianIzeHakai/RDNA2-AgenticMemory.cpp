#pragma once

#include "server-task.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unordered_set>

class server_response_parse_failure : public std::runtime_error {
    std::exception_ptr parse_error_;
    std::exception_ptr callback_error_;
public:
    server_response_parse_failure(std::exception_ptr parse_error, std::exception_ptr callback_error);
    const std::exception_ptr & parse_error() const noexcept { return parse_error_; }
    const std::exception_ptr & callback_error() const noexcept { return callback_error_; }
};

using server_response_parse_failure_callback =
        std::function<void(const server_task_result &, std::exception_ptr)>;

// struct for managing server tasks
// in most cases, use server_response_reader to post new tasks and retrieve results
struct server_queue {
private:
    int id = 0;
    bool running  = true; // set to false by terminate(), also before start_loop()
    bool sleeping = false;
    bool req_stop_sleeping = false;
    // An external GPU worker may borrow VRAM only after the model-thread
    // durability barrier and unload have completed. New model admissions wait
    // here; health/status and CPU workers remain available.
    bool external_park_requested = false;
    bool external_park_ready = false;
    bool external_was_sleeping = false;
    std::string external_park_error;
    std::string wake_error;
    bool idle_work_wakeup = false;
    int64_t idle_retry_deadline_ms = 0;
    int64_t time_last_task = 0;
    int n_inflight = 0; // requests that keep the server awake, see wait_until_no_sleep()
    size_t n_awake_leases = 0; // keep the worker awake while allowing quiescent idle work
    // A cancellation epoch stays alive when a CPU-only idle job retains its
    // predicate past the callback. Foreground admission permanently cancels
    // the old epoch, even if the foreground request completes quickly.
    std::shared_ptr<std::atomic<bool>> idle_stop = std::make_shared<std::atomic<bool>>(false);

    // queues
    std::deque<server_task> queue_tasks;
    std::deque<server_task> queue_tasks_deferred;
    // tasks declined while yielding, put back in queue_tasks once the yield is done
    // note: kept as a member so that cleanup_pending_task() can also reach them
    std::deque<server_task> queue_tasks_unhandled;

    std::mutex mutex_tasks;
    std::condition_variable condition_tasks;

    // used by yield_to_queue, all fields are guarded by mutex_tasks
    struct worker_t {
        std::thread             thread;
        std::condition_variable cv;        // the worker sleeps on this until a yield starts
        std::exception_ptr      exception; // exception thrown while processing tasks, if any
        bool stop     = false;
        bool busy     = false; // set by yield_to_queue(), cleared by the worker once it is done processing tasks
        bool yielding = false; // work() is still running on the start_loop() thread
    };
    worker_t worker;

    // callback functions
    std::function<bool(server_task &&, bool)> callback_new_task;
    std::function<void(void)>                 callback_update_slots;
    std::function<bool(const std::function<bool()> &)> callback_idle_work;
    std::function<int64_t(const std::function<bool()> &)> callback_sleeping_cpu_work;
    std::function<bool()> callback_before_sleep;
    std::function<void()> callback_before_stop;
    std::vector<std::function<void(bool)>>    callback_sleeping_state;
    int64_t idle_maintenance_deadline_ms = 0;

public:
    ~server_queue() { idle_stop->store(true); worker_stop(); }

    // Add a new task to the end of the queue
    int post(server_task && task, bool front = false);

    // multi-task version of post()
    int post(std::vector<server_task> && tasks, bool front = false);

    // Add a new task, but defer until one slot is available
    void defer(server_task && task);

    // Get the next id for creating a new task
    int get_new_id();

    // Call when the state of one slot is changed, it will move one task from deferred to main queue
    // prioritize tasks that use the specified slot (otherwise, pop the first deferred task)
    void pop_deferred_task(int id_slot);

    // if sleeping, request exiting sleep state and wait until it is done
    // returns immediately if not sleeping
    // the server then stays awake until the caller calls release_inflight()
    void wait_until_no_sleep();
    // Keep the worker awake independently of active request leases. This wakes
    // an already sleeping worker, but does not make idle work ineligible.
    // Pair every successful acquire with release_awake_lease().
    bool acquire_awake_lease();
    void release_awake_lease();
    // Hold an awake worker without waking/reloading a sleeping model. Used by
    // native unload flush RPCs, which must never load a model merely to exit.
    bool try_hold_awake();

    bool park_for_external_worker(int64_t timeout_ms, bool & was_sleeping, std::string & error);
    bool resume_after_external_worker(int64_t timeout_ms, std::string & error);
    void report_external_park_failure(const std::string & reason);
    bool external_worker_requested() {
        std::lock_guard<std::mutex> lock(mutex_tasks);
        return external_park_requested;
    }

    // let the server sleep again once the caller no longer uses the server state
    void release_inflight();

    bool is_sleeping() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return sleeping;
    }

    // end the start_loop routine
    void terminate();

    /**
     * Main loop consists of these steps:
     * - Wait until a new task arrives
     * - Process the task (i.e. maybe copy data into slot)
     * - Check if multitask is finished
     * - Update all slots
     *
     * Sleeping procedure (disabled if idle_sleep_ms < 0):
     * - If there is no task after idle_sleep_ms, enter sleeping state
     *   note: metrics tasks are processed as usual, but do not reset the idle timer
     * - Call callback_sleeping_state(true)
     * - Wait until req_stop_sleeping is set to true
     * - Call callback_sleeping_state(false)
     * - Exit sleeping state
     */
    void start_loop(int64_t idle_sleep_ms = -1);

    // while waiting for work() to finish, run process_new_tasks on the worker thread
    // returns once work() is done (may throw exceptions)
    // must be called from start_loop() thread (ideally inside callback_update_slots)
    // use case: return metrics while encode/decode is running
    // ref: https://github.com/ggml-org/llama.cpp/pull/27041
    //
    // tasks declined by callback_new_task are put back in the queue once this returns
    void yield_to_queue(std::function<void()> && work);

    // Invoke one bounded idle-work step from the model thread. The caller must
    // call this only after confirming all slots/KV are quiescent. The queue
    // additionally gates on no queued/deferred requests, no in-flight request
    // setup, no yielding worker, and no termination. The callback receives a
    // cooperative stop predicate that stays true after new work arrives.
    // Its value may safely be copied into a background CPU job.
    bool run_idle_work_if_quiescent();

    // Wake start_loop after idle work is enqueued from another thread. The
    // queue will still run it only through the model-thread quiescent hook.
    void request_idle_work_wakeup();
    // Backoff for a retained mandatory save; no busy retry thread is created.
    void request_idle_work_retry(int64_t delay_ms);
    // Optional periodic work wakes an awake queue at a monotonic deadline.
    // An explicit sleep policy can still suspend the worker. Zero clears it.
    void schedule_idle_maintenance(int64_t deadline_ms);

    // for metrics
    size_t queue_tasks_deferred_size() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return queue_tasks_deferred.size();
    }

    // 1209 - all requests waiting for a slot (main + deferred + unhandled).
    size_t pending_tasks_size() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return queue_tasks.size() + queue_tasks_deferred.size() + queue_tasks_unhandled.size();
    }

    //
    // Functions below are not thread-safe, must only be used before start_loop() is called
    //

    // Register function to process a new task
    // the second argument tells whether the queue is currently yielding (see yield_to_queue)
    // only then may the callback return false to decline the task, and it must leave it
    // untouched, so that it can be put back in the queue later
    // note: while yielding, the callback runs on worker thread, not main thread
    void on_new_task(std::function<bool(server_task &&, bool)> callback) {
        callback_new_task = std::move(callback);
    }

    // Register the function to be called when all slots data is ready to be processed
    void on_update_slots(std::function<void(void)> callback) {
        callback_update_slots = std::move(callback);
    }

    // Register a bounded step callback. It runs only when the caller invokes
    // run_idle_work_if_quiescent() on the model thread. Return true while more
    // idle work remains; the queue schedules another idle pass unless real
    // work arrived.
    void on_idle_work(std::function<bool(const std::function<bool()> &)> callback) {
        callback_idle_work = std::move(callback);
    }

    // Nonblocking CPU-only scheduling/collection after the sleep durability
    // barrier and model unload. Never access model, slots or KV here. Positive
    // return values rearm a private timer in milliseconds; zero disables it
    // until the next sleep entry. The retained stop epoch is foreground-safe.
    void on_sleeping_cpu_work(std::function<int64_t(const std::function<bool()> &)> callback) {
        callback_sleeping_cpu_work = std::move(callback);
    }

    // Model-thread durability barriers, outside mutex_tasks. A failed sleep
    // barrier retains live state and retries later; a stop barrier is one
    // bounded best-effort drain before the model-thread loop returns.
    void on_before_sleep(std::function<bool()> callback) {
        callback_before_sleep = std::move(callback);
    }
    void on_before_stop(std::function<void()> callback) {
        callback_before_stop = std::move(callback);
    }

    // Register callback for sleeping state change; multiple callbacks are allowed
    // for example: register order cb0, cb1, cb2
    // entering sleep: queue.sleeping = true --> cb0(true) --> cb1(true) --> cb2(true)
    // leaving sleep: cb2(false) --> cb1(false) --> cb0(false) --> queue.sleeping = false
    // note: caller will hold mutex_tasks while calling the callbacks
    void on_sleeping_state(std::function<void(bool)> callback) {
        callback_sleeping_state.push_back(std::move(callback));
    }

private:
    void cleanup_pending_task(int id_target);

    // process all pending tasks in the queue
    // returns true if the queue is terminated, false if there is no more task to process
    // while yielding, declined tasks are moved to queue_tasks_unhandled
    bool process_new_tasks(bool is_yielding);

    // for worker_t
    void worker_loop();
    void worker_stop();
};

// struct for managing server responses
// in most cases, use server_response_reader to retrieve results
struct server_response {
private:
    bool running = true;

    // for keeping track of all tasks waiting for the result
    std::unordered_set<int> waiting_task_ids;

    // the main result queue (using ptr for polymorphism)
    std::vector<server_task_result_ptr> queue_results;

    std::mutex mutex_results;
    std::condition_variable condition_results;

public:
    // add the id_task to the list of tasks waiting for response
    void add_waiting_task_id(int id_task);

    void add_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // when the request is finished, we can remove task associated with it
    void remove_waiting_task_id(int id_task);

    // remove multiple tasks from waiting list
    void remove_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // This function blocks the thread until there is a response for one of the id_tasks
    // after terminate(), return the pending results first, then an ERROR_TYPE_UNAVAILABLE error
    server_task_result_ptr recv(const std::unordered_set<int> & id_tasks);

    // same as recv(), but have timeout in seconds
    // if timeout is reached, nullptr is returned
    server_task_result_ptr recv_with_timeout(const std::unordered_set<int> & id_tasks, int timeout);

    // single-task version of recv()
    server_task_result_ptr recv(int id_task);

    // Send a new result to a waiting id_task
    void send(server_task_result_ptr && result);

    // broadcast a new result to all waiting tasks
    // (used by router mode)
    void broadcast(server_task_result_ptr && result);

    // wake up all readers, used when no more results will be sent
    void terminate();
};

// RAII wrapper to make working with server_queue and server_response easier
// it provides a generator-like API for server responses
// support pooling connection state and aggregating multiple results
struct server_response_reader {
    std::unordered_set<int> id_tasks;
    server_queue & queue_tasks;
    server_response & queue_results;
    size_t received_count = 0;
    bool cancelled = false;
    int polling_interval_seconds;

    // tracking generation state and partial tool calls
    // only used by streaming completions
    std::vector<task_result_state> states;

    // should_stop function will be called each polling_interval_seconds
    server_response_reader(server_queue & queue_tasks, server_response & queue_results, int polling_interval_seconds)
        : queue_tasks(queue_tasks), queue_results(queue_results), polling_interval_seconds(polling_interval_seconds) {}
    ~server_response_reader() {
        stop();
    }

    int get_new_id() {
        return queue_tasks.get_new_id();
    }

    // if front = true, the task will be posted to the front of the queue (high priority)
    void post_task(server_task && task, bool front = false);
    void post_tasks(std::vector<server_task> && tasks, const common_chat_session & session = {}, bool front = false);
    bool has_next() const;

    // return nullptr if should_stop() is true before receiving a result
    // note: if one error is received, it will stop further processing and return error result
    server_task_result_ptr next(const std::function<bool()> & should_stop,
            const server_response_parse_failure_callback & on_parse_failure = {});

    struct batch_response {
        bool is_terminated = false; // if true, indicates that processing was stopped before all results were received
        std::vector<server_task_result_ptr> results;
        server_task_result_ptr error; // nullptr if no error
    };
    // Aggregate terminal results. When supplied, observe each non-error,
    // non-terminal result as it arrives and continue collecting terminal
    // results. Without an observer, an unexpected partial result is an error.
    batch_response wait_for_all(const std::function<bool()> & should_stop,
            const std::function<void(const server_task_result &)> & observe_partial = {},
            const server_response_parse_failure_callback & on_parse_failure = {});

    void stop();
};
