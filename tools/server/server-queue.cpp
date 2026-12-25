#include "server-task.h"
#include "server-queue.h"

#include "log.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <thread>

#define QUE_INF(fmt, ...) LOG_INF("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_WRN(fmt, ...) LOG_WRN("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_ERR(fmt, ...) LOG_ERR("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define QUE_DBG(fmt, ...) LOG_DBG("que  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

#define RES_INF(fmt, ...) LOG_INF("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_WRN(fmt, ...) LOG_WRN("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_ERR(fmt, ...) LOG_ERR("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define RES_DBG(fmt, ...) LOG_DBG("res  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

server_response_parse_failure::server_response_parse_failure(std::exception_ptr parse_error,
        std::exception_ptr callback_error)
    : std::runtime_error([&] {
        auto describe = [](const std::exception_ptr & value) {
            try { if (value) std::rethrow_exception(value); }
            catch (const std::exception & e) { return std::string(e.what()); }
            catch (...) { return std::string("unknown exception"); }
            return std::string("missing exception");
        };
        return "response parsing failed: " + describe(parse_error) +
                "; raw-result archive callback failed: " + describe(callback_error);
      }()), parse_error_(std::move(parse_error)), callback_error_(std::move(callback_error)) {}

//
// server_queue
//

static bool task_resets_idle_timer(server_task_type type) {
    return type != SERVER_TASK_TYPE_METRICS;
}

int server_queue::post(server_task && task, bool front) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    idle_stop->store(true);
    GGML_ASSERT(task.id != -1);
    // if this is cancel task make sure to clean up pending tasks
    if (task.type == SERVER_TASK_TYPE_CANCEL) {
        cleanup_pending_task(task.id_target);
    }
    const int  task_id     = task.id;
    const bool reset_timer = task_resets_idle_timer(task.type);
    QUE_DBG("new task, id = %d, front = %d\n", task_id, front);
    if (front) {
        queue_tasks.push_front(std::move(task));
    } else {
        queue_tasks.push_back(std::move(task));
    }
    if (reset_timer) {
        time_last_task = ggml_time_ms();
    }
    condition_tasks.notify_one();
    return task_id;
}

int server_queue::post(std::vector<server_task> && tasks, bool front) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!tasks.empty()) idle_stop->store(true);
    bool reset_timer = false;
    for (auto & task : tasks) {
        if (task.id == -1) {
            task.id = id++;
        }
        // if this is cancel task make sure to clean up pending tasks
        if (task.type == SERVER_TASK_TYPE_CANCEL) {
            cleanup_pending_task(task.id_target);
        }
        reset_timer |= task_resets_idle_timer(task.type);
        QUE_DBG("new task, id = %d/%d, front = %d\n", task.id, (int) tasks.size(), front);
        if (front) {
            queue_tasks.push_front(std::move(task));
        } else {
            queue_tasks.push_back(std::move(task));
        }
    }
    if (reset_timer) {
        time_last_task = ggml_time_ms();
    }
    condition_tasks.notify_one();
    return 0;
}

void server_queue::defer(server_task && task) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    idle_stop->store(true);
    QUE_DBG("defer task, id = %d\n", task.id);
    queue_tasks_deferred.push_back(std::move(task));
    time_last_task = ggml_time_ms();
    condition_tasks.notify_one();
}

int server_queue::get_new_id() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    int new_id = id++;
    return new_id;
}

void server_queue::pop_deferred_task(int id_slot) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!queue_tasks_deferred.empty()) {
        // try to find a task that uses the specified slot
        bool found = false;
        for (auto it = queue_tasks_deferred.begin(); it != queue_tasks_deferred.end(); ++it) {
            if (it->id_slot == id_slot) {
                QUE_DBG("pop deferred task (use slot %d), id_task = %d\n", id_slot, it->id);
                queue_tasks.emplace_front(std::move(*it));
                queue_tasks_deferred.erase(it);
                found = true;
                break;
            }
        }
        // if not tasks found using the slot, just pop the first deferred task (default behavior)
        if (!found) {
            QUE_DBG("pop deferred task, id_task = %d\n", queue_tasks_deferred.front().id);
            queue_tasks.emplace_front(std::move(queue_tasks_deferred.front()));
            queue_tasks_deferred.pop_front();
        }
    }
    time_last_task = ggml_time_ms();
    condition_tasks.notify_one();
}

void server_queue::wait_until_no_sleep() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    condition_tasks.wait(lock, [&] { return !external_park_requested || !running; });
    if (!running) throw std::runtime_error("server stopped before model admission");
    idle_stop->store(true);
    // Admit before notifying the sleeping owner: it must not re-enter sleep
    // between announcing wake completion and this waiter regaining the lock.
    n_inflight++;
    if (sleeping) {
        if (!req_stop_sleeping) {
            wake_error.clear();
            QUE_DBG("%s", "requesting to stop sleeping\n");
            req_stop_sleeping = true;
            condition_tasks.notify_one(); // only main thread is waiting on this
        }
        QUE_DBG("%s", "waiting until no sleep\n");
        condition_tasks.wait(lock, [&]{
            return !sleeping || !running || !wake_error.empty();
        });
        if (!wake_error.empty()) {
            --n_inflight;
            throw std::runtime_error(wake_error);
        }
    }
}

bool server_queue::acquire_awake_lease() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    condition_tasks.wait(lock, [&] { return !external_park_requested || !running; });
    if (!running) return false;
    ++n_awake_leases;
    if (sleeping) {
        if (!req_stop_sleeping) {
            wake_error.clear();
            QUE_DBG("%s", "awake lease requesting to stop sleeping\n");
            req_stop_sleeping = true;
            condition_tasks.notify_one();
        }
        condition_tasks.wait(lock, [&] {
            return !sleeping || !running || !wake_error.empty();
        });
        if (!running || !wake_error.empty()) {
            GGML_ASSERT(n_awake_leases > 0);
            --n_awake_leases;
            return false;
        }
    }
    return true;
}

void server_queue::report_external_park_failure(const std::string & reason) {
    std::lock_guard<std::mutex> lock(mutex_tasks);
    if (!external_park_requested) return;
    if (external_park_error.empty()) {
        external_park_error = reason.empty() ? "durable checkpoint export refused before sleep" : reason;
    }
    condition_tasks.notify_all();
}

bool server_queue::park_for_external_worker(int64_t timeout_ms, bool & was_sleeping, std::string & error) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!running || external_park_requested) {
        error = running ? "GPU handoff already in progress" : "server is stopping";
        return false;
    }
    external_was_sleeping = sleeping;
    was_sleeping = sleeping;
    external_park_requested = true;
    external_park_ready = sleeping;
    external_park_error.clear();
    idle_stop->store(true);
    condition_tasks.notify_all();
    if (!condition_tasks.wait_for(lock, std::chrono::milliseconds(std::max<int64_t>(1, timeout_ms)), [&] {
            return external_park_ready || !external_park_error.empty() || !running;
        }) || !running) {
        external_park_requested = false;
        external_park_ready = false;
        external_park_error.clear();
        condition_tasks.notify_all();
        error = running ? "timed out waiting for a durable, idle model checkpoint" : "server is stopping";
        return false;
    }
    if (!external_park_error.empty()) {
        error = external_park_error;
        external_park_requested = false;
        external_park_ready = false;
        external_park_error.clear();
        condition_tasks.notify_all();
        return false;
    }
    return true;
}

bool server_queue::resume_after_external_worker(int64_t timeout_ms, std::string & error) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!external_park_requested || !external_park_ready) {
        error = "no completed GPU handoff to restore";
        return false;
    }
    const bool restore_awake = !external_was_sleeping;
    external_park_requested = false;
    external_park_ready = false;
    wake_error.clear();
    if (restore_awake) req_stop_sleeping = true;
    condition_tasks.notify_all();
    if (!restore_awake) return true;
    if (!condition_tasks.wait_for(lock, std::chrono::milliseconds(std::max<int64_t>(1, timeout_ms)), [&] {
            return !sleeping || !running || !wake_error.empty();
        })) {
        error = "timed out restoring the language model; durable checkpoint retained";
        return false;
    }
    if (!running || !wake_error.empty()) {
        error = !wake_error.empty() ? wake_error : "server stopped during model restore";
        return false;
    }
    return true;
}

void server_queue::release_awake_lease() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    GGML_ASSERT(n_awake_leases > 0);
    --n_awake_leases;
    if (n_awake_leases == 0 && running && callback_idle_work) {
        // The held lease deliberately did not block the idle hook. Rearm it
        // on the final release in case the last idle notification was consumed
        // while a real request lease still prevented work from running.
        idle_work_wakeup = true;
        condition_tasks.notify_one();
    }
}

void server_queue::release_inflight() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    GGML_ASSERT(n_inflight > 0);
    n_inflight--;
    // A completion can enqueue its first rolling save while the HTTP reader
    // still counts as in flight. Re-arm idle work when that reader releases;
    // otherwise the earlier wake can be consumed before export is eligible.
    if (n_inflight == 0 && running && callback_idle_work) {
        idle_work_wakeup = true;
        condition_tasks.notify_one();
    }
}

bool server_queue::try_hold_awake() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!running || sleeping || external_park_requested) return false;
    idle_stop->store(true);
    ++n_inflight;
    return true;
}

void server_queue::terminate() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    running = false;
    idle_stop->store(true);
    condition_tasks.notify_all();
}

bool server_queue::process_new_tasks(bool is_yielding) {
    while (true) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        if (!running) {
            QUE_DBG("%s", "terminate\n");
            return true;
        }
        if (queue_tasks.empty()) {
            return false;
        }
        server_task task = std::move(queue_tasks.front());
        queue_tasks.pop_front();
        lock.unlock();

        QUE_DBG("processing task, id = %d\n", task.id);
        if (!callback_new_task(std::move(task), is_yielding)) {
            // set it aside, do not put it back in the queue, else we offer it again in a loop
            GGML_ASSERT(is_yielding && "a task can only be declined while yielding");
            QUE_DBG("task declined, id = %d\n", task.id);
            lock.lock();
            queue_tasks_unhandled.push_back(std::move(task));
        }
    }
}

void server_queue::worker_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            // wait on busy instead of yielding - busy stays set even when the yield already ended
            worker.cv.wait(lock, [&]{
                return worker.stop || worker.busy;
            });
            if (worker.stop) {
                return;
            }
        }

        // process tasks while the yield is active
        while (true) {
            bool terminated = false;
            try {
                // note: do not hold any lock here, the callback may post new tasks
                terminated = process_new_tasks(true);
            } catch (...) {
                std::unique_lock<std::mutex> lock(mutex_tasks);
                worker.exception = std::current_exception();
                break;
            }

            std::unique_lock<std::mutex> lock(mutex_tasks);
            if (terminated || worker.stop || !worker.yielding) {
                break;
            }
            if (!queue_tasks.empty()) {
                continue; // a new task arrived in the meantime
            }
            condition_tasks.wait(lock, [&]{
                return worker.stop || !running || !worker.yielding || !queue_tasks.empty();
            });
        }

        // signal to yield_to_queue() that no more tasks will be processed
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            worker.busy = false;
        }
        condition_tasks.notify_all();
    }
}

void server_queue::worker_stop() {
    if (!worker.thread.joinable()) {
        return;
    }
    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        worker.stop = true;
    }
    worker.cv.notify_one();
    condition_tasks.notify_all();
    worker.thread.join();
}

bool server_queue::run_idle_work_if_quiescent() {
    std::function<bool(const std::function<bool()> &)> callback;
    std::shared_ptr<std::atomic<bool>> stop;
    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        // Awake leases keep the sleep timer from firing, but unlike active
        // requests they must not prevent a bounded host-side idle export.
        if (!running || !callback_idle_work || !queue_tasks.empty() || !queue_tasks_deferred.empty() ||
                !queue_tasks_unhandled.empty() || n_inflight > 0 || worker.busy || worker.yielding) {
            return false;
        }
        callback = callback_idle_work;
        if (idle_stop->load()) idle_stop = std::make_shared<std::atomic<bool>>(false);
        stop = idle_stop;
    }

    auto should_yield = [stop]() { return stop->load(); };
    if (should_yield()) return false;

    // Callback work executes on the caller (model) thread, with no queue lock
    // held. Implementations must perform one bounded unit and poll should_yield.
    const bool more_work = callback(should_yield);
    if (more_work) {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        if (running && queue_tasks.empty() && queue_tasks_deferred.empty() && queue_tasks_unhandled.empty() &&
                n_inflight == 0) {
            idle_work_wakeup = true;
            condition_tasks.notify_one();
        }
    }
    return true;
}

void server_queue::request_idle_work_wakeup() {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!running || !callback_idle_work) return;
    idle_work_wakeup = true;
    condition_tasks.notify_one();
}

void server_queue::request_idle_work_retry(int64_t delay_ms) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!running || !callback_idle_work) return;
    const int64_t deadline=ggml_time_ms()+std::clamp<int64_t>(delay_ms,10,5000);
    if (!idle_retry_deadline_ms || deadline<idle_retry_deadline_ms) idle_retry_deadline_ms=deadline;
    condition_tasks.notify_one();
}

void server_queue::schedule_idle_maintenance(int64_t deadline_ms) {
    std::unique_lock<std::mutex> lock(mutex_tasks);
    if (!running || sleeping || !callback_idle_work || idle_maintenance_deadline_ms == deadline_ms) return;
    // Independent optional workers share the wakeup. A later shadow/scrub
    // deadline must not erase an earlier archive worker check.
    if (!deadline_ms || !idle_maintenance_deadline_ms || deadline_ms < idle_maintenance_deadline_ms)
        idle_maintenance_deadline_ms = deadline_ms;
    condition_tasks.notify_one();
}

void server_queue::yield_to_queue(std::function<void()> && work) {
    GGML_ASSERT(worker.thread.joinable() && "yield_to_queue() requires start_loop() to be running");

    QUE_DBG("%s", "yielding to queue\n");

    {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        GGML_ASSERT(!worker.busy && "yield_to_queue() cannot be nested");
        worker.busy     = true;
        worker.yielding = true;
    }
    worker.cv.notify_one();

    // run the work on the current thread, so that all ggml compute stays on the same thread
    std::exception_ptr exception;
    try {
        work();
    } catch (...) {
        exception = std::current_exception();
    }

    {
        std::unique_lock<std::mutex> lock(mutex_tasks);

        // the yield is over, wait for the worker to finish its current task
        worker.yielding = false;
        condition_tasks.notify_all();
        condition_tasks.wait(lock, [&]{
            return !worker.busy;
        });

        // put the declined tasks back, keeping their order
        while (!queue_tasks_unhandled.empty()) {
            queue_tasks.push_front(std::move(queue_tasks_unhandled.back()));
            queue_tasks_unhandled.pop_back();
        }

        // make sure to avoid idle timeout here
        time_last_task = ggml_time_ms();

        // an exception from work() takes precedence over the one from the worker
        if (!exception) {
            std::swap(exception, worker.exception);
        } else {
            worker.exception = nullptr;
        }
    }

    QUE_DBG("%s", "done yielding to queue\n");

    // note: rethrow only after the declined tasks are back in the queue, so they are not lost
    if (exception) {
        std::rethrow_exception(exception);
    }
}

void server_queue::start_loop(int64_t idle_sleep_ms) {
    time_last_task = ggml_time_ms();

    // spawn the worker thread used by yield_to_queue()
    GGML_ASSERT(!worker.thread.joinable() && "start_loop() is already running");
    worker.stop     = false;
    worker.busy     = false;
    worker.yielding = false;
    worker.thread = std::thread([this]() { worker_loop(); });

    // Drain on the owning thread on both normal exit and exception unwinding,
    // before callers can tear down the backend/model. The deleter does not
    // own/delete this queue; it only orders the worker join and final barrier.
    auto finish_loop=[](server_queue * queue) noexcept {
        {
            std::lock_guard<std::mutex> lock(queue->mutex_tasks);
            queue->idle_stop->store(true);
        }
        queue->worker_stop();
        try {
            if(queue->callback_before_stop)queue->callback_before_stop();
        } catch(const std::exception & error) {
            QUE_ERR("final model-thread durability barrier failed: %s\n",error.what());
        } catch(...) {
            QUE_ERR("%s","final model-thread durability barrier failed\n");
        }
    };
    std::unique_ptr<server_queue,decltype(finish_loop)> finish_guard(this,finish_loop);

    constexpr auto max_wait_time = std::chrono::seconds(1);
    auto should_sleep = [&]() -> bool {
        // caller must hold mutex_tasks
        if (external_park_requested) return n_inflight == 0 && !worker.busy && !worker.yielding;
        if (idle_sleep_ms < 0 || n_inflight > 0 || n_awake_leases > 0 || idle_work_wakeup || idle_retry_deadline_ms) {
            return false;
        }
        int64_t now = ggml_time_ms();
        return (now - time_last_task) >= idle_sleep_ms;
    };

    while (true) {
        QUE_DBG("%s", "processing new tasks\n");
        if (process_new_tasks(false)) {
            break; // terminate
        }

        // all tasks in the current loop is processed, slots data is now ready
        QUE_DBG("%s", "update slots\n");

        // this will run the main inference process for all slots
        const int64_t t_update_slots = ggml_time_ms();
        callback_update_slots();
        {
            // update_slots() may take a while to finish, we need to make sure it's not counted as idle
            // shift instead of reset, so that non-task_resets_idle_timer tasks do not delay the sleep
            std::unique_lock<std::mutex> lock(mutex_tasks);
            const int64_t now = ggml_time_ms();
            time_last_task = std::min(now, time_last_task + (now - t_update_slots));
        }

        QUE_DBG("%s", "waiting for new tasks\n");
        while (true) {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            const auto now = ggml_time_ms();
            if (idle_retry_deadline_ms && now >= idle_retry_deadline_ms) {
                idle_retry_deadline_ms=0;
                idle_work_wakeup=true;
            }
            if (idle_maintenance_deadline_ms && now >= idle_maintenance_deadline_ms && !should_sleep()) {
                idle_maintenance_deadline_ms = 0;
                idle_work_wakeup = true;
            }
            if (!running || !queue_tasks.empty() || idle_work_wakeup) {
                idle_work_wakeup = false;
                break; // go back to process new tasks or terminate
            }

            // no tasks, check for sleeping state
            if (should_sleep()) {
                if (callback_before_sleep) {
                    lock.unlock();
                    const bool ready = callback_before_sleep();
                    lock.lock();
                    if (!running) break;
                    if (!ready) {
                        if (external_park_requested) {
                            if (external_park_error.empty()) {
                                external_park_error = "durable checkpoint export refused before sleep";
                            }
                            condition_tasks.notify_all();
                        }
                        // A zero sleep timeout must not spin on a refused
                        // durable export. Real requests still wake promptly.
                        condition_tasks.wait_for(lock, max_wait_time, [&] {
                            return !running || !queue_tasks.empty() || idle_work_wakeup;
                        });
                        continue;
                    }
                    if (!queue_tasks.empty() || !queue_tasks_deferred.empty() ||
                            !queue_tasks_unhandled.empty() || !should_sleep()) continue;
                }
                QUE_INF("%s", "entering sleeping state\n");
                idle_maintenance_deadline_ms = 0;
                sleeping = true;
                // Call order cb0 -> cb1 -> cb{N}
                for (auto & cb : callback_sleeping_state) {
                    cb(true);
                }
                if (external_park_requested) {
                    external_park_ready = true;
                    condition_tasks.notify_all();
                }
                req_stop_sleeping = false;
                // A private CPU deadline services archive maintenance without
                // waking/loading the model or entering update_slots(). Its
                // first pass follows the mandatory durability barrier above.
                int64_t cpu_deadline = callback_sleeping_cpu_work ? ggml_time_ms() : 0;
                while (running && (!req_stop_sleeping || external_park_requested)) {
                    const bool quiescent = queue_tasks.empty() && queue_tasks_deferred.empty() &&
                        queue_tasks_unhandled.empty() && n_inflight == 0 && !worker.busy && !worker.yielding;
                    const auto cpu_now = ggml_time_ms();
                    if (cpu_deadline && cpu_now >= cpu_deadline && quiescent) {
                        if (idle_stop->load()) idle_stop = std::make_shared<std::atomic<bool>>(false);
                        const auto stop = idle_stop;
                        const auto callback = callback_sleeping_cpu_work;
                        lock.unlock();
                        const int64_t delay = stop->load() ? 0 : callback([stop] { return stop->load(); });
                        lock.lock();
                        cpu_deadline = delay > 0 ? ggml_time_ms() + std::min<int64_t>(delay, 86'400'000) : 0;
                        continue;
                    }
                    if (cpu_deadline && quiescent) {
                        condition_tasks.wait_for(lock, std::chrono::milliseconds(std::max<int64_t>(1, cpu_deadline - cpu_now)));
                    } else {
                        // Foreground admission suppresses polling entirely.
                        condition_tasks.wait(lock);
                    }
                }
                if (!running) { // may changed during sleep
                    break; // terminate
                }
                QUE_INF("%s", "exiting sleeping state\n");
                req_stop_sleeping = false;
                // Call order cb{N} -> cb1 -> cb0
                bool restored = false;
                while (running && !restored) {
                    try {
                        for (size_t i = callback_sleeping_state.size(); i > 0; i--)
                            callback_sleeping_state[i - 1](false);
                        restored = true;
                        wake_error.clear();
                    } catch (const std::exception & error) {
                        wake_error = std::string("language model restore failed: ") + error.what();
                        req_stop_sleeping = false;
                        condition_tasks.notify_all();
                        // Never run update_slots with a missing context. A
                        // later request may retry; the SSD checkpoint stays.
                        condition_tasks.wait(lock, [&] {
                            return !running || (req_stop_sleeping && !external_park_requested);
                        });
                        req_stop_sleeping = false;
                    }
                }
                if (!running) break;
                sleeping = false;
                time_last_task = ggml_time_ms();
                condition_tasks.notify_all(); // notify wait_until_no_sleep()
                break; // process new tasks
            } else {
                // wait for new tasks or timeout for checking sleeping condition
                const auto observed_retry = idle_retry_deadline_ms;
                const auto observed_maintenance = idle_maintenance_deadline_ms;
                const bool observed_external = external_park_requested;
                auto wait_time=std::chrono::duration_cast<std::chrono::milliseconds>(max_wait_time);
                for (const auto deadline : {observed_retry, observed_maintenance}) {
                    if (deadline) {
                        wait_time = std::min(wait_time, std::chrono::milliseconds(std::max<int64_t>(0, deadline - now)));
                    }
                }
                bool res = condition_tasks.wait_for(lock, wait_time, [&]{
                    return !queue_tasks.empty() || idle_work_wakeup || !running ||
                        external_park_requested != observed_external ||
                        idle_retry_deadline_ms != observed_retry || idle_maintenance_deadline_ms != observed_maintenance;
                });
                if (res) {
                    if (running && queue_tasks.empty() && !idle_work_wakeup) continue;
                    idle_work_wakeup = false;
                    break; // new task arrived or terminate
                }
                // otherwise, loop again to check sleeping condition
            }
        }
    }

}

void server_queue::cleanup_pending_task(int id_target) {
    // no need lock because this is called exclusively by post()
    auto rm_func = [id_target](const server_task & task) {
        return task.id == id_target;
    };
    queue_tasks.erase(
        std::remove_if(queue_tasks.begin(),           queue_tasks.end(),           rm_func),
        queue_tasks.end());
    queue_tasks_deferred.erase(
        std::remove_if(queue_tasks_deferred.begin(),  queue_tasks_deferred.end(),  rm_func),
        queue_tasks_deferred.end());
    // a task declined while yielding is not in queue_tasks yet, but it can still be cancelled
    queue_tasks_unhandled.erase(
        std::remove_if(queue_tasks_unhandled.begin(), queue_tasks_unhandled.end(), rm_func),
        queue_tasks_unhandled.end());
}

//
// server_response
//

void server_response::add_waiting_task_id(int id_task) {
    RES_DBG("add task %d to waiting list. current waiting = %d (before add)\n", id_task, (int) waiting_task_ids.size());

    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.insert(id_task);
}

void server_response::add_waiting_task_ids(const std::unordered_set<int> & id_tasks) {
    std::unique_lock<std::mutex> lock(mutex_results);

    for (const auto & id_task : id_tasks) {
        RES_DBG("add task %d to waiting list. current waiting = %d (before add)\n", id_task, (int) waiting_task_ids.size());
        waiting_task_ids.insert(id_task);
    }
}

void server_response::remove_waiting_task_id(int id_task) {
    RES_DBG("remove task %d from waiting list. current waiting = %d (before remove)\n", id_task, (int) waiting_task_ids.size());

    std::unique_lock<std::mutex> lock(mutex_results);
    waiting_task_ids.erase(id_task);
    // make sure to clean up all pending results
    queue_results.erase(
        std::remove_if(queue_results.begin(), queue_results.end(), [id_task](const server_task_result_ptr & res) {
            return res->id == id_task;
        }),
        queue_results.end());
}

void server_response::remove_waiting_task_ids(const std::unordered_set<int> & id_tasks) {
    std::unique_lock<std::mutex> lock(mutex_results);

    for (const auto & id_task : id_tasks) {
        RES_DBG("remove task %d from waiting list. current waiting = %d (before remove)\n", id_task, (int) waiting_task_ids.size());
        waiting_task_ids.erase(id_task);
    }
}

static server_task_result_ptr make_result_terminated(const std::unordered_set<int> & id_tasks) {
    GGML_ASSERT(!id_tasks.empty());
    auto res = std::make_unique<server_task_result_error>();
    res->id       = *id_tasks.begin();
    res->err_type = ERROR_TYPE_UNAVAILABLE;
    res->err_msg  = "server is shutting down";
    return res;
}

server_task_result_ptr server_response::recv(const std::unordered_set<int> & id_tasks) {
    while (true) {
        std::unique_lock<std::mutex> lock(mutex_results);
        condition_results.wait(lock, [&]{
            return !running || !queue_results.empty();
        });

        for (size_t i = 0; i < queue_results.size(); i++) {
            if (id_tasks.find(queue_results[i]->id) != id_tasks.end()) {
                server_task_result_ptr res = std::move(queue_results[i]);
                queue_results.erase(queue_results.begin() + i);
                return res;
            }
        }

        if (!running) {
            RES_DBG("%s", "queue result stop\n");
            return make_result_terminated(id_tasks);
        }
    }

    // should never reach here
}

server_task_result_ptr server_response::recv_with_timeout(const std::unordered_set<int> & id_tasks, int timeout) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
    while (true) {
        std::unique_lock<std::mutex> lock(mutex_results);

        for (int i = 0; i < (int) queue_results.size(); i++) {
            if (id_tasks.find(queue_results[i]->id) != id_tasks.end()) {
                server_task_result_ptr res = std::move(queue_results[i]);
                queue_results.erase(queue_results.begin() + i);
                return res;
            }
        }

        if (!running) {
            RES_DBG("%s", "queue result stop\n");
            return make_result_terminated(id_tasks);
        }

        std::cv_status cr_res = condition_results.wait_until(lock, deadline);
        if (cr_res == std::cv_status::timeout) {
            return nullptr;
        }
    }

    // should never reach here
}

server_task_result_ptr server_response::recv(int id_task) {
    std::unordered_set<int> id_tasks = {id_task};
    return recv(id_tasks);
}

void server_response::send(server_task_result_ptr && result) {
    RES_DBG("sending result for task id = %d\n", result->id);

    std::unique_lock<std::mutex> lock(mutex_results);
    for (const auto & id_task : waiting_task_ids) {
        if (result->id == id_task) {
            RES_DBG("task id = %d pushed to result queue\n", result->id);

            queue_results.emplace_back(std::move(result));
            condition_results.notify_all();
            return;
        }
    }
}

void server_response::broadcast(server_task_result_ptr && result) {
    std::unique_lock<std::mutex> lock(mutex_results);
    for (const auto & id_task : waiting_task_ids) {
        RES_DBG("task id = %d pushed to result queue\n", id_task);
        server_task_result_ptr res_copy(result->clone());
        res_copy->id = id_task; // override id with target task id
        queue_results.emplace_back(std::move(res_copy));
    }
    condition_results.notify_all();
}

void server_response::terminate() {
    std::unique_lock<std::mutex> lock(mutex_results);
    running = false;
    condition_results.notify_all();
}

//
// server_response_reader
//

void server_response_reader::post_task(server_task && task, bool front) {
    GGML_ASSERT(id_tasks.empty() && "post_task() can only be called once per reader");
    GGML_ASSERT(!task.is_parent() && "not supported, use post_tasks() instead");
    task.index = 0;
    id_tasks.insert(task.id);
    states.push_back(task_result_state());
    states.back().archive_identity = task.trace_archive_identity;
    queue_results.add_waiting_task_id(task.id);
    queue_tasks.post(std::move(task), front);
}

void server_response_reader::post_tasks(std::vector<server_task> && tasks, const common_chat_session & session, bool front) {
    GGML_ASSERT(id_tasks.empty() && "post_tasks() can only be called once per reader");
    id_tasks = server_task::get_list_id(tasks);
    states.reserve(tasks.size());
    size_t index = 0;
    for (auto & task : tasks) {
        task.index = index++;
        states.push_back(task_result_state(session));
        states.back().archive_identity = task.trace_archive_identity;
        // for child tasks
        for (auto & child_task : task.child_tasks) {
            child_task.index = index++;
            states.push_back(task_result_state(session));
            states.back().archive_identity = child_task.trace_archive_identity;
        }
    }
    GGML_ASSERT(states.size() == id_tasks.size());
    queue_results.add_waiting_task_ids(id_tasks);
    queue_tasks.post(std::move(tasks), front);
}

bool server_response_reader::has_next() const {
    return !cancelled && received_count < id_tasks.size();
}

// return nullptr if should_stop() is true before receiving a result
// note: if one error is received, it will stop further processing and return error result
server_task_result_ptr server_response_reader::next(const std::function<bool()> & should_stop,
        const server_response_parse_failure_callback & on_parse_failure) {
    while (true) {
        server_task_result_ptr result = queue_results.recv_with_timeout(id_tasks, polling_interval_seconds);
        if (result == nullptr) {
            // timeout, check stop condition
            if (should_stop()) {
                return nullptr;
            }
        } else {
            if (result->is_error()) {
                stop(); // cancel remaining tasks
                SRV_DBG("%s", "received error result, stopping further processing\n");
                return result;
            }
            if (!states.empty()) {
                // update the generation state if needed
                const size_t idx = result->index;
                GGML_ASSERT(idx < states.size());
                try {
                    result->update(states[idx]);
                } catch (...) {
                    const auto parse_error = std::current_exception();
                    if (on_parse_failure) {
                        try {
                            on_parse_failure(*result, parse_error);
                        } catch (...) {
                            const auto callback_error = std::current_exception();
                            stop();
                            throw server_response_parse_failure(parse_error, callback_error);
                        }
                    }
                    stop();
                    std::rethrow_exception(parse_error);
                }
            }
            if (result->is_stop()) {
                received_count++;
            }
            return result;
        }
    }

    // should not reach here
}

server_response_reader::batch_response server_response_reader::wait_for_all(
        const std::function<bool()> & should_stop,
        const std::function<void(const server_task_result &)> & observe_partial,
        const server_response_parse_failure_callback & on_parse_failure) {
    batch_response batch_res;
    batch_res.results.clear();
    batch_res.results.resize(id_tasks.size());
    while (has_next()) {
        // next() traditionally checks cancellation only after a timed receive
        // misses. An observer may consume a continuous stream of partials, so
        // check at the aggregation boundary as well to avoid starving Stop.
        if (observe_partial && should_stop()) {
            batch_res.is_terminated = true;
            return batch_res;
        }
        auto res = next(should_stop, on_parse_failure);
        if (res == nullptr) {
            batch_res.is_terminated = true;
            return batch_res;
        }
        if (res->is_error()) {
            batch_res.error = std::move(res);
            return batch_res;
        }
        if (!res->is_stop()) {
            if (observe_partial) {
                // Do not catch observer exceptions: the caller must handle a
                // failed durability callback instead of silently dropping
                // partial output and continuing to a terminal result.
                observe_partial(*res);
                continue;
            }
            auto unexpected = std::make_unique<server_task_result_error>();
            unexpected->id = res->id;
            unexpected->index = res->index;
            unexpected->err_type = ERROR_TYPE_SERVER;
            unexpected->err_msg = "unexpected non-terminal result while collecting a complete response";
            stop();
            batch_res.error = std::move(unexpected);
            return batch_res;
        }
        const size_t idx = res->index;
        GGML_ASSERT(idx < batch_res.results.size() && "index out of range");
        GGML_ASSERT(batch_res.results[idx] == nullptr && "duplicate result received");
        batch_res.results[idx] = std::move(res);
    }
    return batch_res;
}

void server_response_reader::stop() {
    queue_results.remove_waiting_task_ids(id_tasks);
    if (has_next() && !cancelled) {
        // if tasks is not finished yet, cancel them
        cancelled = true;
        std::vector<server_task> cancel_tasks;
        cancel_tasks.reserve(id_tasks.size());
        for (const auto & id_task : id_tasks) {
            SRV_WRN("cancel task, id_task = %d\n", id_task);
            server_task task(SERVER_TASK_TYPE_CANCEL);
            task.id_target = id_task;
            queue_results.remove_waiting_task_id(id_task);
            cancel_tasks.push_back(std::move(task));
        }
        // push to beginning of the queue, so it has highest priority
        queue_tasks.post(std::move(cancel_tasks), true);
    } else {
        SRV_DBG("%s", "all tasks already finished, no need to cancel\n");
    }
}
