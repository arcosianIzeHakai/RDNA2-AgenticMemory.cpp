#include "server-queue.h"
#include "server-idle-work.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

static std::atomic<unsigned> checks{0};
#define CHECK(x) do {++checks;if(!(x)){std::fprintf(stderr,"line %d: %s\n",__LINE__,#x);throw std::runtime_error("queue lifecycle check failed");}}while(0)

struct loop_owner {
    server_queue & queue;
    std::future<void> loop;
    ~loop_owner(){queue.terminate();if(loop.valid())loop.wait();}
    void finish() {
        CHECK(loop.wait_for(std::chrono::seconds(5))==std::future_status::ready);
        loop.get();
    }
};

int main() {
    // Production initializes the monotonic timer before the server queue.
    // The standalone fixture must do so too, especially on Windows/QPC.
    ggml_time_init();
    try {
        {
            // Even an inference-loop exception must join the worker and run
            // the model-thread durability barrier before caller teardown.
            server_queue queue;
            std::atomic<unsigned> drained{0};
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([]{throw std::runtime_error("synthetic model-loop failure");});
            queue.on_before_stop([&]{++drained;});
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(-1);})};
            CHECK(owner.loop.wait_for(std::chrono::seconds(5))==std::future_status::ready);
            bool failed=false;
            try {owner.loop.get();}catch(const std::runtime_error &){failed=true;}
            CHECK(failed);CHECK(drained.load()==1);
        }
        {
            // Failed idle work retries autonomously after a deadline, without
            // requiring another user request or spinning the model thread.
            server_queue queue;
            unsigned calls=0;
            std::chrono::steady_clock::time_point first,last;
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&]{queue.run_idle_work_if_quiescent();});
            queue.on_idle_work([&](const auto &){
                if(++calls==1) {first=std::chrono::steady_clock::now();queue.request_idle_work_retry(50);return false;}
                last=std::chrono::steady_clock::now();queue.terminate();return false;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(-1);})};
            owner.finish();
            CHECK(calls==2);
            CHECK(std::chrono::duration_cast<std::chrono::milliseconds>(last-first).count()>=40);
        }
        {
            // An idle wake consumed before HTTP completion must be rearmed
            // by release_inflight, and work must run on the model thread.
            server_queue queue;
            std::atomic<unsigned> attempted{0}, exported{0};
            std::atomic<bool> wrong_thread{false};
            std::thread::id model_thread;
            queue.wait_until_no_sleep();
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&]{
                model_thread=std::this_thread::get_id();
                if(!queue.run_idle_work_if_quiescent())++attempted;
            });
            queue.on_idle_work([&](const auto & yield){
                if(std::this_thread::get_id()!=model_thread)wrong_thread=true;
                if(!yield())++exported;
                queue.terminate();return false;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(-1);})};
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(!attempted.load() && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
            CHECK(attempted.load()>0);CHECK(exported.load()==0);
            queue.release_inflight();
            owner.finish();
            CHECK(exported.load()==1);CHECK(!wrong_thread.load());
        }
        {
            // A maintenance wake runs without client traffic and can schedule
            // the following wake without replacing an earlier durable retry.
            server_queue queue;
            std::vector<int64_t> checks_at;
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&]{queue.run_idle_work_if_quiescent();});
            queue.on_idle_work([&](const auto &){
                const auto now=ggml_time_ms();
                checks_at.push_back(now);
                if (checks_at.size()==1) {
                    queue.schedule_idle_maintenance(now+250);
                    queue.schedule_idle_maintenance(now+10000);
                    queue.request_idle_work_retry(50);
                } else if (checks_at.size()==3) {
                    queue.terminate();
                }
                return false;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(-1);})};
            owner.finish();
            CHECK(checks_at.size()==3);
            CHECK(checks_at[1]-checks_at[0]>=50);
            CHECK(checks_at[2]-checks_at[0]>=250);
        }
        {
            // A periodic diagnostic cannot delay a sleep, even when it is due.
            // A sleeping worker stays asleep past the optional deadline.
            server_queue queue;
            std::atomic<unsigned> checks_run{0};
            std::promise<void> slept;
            auto sleep_entered=slept.get_future();
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&] {
                queue.schedule_idle_maintenance(ggml_time_ms());
            });
            queue.on_idle_work([&](const auto &){++checks_run;return false;});
            queue.on_sleeping_state([&](bool entering){if(entering)slept.set_value();});
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(0);})};
            CHECK(sleep_entered.wait_for(std::chrono::seconds(5))==std::future_status::ready);
            CHECK(queue.is_sleeping());
            CHECK(checks_run.load()==0);
            queue.terminate();
            owner.finish();
        }
        {
            // A client/tool wait holds the runtime awake without keeping an
            // inference request in flight. Snapshot/precompaction work must
            // still run during that wait, on the model worker, and release
            // the awake lease only after its bounded unit completes.
            server_queue queue;
            std::atomic<unsigned> exported{0};
            std::atomic<bool> lease_acquired{false};
            std::thread::id model_thread;
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&]{
                model_thread=std::this_thread::get_id();
                if(!lease_acquired.exchange(true))CHECK(queue.acquire_awake_lease());
                queue.run_idle_work_if_quiescent();
            });
            queue.on_idle_work([&](const auto & yield){
                CHECK(std::this_thread::get_id()==model_thread);
                CHECK(lease_acquired.load());
                CHECK(!yield());
                ++exported;
                queue.release_awake_lease();
                queue.terminate();
                return false;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(-1);})};
            owner.finish();
            CHECK(exported.load()==1);
        }
        {
            // Exercise the production persist-then-enqueue helper together
            // with the actual model-thread queue hook. Once the visible tool
            // call is saved, the HTTP request is released while an awake
            // lease models the external client's MCP wait. Idle archive work
            // must make progress during that wait, with no second inference.
            server_queue queue;
            server_idle_work idle_jobs;
            std::atomic<bool> loop_ready{false};
            std::atomic<unsigned> steps{0}, commits{0};
            std::thread::id model_thread;
            std::mutex mutex;
            std::condition_variable cv;
            bool done=false;

            server_idle_work_request request;
            request.kind=server_idle_work_kind::speculative_precompaction;
            request.key={"profile","chat","main",7};
            request.archive.prefix_revision=7;
            request.archive.source_ids={"user-source","visible-tool-call"};
            request.archive.source_hash=std::string(64,'a');
            request.step=[&](const auto &,const auto & snapshot,const auto & should_yield) {
                CHECK(snapshot.source_ids.size()==2 && snapshot.source_ids.back()=="visible-tool-call");
                CHECK(std::this_thread::get_id()==model_thread);
                if(should_yield()) return server_idle_step_result::progress;
                return ++steps==1 ? server_idle_step_result::progress : server_idle_step_result::complete;
            };
            request.is_current=[](const auto &,const auto &) {return true;};
            request.commit=[&](const auto &,const auto &) {
                CHECK(std::this_thread::get_id()==model_thread);
                ++commits;
                {std::lock_guard<std::mutex> lock(mutex);done=true;}
                cv.notify_all();
            };
            CHECK(idle_jobs.enqueue(std::move(request))==server_idle_enqueue_result::queued);

            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&] {
                model_thread=std::this_thread::get_id();
                loop_ready=true;
                queue.run_idle_work_if_quiescent();
            });
            queue.on_idle_work([&](const auto & should_yield) {
                idle_jobs.run_one_step(should_yield);
                return idle_jobs.size()!=0;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(-1);})};
            const auto ready_deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(!loop_ready.load() && std::chrono::steady_clock::now()<ready_deadline)std::this_thread::yield();
            CHECK(loop_ready.load());
            CHECK(queue.acquire_awake_lease());
            queue.wait_until_no_sleep(); // visible response is still being delivered

            std::vector<std::string> sources={"user-source"};
            const auto saved=server_idle_work::persist_visible_then_stage(
                    sources,"visible-tool-call",
                    [&] {return true;},
                    [&](const auto & ids) {
                        CHECK(ids.size()==2 && ids.back()=="visible-tool-call");
                        queue.request_idle_work_wakeup();
                    });
            CHECK(saved.projection_persisted && saved.staging_attempted && !saved.staging_failed);

            // The response is complete; only the external MCP client is now
            // waiting. Releasing the request lease lets host-side work run.
            queue.release_inflight();
            {
                std::unique_lock<std::mutex> lock(mutex);
                CHECK(cv.wait_for(lock,std::chrono::seconds(5),[&]{return done;}));
            }
            CHECK(steps.load()==2 && commits.load()==1 && idle_jobs.size()==0);
            queue.release_awake_lease();
            queue.terminate();
            owner.finish();
        }
        {
            // Sleep admission runs outside the queue mutex. A refused save
            // can post real work, which is processed without entering sleep.
            server_queue queue;
            std::atomic<unsigned> barriers{0}, processed{0}, slept{0}, stopped{0};
            queue.on_new_task([&](server_task &&,bool){++processed;return true;});
            queue.on_update_slots([]{});
            queue.on_before_sleep([&]{
                if(++barriers==1) {
                    server_task task(SERVER_TASK_TYPE_METRICS);
                    task.id=queue.get_new_id();queue.post(std::move(task));return false;
                }
                queue.terminate();return true;
            });
            queue.on_sleeping_state([&](bool entering){if(entering)++slept;});
            queue.on_before_stop([&]{++stopped;});
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(0);})};
            owner.finish();
            CHECK(barriers.load()==2);CHECK(processed.load()==1);
            CHECK(slept.load()==0);CHECK(stopped.load()==1);
        }
        {
            // A successful pre-sleep barrier precedes teardown. Normal queue
            // termination executes the final drain on the same model thread.
            server_queue queue;
            std::atomic<unsigned> stage{0};
            std::atomic<bool> ordered{true};
            std::thread::id model_thread;
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&]{model_thread=std::this_thread::get_id();});
            queue.on_before_sleep([&]{if(stage.exchange(1)!=0)ordered=false;return true;});
            queue.on_sleeping_state([&](bool entering){
                if(entering && stage.exchange(2)!=1)ordered=false;
            });
            queue.on_before_stop([&]{
                if(std::this_thread::get_id()!=model_thread || stage.exchange(3)!=2)ordered=false;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(0);})};
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(stage.load()!=2 && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
            CHECK(stage.load()==2);
            CHECK(!queue.try_hold_awake());
            CHECK(queue.is_sleeping());
            queue.terminate();owner.finish();
            CHECK(stage.load()==3);CHECK(ordered.load());
        }
        {
            // A CPU worker may retain the idle stop predicate after the
            // callback returns. Foreground work permanently cancels that
            // epoch, including when the request completes before it polls.
            std::function<bool()> first, next, after_destruction;
            {
                server_queue queue;
                queue.on_idle_work([&](const auto & yield) { first = yield; return false; });
                CHECK(queue.run_idle_work_if_quiescent());
                CHECK(first && !first());
                queue.wait_until_no_sleep();
                CHECK(first());
                queue.release_inflight();
                queue.on_idle_work([&](const auto & yield) { next = yield; return false; });
                CHECK(queue.run_idle_work_if_quiescent());
                CHECK(first() && next && !next());
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = queue.get_new_id();
                queue.post(std::move(task));
                CHECK(next());
            }
            {
                server_queue queue;
                queue.on_idle_work([&](const auto & yield) { after_destruction = yield; return false; });
                CHECK(queue.run_idle_work_if_quiescent());
                CHECK(after_destruction && !after_destruction());
            }
            CHECK(after_destruction());
        }
        {
            // CPU timers operate after unload without another model update,
            // preserve the sleep policy, and carry a lifetime-safe stop epoch.
            server_queue queue;
            std::atomic<unsigned> updates{0}, calls{0}, unloads{0}, reloads{0}, barriers{0};
            std::promise<void> second, resumed;
            auto second_ready=second.get_future();
            auto resumed_ready=resumed.get_future();
            std::function<bool()> first_epoch, final_epoch;
            int64_t first_time=0, second_time=0;
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([&]{++updates;queue.run_idle_work_if_quiescent();});
            queue.on_idle_work([&](const auto &){
                // A due optional model diagnostic still cannot delay sleep.
                queue.schedule_idle_maintenance(ggml_time_ms());return false;
            });
            queue.on_before_sleep([&]{++barriers;return true;});
            queue.on_sleeping_state([&](bool entering){if(entering)++unloads;else ++reloads;});
            queue.on_sleeping_cpu_work([&](const auto & stop) -> int64_t {
                CHECK(queue.is_sleeping());
                CHECK(!stop());
                CHECK(barriers.load()==unloads.load());
                const auto call=++calls;
                if(call==1) {
                    first_epoch=stop;first_time=ggml_time_ms();return 50;
                }
                if(call==2) {
                    second_time=ggml_time_ms();second.set_value();return 0;
                }
                final_epoch=stop;resumed.set_value();return 0;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(0);})};
            CHECK(second_ready.wait_for(std::chrono::seconds(5))==std::future_status::ready);
            CHECK(second_time-first_time>=50);
            CHECK(queue.is_sleeping());CHECK(updates.load()==1);
            CHECK(reloads.load()==0 && unloads.load()==1);
            queue.wait_until_no_sleep();
            CHECK(first_epoch());
            CHECK(!queue.is_sleeping());
            // An active foreground request has no CPU timer polling.
            CHECK(resumed_ready.wait_for(std::chrono::milliseconds(80))==std::future_status::timeout);
            CHECK(calls.load()==2);
            queue.release_inflight();
            CHECK(resumed_ready.wait_for(std::chrono::seconds(5))==std::future_status::ready);
            CHECK(first_epoch() && final_epoch && !final_epoch());
            CHECK(queue.is_sleeping());CHECK(reloads.load()==1);
            queue.terminate();owner.finish();
            CHECK(final_epoch());
        }
        {
            // Foreground admission during a CPU callback is lock-free and
            // cancels the old epoch before any model reload can occur.
            server_queue queue;
            std::promise<void> entered, cancelled;
            auto entered_ready=entered.get_future();auto cancelled_ready=cancelled.get_future();
            std::function<bool()> retained;
            std::atomic<unsigned> cpu_calls{0};
            queue.on_new_task([](server_task &&,bool){return true;});
            queue.on_update_slots([]{});
            queue.on_sleeping_cpu_work([&](const auto & stop) -> int64_t {
                ++cpu_calls;retained=stop;entered.set_value();
                const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
                while(!stop() && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
                CHECK(stop());cancelled.set_value();return 1;
            });
            loop_owner owner{queue,std::async(std::launch::async,[&]{queue.start_loop(0);})};
            CHECK(entered_ready.wait_for(std::chrono::seconds(5))==std::future_status::ready);
            queue.wait_until_no_sleep();
            CHECK(cancelled_ready.wait_for(std::chrono::seconds(5))==std::future_status::ready);
            CHECK(retained());CHECK(cpu_calls.load()==1);
            queue.terminate();owner.finish();queue.release_inflight();
        }
        std::printf("queue idle lifecycle: %u model-free checks passed\n",checks.load());return 0;
    } catch(const std::exception & ex) {
        std::fprintf(stderr,"%s\n",ex.what());return 1;
    }
}
