// 1235 async copy overlap arm: the split-input copy mode is selected from
// GGML_SCHED_ASYNC_COPY. This exercises the pure selection logic only - no
// model, backend or GPU is created.
#include "ggml-backend.h"
#include <iostream>
#include <stdexcept>
#include <string>
static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)
int main() {
    try {
        CHECK(ggml_backend_sched_copy_mode_from_env(nullptr) == GGML_BACKEND_SCHED_COPY_AUTO);
        CHECK(ggml_backend_sched_copy_mode_from_env("") == GGML_BACKEND_SCHED_COPY_AUTO);
        CHECK(ggml_backend_sched_copy_mode_from_env("0") == GGML_BACKEND_SCHED_COPY_SYNC);
        CHECK(ggml_backend_sched_copy_mode_from_env("1") == GGML_BACKEND_SCHED_COPY_ASYNC);
        CHECK(ggml_backend_sched_copy_mode_from_env("7") == GGML_BACKEND_SCHED_COPY_ASYNC);
        CHECK(ggml_backend_sched_copy_mode_from_env("-2") == GGML_BACKEND_SCHED_COPY_SYNC);
        CHECK(ggml_backend_sched_copy_mode_from_env("yes") == GGML_BACKEND_SCHED_COPY_AUTO);
        CHECK(ggml_backend_sched_copy_mode_from_env("1x") == GGML_BACKEND_SCHED_COPY_AUTO);
        CHECK(ggml_backend_sched_copy_mode_from_env(" 1") == GGML_BACKEND_SCHED_COPY_ASYNC);
        // The process-wide read is cached once and defaults to the historical path.
        CHECK(ggml_backend_sched_copy_mode() == GGML_BACKEND_SCHED_COPY_AUTO);
        std::cout << "async-copy-plan OK checks=" << checks << " backend_free=true\n";
        return 0;
    } catch (const std::exception & ex) { std::cerr << "FAIL: " << ex.what() << "\n"; return 1; }
}
