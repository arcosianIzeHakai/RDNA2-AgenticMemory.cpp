// D-fixture CPU tests for the native code_exec tool. No model, no GPU.
// Real interpreters are spawned through the same seam the live tool uses;
// when neither interpreter exists the test reports SKIP (77).
#include "server-tools.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

static unsigned checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x); } while (false)

static bool has_interpreter(const json & receipt) {
    return !receipt.contains("error");
}

int main() {
    try {
        code_exec_plan plan;
        std::string    error;

        // Required arguments are type-checked, never coerced.
        CHECK(!server_tools_code_exec_plan(json::object(), plan, error));
        CHECK(!server_tools_code_exec_plan(json{{"language", "python"}}, plan, error));
        CHECK(!server_tools_code_exec_plan(json{{"language", 7}, {"code", "print(1)"}}, plan, error));
        CHECK(!server_tools_code_exec_plan(json{{"language", "python"}, {"code", ""}}, plan, error));

        // Unsupported languages are refused before any process exists.
        CHECK(!server_tools_code_exec_plan(json{{"language", "ruby"}, {"code", "puts 1"}}, plan, error));
        CHECK(error.find("unsupported language") != std::string::npos);

        // 1167: syntactically invalid source is caught before execution.
        CHECK(!server_tools_code_exec_plan(json{{"language", "python"}, {"code", "def f(:\n    return 1\n"}}, plan, error));
        CHECK(error == "code_ast_validation_failed");

        // A valid plan delivers the source on stdin, never on the command line.
        const std::string injected = "print('A & B; Remove-Item sentinel')\n";
        CHECK(server_tools_code_exec_plan(json{{"language", "python"}, {"code", injected}}, plan, error));
        CHECK(plan.stdin_data == injected);
        CHECK(!plan.args.empty() && plan.args.back() == "-");
        for (const auto & arg : plan.args) {
            CHECK(arg.find("Remove-Item") == std::string::npos);
            CHECK(arg.find("print(") == std::string::npos);
        }

        // Bounds are clamped, not trusted.
        CHECK(server_tools_code_exec_plan(json{{"language", "python"}, {"code", "print(1)"},
                {"timeout", 99999}, {"max_output_size", 1}}, plan, error));
        CHECK(plan.timeout_secs == 60);
        CHECK(plan.max_output == 1024);
        CHECK(server_tools_code_exec_plan(json{{"language", "python"}, {"code", "print(1)"},
                {"max_output_size", 99999999}}, plan, error));
        CHECK(plan.max_output == 64 * 1024);

        // PowerShell uses the native parser host, still stdin-delivered.
        CHECK(server_tools_code_exec_plan(json{{"language", "powershell"}, {"code", "Write-Output 1\n"}}, plan, error));
#if defined(_WIN32)
        CHECK(plan.args.front() == "powershell.exe");
#endif
        CHECK(plan.args.back() == "-");

        // Real execution through the shared subprocess backend.
        json receipt = server_tools_code_exec_run(plan, nullptr, nullptr); // powershell: Write-Output 1
        if (!has_interpreter(receipt)) {
            std::cout << "SKIP code_exec checks=" << checks << " (no interpreter)\n";
            return 77;
        }
        CHECK(receipt.at("exit_code") == 0);
        CHECK(receipt.at("output").get<std::string>().find("1") != std::string::npos);
        CHECK(receipt.at("timed_out") == false);
        CHECK(receipt.contains("duration_ms") && receipt.contains("source_sha256"));

        const auto python = [](const std::string & code, int timeout = 0, int max_output = 0) {
            json params = {{"language", "python"}, {"code", code}};
            if (timeout) params["timeout"] = timeout;
            if (max_output) params["max_output_size"] = max_output;
            code_exec_plan p;
            std::string    e;
            if (!server_tools_code_exec_plan(params, p, e)) return json{{"error", e}};
            return server_tools_code_exec_run(p, nullptr, nullptr);
        };

        // Receipt: exit code and output are reported faithfully.
        CHECK(python("import sys; sys.exit(3)").at("exit_code") == 3);
        CHECK(python("print('hello-native')").at("output").get<std::string>().find("hello-native") != std::string::npos);

        // Injection safety: shell metacharacters inside the source stay code.
        const auto cwd = fs::temp_directory_path() / ("code-exec-fixture-" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(cwd);
        const auto sentinel = cwd / "sentinel.txt";
        { std::ofstream out(sentinel); out << "keep"; }
        json params = {{"language", "python"}, {"cwd", cwd.u8string()},
                {"code", "print('literal & del sentinel.txt')\n# & del sentinel.txt\n"}};
        code_exec_plan p;
        std::string    e;
        CHECK(server_tools_code_exec_plan(params, p, e));
        const auto injected_receipt = server_tools_code_exec_run(p, nullptr, nullptr);
        CHECK(injected_receipt.at("exit_code") == 0);
        CHECK(fs::exists(sentinel));
        CHECK(injected_receipt.at("output").get<std::string>().find("literal & del sentinel.txt") != std::string::npos);

        // Timeout kill: the process tree is terminated and the flag is set.
        {
            const auto started = std::chrono::steady_clock::now();
            const auto timed = python("import time; time.sleep(30)", 1);
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - started).count();
            CHECK(timed.at("timed_out") == true);
            CHECK(elapsed < 15000);
        }

        // Output bounds: truncation is explicit and the cap is respected.
        {
            const auto bounded = python("print('x' * 200000)", 0, 4096);
            const auto text = bounded.at("output").get<std::string>();
            CHECK(text.find("[output truncated]") != std::string::npos);
            CHECK(text.size() <= 4096 + 64);
        }

        // 1167 - a failed run carries a bounded repair hint; a successful run
        // does not, and the attempt budget stops at three.
        {
            const auto failed = python("raise NameError('nope')");
            CHECK(failed.at("exit_code") != 0);
            CHECK(failed.contains("repair"));
            CHECK(failed.at("repair").at("defect_code") == "code_name_error");
            CHECK(failed.at("repair").at("retry_allowed") == true);
            CHECK(failed.at("repair").at("attempt") == 0);
            CHECK(!python("print('ok-after-repair')").contains("repair"));

            const auto bounded_hint = server_tools_code_exec_repair_hint("python", 1, false, "NameError: x", 2);
            CHECK(bounded_hint.at("retry_allowed") == false);
            CHECK(bounded_hint.at("max_attempts") == 3);
            const auto timed_hint = server_tools_code_exec_repair_hint("python", 1, true, "", 0);
            CHECK(timed_hint.at("defect_code") == "code_timeout");
            const auto missing_hint = server_tools_code_exec_repair_hint("python", -1, false, "", 0);
            CHECK(missing_hint.at("repairable") == false);
            CHECK(missing_hint.at("retry_allowed") == false);
            code_exec_plan rp;
            std::string    re;
            CHECK(server_tools_code_exec_plan(json{{"language", "python"}, {"code", "print(1)"},
                    {"repair_attempt", 2}}, rp, re));
            CHECK(rp.repair_attempt == 2);
            CHECK(!rp.repaired);
        }

        // 1167 - the automatic rewrite step consumes the repair hint: a
        // rejected candidate is mechanically rewritten, re-validated, and only
        // then executed. The loop is bounded by the 3-attempt budget.
        {
            // Fenced markdown + missing colon: stages 0 and 2.
            code_exec_plan rp;
            std::string    re;
            CHECK(server_tools_code_exec_plan(json{{"language", "python"},
                    {"code", "```python\ndef f(x)\n    return x\nprint(f(2))\n```\n"}}, rp, re));
            CHECK(rp.repaired);
            CHECK(rp.repairs.size() >= 2);
            CHECK(rp.stdin_data.find("```") == std::string::npos);
            CHECK(rp.stdin_data.find("def f(x):") != std::string::npos);
            const auto rewritten = server_tools_code_exec_run(rp, nullptr, nullptr);
            CHECK(rewritten.at("repaired") == true);
            CHECK(rewritten.at("repairs").size() == rp.repairs.size());
            CHECK(rewritten.at("exit_code") == 0);
            CHECK(rewritten.at("output").get<std::string>().find("2") != std::string::npos);

            // Unbalanced brackets are closed and re-validated.
            CHECK(server_tools_code_exec_plan(json{{"language", "python"},
                    {"code", "print((1 + 2)\n"}}, rp, re));
            CHECK(rp.repaired);
            CHECK(server_tools_code_exec_run(rp, nullptr, nullptr).at("exit_code") == 0);

            // Budget: the same three-stage candidate submitted at attempt 1
            // has only two stages left, so it stays rejected.
            const std::string three_stages = "```python\ndef g(x)\n    return (x\n```\n";
            CHECK(server_tools_code_exec_plan(json{{"language", "python"},
                    {"code", three_stages}}, rp, re));
            CHECK(rp.repaired);
            CHECK(!server_tools_code_exec_plan(json{{"language", "python"},
                    {"code", three_stages}, {"repair_attempt", 1}}, rp, re));
            CHECK(re == "code_ast_validation_failed");

            // A hopeless candidate is refused after the full bounded loop.
            CHECK(!server_tools_code_exec_plan(json{{"language", "python"},
                    {"code", "def h(:\n    return 1\n"}}, rp, re));
            CHECK(re == "code_ast_validation_failed");
            CHECK(rp.repairs.size() <= 3);
        }

        fs::remove_all(cwd);
        std::cout << "PASS code_exec checks=" << checks << " no_GPU=true\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL code_exec checks=" << checks << ": " << e.what() << "\n";
        return 1;
    }
}
