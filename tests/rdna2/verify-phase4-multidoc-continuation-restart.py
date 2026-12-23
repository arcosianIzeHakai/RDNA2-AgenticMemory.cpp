#!/usr/bin/env python3
"""Verify a real follow-up turn reuses the completed two-document turn after restart."""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import sys
from types import SimpleNamespace

RUNTIME = pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime")
DEFAULT_ROOT = RUNTIME / "evidence" / "phase4-multiple-oversized-documents-65536-20261213-r2"
HERE = pathlib.Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path, default=DEFAULT_ROOT)
    ap.add_argument("--attempt", default="continuation-restart")
    args = ap.parse_args()
    root = args.root.resolve()
    result_path = root / "result.json"
    answer_requests = sorted((root / "raw-trace").glob("*-multi-document-final-answer-attempt-1-request.json"))
    if len(answer_requests) != 1:
        raise RuntimeError(f"expected one initial final-answer request, found {len(answer_requests)}")
    request_path = answer_requests[0]
    response_path = request_path.with_name(request_path.name.removesuffix("-request.json") + "-response.bin")
    if root.drive.upper() != "D:" or not all(p.is_file() for p in (result_path, request_path, response_path)):
        raise RuntimeError("the D: multi-document pass evidence is incomplete")

    seed = json.loads(result_path.read_bytes())
    body = json.loads(request_path.read_bytes())
    answer = json.loads(response_path.read_bytes())
    if not seed.get("passed") or len(seed.get("documents", [])) != 2:
        raise RuntimeError("the two-document seed workload did not pass")
    final_message = answer.get("choices", [{}])[0].get("message")
    prior_branch = seed.get("active_turn", {}).get("branch_id")
    if not isinstance(final_message, dict) or not prior_branch:
        raise RuntimeError("seed response message or continuation branch is missing")

    runner = load_module("phase4_closeout_runner", HERE / "run-phase4-closeout.py")
    multi = load_module("phase4_multidoc_runner", HERE / "run-phase4-multiple-oversized-documents.py")
    setup = runner.Closeout(SimpleNamespace(root=root, ctx=seed["context"], health_timeout=180,
                                            host_tool_fixture=False))
    setup.launch_i = 3
    setup.exchange = 50
    setup.branch = prior_branch
    body["messages"] = list(body["messages"]) + [final_message, {
        "role": "user",
        "content": "After the server restart, restate all five document facts from our completed task. "
                   "Return only the same raw JSON array with each marker, numeric_value, exact_path, and caveat. "
                   "Do not reread the documents or call tools."
    }]
    body["tool_choice"] = "none"

    setup_cache_tokens = int(seed.get("active_turn", {}).get("cached_tokens", 0))
    if setup_cache_tokens <= 0:
        raise RuntimeError("seed did not record the unchanged setup-prefix cache size")
    # The first post-restart request may compact the just-completed turn into a
    # frozen summary. That legitimately changes the suffix after the setup
    # prefix, so require restoration of the measured setup prefix, not an
    # arbitrary 40K tokens from a no-longer-identical rolling prompt.
    expected_reusable_prefix_tokens_min = max(1, setup_cache_tokens - 16)

    output = {"schema": 1, "scope": "new follow-up turn after clean restart on the committed branch",
              "passed": False, "attempt": args.attempt, "branch_id_before_request": prior_branch,
              "seed_result_sha256": sha256(result_path.read_bytes()),
              "seed_request_sha256": sha256(request_path.read_bytes()),
              "context": seed["context"],
              "expected_reusable_prefix_tokens_min": expected_reusable_prefix_tokens_min,
              "seed_setup_cached_tokens": setup_cache_tokens,
              "answer_correction_limit": 2}
    try:
        output["launch"] = setup.launch()
        paths = {marker: pathlib.Path(doc["path"])
                 for doc in seed["documents"] for marker in doc["fact_markers"]}
        source_facts = seed.get("host_recomputed_facts")
        if not isinstance(source_facts, dict) or len(source_facts) != 5:
            raise RuntimeError("seed does not contain the five host-recomputed source facts")
        answer_attempts = []
        branch = prior_branch
        content = ""
        checks = []
        first_response = None
        first_elapsed = None
        for attempt_index in range(3):
            if attempt_index:
                body["messages"].extend([
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": multi.correction_message(source_facts, checks)},
                ])
            request_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            response, headers, elapsed = setup.post("/v1/chat/completions", body, branch,
                    f"multi-document-followup-after-restart-attempt-{attempt_index + 1}", timeout=600)
            if attempt_index == 0:
                first_response, first_elapsed = response, elapsed
            branch, _ = setup.branch_from(headers, branch)
            setup.branch = branch
            message = response.get("choices", [{}])[0].get("message", {})
            content = message.get("content") or ""
            checks = multi.exact_answer_checks(content, source_facts, runner)
            answer_attempts.append({
                "attempt": attempt_index + 1,
                "request_sha256": sha256(request_bytes),
                "response_sha256": sha256(content.encode("utf-8")),
                "response_text": content,
                "request_seconds": elapsed,
                "usage": response.get("usage") or {},
                "exact_answer_checks": checks,
                "valid": all(check.get("pass") for check in checks),
            })
            if all(check.get("pass") for check in checks):
                break
        timings = (first_response or {}).get("timings") or {}
        usage = (first_response or {}).get("usage") or {}
        archive_gets = []
        for marker, value, caveat in multi.FACTS:
            archive_gets.append(setup.search_get(branch, marker,
                                [marker, value, caveat, str(paths[marker])]))
        output["followup"] = {"request_seconds": first_elapsed, "usage": usage, "timings": timings,
                              "branch_id_after_request": branch, "exact_answer_checks": checks,
                              "answer_attempts": answer_attempts,
                              "correction_attempts_used": max(0, len(answer_attempts) - 1),
                              "exact_archive_retrieval": archive_gets,
                              "response_sha256": sha256(content.encode("utf-8")),
                              "tools_sha256": sha256(json.dumps(body.get("tools"), ensure_ascii=False,
                                                                 separators=(",", ":")).encode()),
                              "tools_count": len(body.get("tools", []))}
        output["passed"] = bool(timings.get("cache_source") == "ssd" and
                                timings.get("cache_reason") == "committed" and
                                int(timings.get("cache_n", 0)) >= expected_reusable_prefix_tokens_min and
                                int(timings.get("cache_reprocessed_n", -1)) == int(timings.get("prompt_n", -2)) and
                                all(x.get("pass") for x in checks) and
                                all(x.get("pass") for x in archive_gets))
    except Exception as exc:
        output["error"] = str(exc)[:2000]
    finally:
        try:
            setup.stop()
        except Exception as exc:
            output["server_stop_error"] = str(exc)[:500]
        log = root / "server-4.log"
        if log.is_file():
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            output["cache_log"] = {
                "ssd_restore_count": sum("auto_ssd restored:" in line for line in lines),
                "miss_count": sum("auto_ssd miss:" in line for line in lines),
                "rolling_restores": [line for line in lines if "auto_ssd restored:" in line and "kind=rolling" in line],
                "setup_restores": [line for line in lines if "auto_ssd restored:" in line and "kind=setup" in line],
                "prefix_mismatches": [line for line in lines if '"relationship":"mismatch"' in line],
            }
            setup_capture_tokens = [int(value) for line in lines
                                    for value in re.findall(r"auto_ssd capture:.*kind=setup tokens=(\d+)", line)]
            setup_boundary_tokens = [int(value) for line in lines
                                     for value in re.findall(r'"setup_boundary_tokens":(\d+)', line)]
            setup_ceiling = setup_cache_tokens + 16
            output["cache_log"].update({
                "setup_capture_tokens": setup_capture_tokens,
                "setup_boundary_tokens_observed": setup_boundary_tokens,
                "setup_boundary_ceiling_tokens": setup_ceiling,
                "setup_boundary_stable": bool(setup_capture_tokens and setup_boundary_tokens and
                                               max(setup_capture_tokens + setup_boundary_tokens) <= setup_ceiling),
            })
            output["passed"] = bool(output.get("passed") and
                                    output["cache_log"].get("ssd_restore_count", 0) >= 1 and
                                    output["cache_log"].get("miss_count", 0) == 0 and
                                    output["cache_log"].get("setup_boundary_stable"))
        target = root / f"post-restart-{args.attempt}.json"
        raw = (json.dumps(output, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        temp = target.with_suffix(".json.tmp")
        temp.write_bytes(raw)
        if temp.read_bytes() != raw:
            raise RuntimeError("follow-up restart evidence failed byte verification")
        json.loads(temp.read_bytes().decode("utf-8"))
        temp.replace(target)
        if target.read_bytes() != raw:
            raise RuntimeError("follow-up restart evidence changed during publication")
        print(json.dumps({"event": "complete", "passed": output.get("passed", False),
                          "path": str(target), "error": output.get("error"),
                          "cache_n": (output.get("followup", {}).get("timings", {}).get("cache_n")),
                          "cache_source": (output.get("followup", {}).get("timings", {}).get("cache_source"))},
                         ensure_ascii=False), flush=True)
    return 0 if output.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
