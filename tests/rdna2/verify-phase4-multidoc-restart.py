#!/usr/bin/env python3
"""Replay the completed multi-document prompt after a clean server restart."""
import argparse
import hashlib
import importlib.util
import json
import pathlib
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
    ap.add_argument("--attempt", default="correct-branch",
                    help="unique evidence suffix for this restart replay")
    args = ap.parse_args()
    root = args.root.resolve()
    result_path = root / "result.json"
    request_path = root / "raw-trace" / "004-multi-document-midturn-compaction-and-final-answer-request.json"
    response_path = root / "raw-trace" / "004-multi-document-midturn-compaction-and-final-answer-response.bin"
    if root.drive.upper() != "D:" or not result_path.is_file() or not request_path.is_file() or not response_path.is_file():
        raise RuntimeError("the D: multi-document pass evidence is incomplete")

    original = json.loads(result_path.read_bytes())
    request = json.loads(request_path.read_bytes())
    original_response = json.loads(response_path.read_bytes())
    prior_metadata_path = root / "raw-trace" / "003-multi-document-tool-calls-metadata.json"
    if not original.get("passed") or len(original.get("documents", [])) != 2:
        raise RuntimeError("the saved two-document test did not pass")
    if len(request.get("messages", [])) < 4 or not isinstance(request.get("tools"), list):
        raise RuntimeError("saved final request lacks its transcript or tool schema")
    if not prior_metadata_path.is_file():
        raise RuntimeError("missing pre-final-turn response metadata for branch identity")
    prior_metadata = json.loads(prior_metadata_path.read_bytes())
    prior_headers = {str(k).lower(): v for k, v in prior_metadata.get("response_headers", {}).items()}
    input_branch = prior_headers.get("x-llama-branch-id")
    if not input_branch:
        raise RuntimeError("the response immediately before the saved final request has no branch ID")

    runner = load_module("phase4_closeout_runner", HERE / "run-phase4-closeout.py")
    multi = load_module("phase4_multidoc_runner", HERE / "run-phase4-multiple-oversized-documents.py")
    launch_record = original["launch"]
    for path, expected_hash in launch_record["sha256"].items():
        model_path = pathlib.Path(path)
        if not model_path.is_file() or runner.sha256_file(model_path).lower() != expected_hash.lower():
            raise RuntimeError(f"restart candidate identity changed: {path}")

    setup = runner.Closeout(SimpleNamespace(root=root, ctx=original["context"], health_timeout=180,
                                            host_tool_fixture=False))
    # Keep the mis-branch diagnostic intact; this corrected replay gets new log/trace IDs.
    setup.launch_i = 2
    setup.exchange = 30
    branch = input_branch
    setup.branch = input_branch
    output = {"schema": 1, "scope": "identical two-document final request after clean llama-server restart",
              "passed": False, "previous_result_sha256": sha256(result_path.read_bytes()),
              "replayed_request_sha256": sha256(request_path.read_bytes()), "context": original["context"],
              "input_branch_id": input_branch,
              "input_branch_source": "X-Llama-Branch-Id from response 003, immediately before saved request 004",
              "seed_output_branch_id": original.get("active_turn", {}).get("branch_id"),
              "attempt": args.attempt}
    try:
        output["launch"] = setup.launch()
        response, headers, elapsed = setup.post("/v1/chat/completions", request, branch,
                                                "multi-document-post-restart-replay", timeout=1800)
        branch, _ = setup.branch_from(headers, branch)
        message = response.get("choices", [{}])[0].get("message", {})
        content = message.get("content") or ""
        response_headers = {k.lower(): v for k, v in headers.items()}
        fact_paths = {marker: pathlib.Path(doc["path"])
                      for doc in original["documents"] for marker in doc["fact_markers"]}
        checks = multi.exact_answer_checks(content, fact_paths, runner)
        timings = response.get("timings") or {}
        usage = response.get("usage") or {}
        archive_gets = []
        for marker, value, caveat in multi.FACTS:
            archive_gets.append(setup.search_get(branch, marker,
                                [marker, value, caveat, str(fact_paths[marker])]))
        receipt_id = response_headers.get("x-llama-compaction-id")
        receipt = setup.compaction(receipt_id, branch) if receipt_id else None
        output["replay"] = {"request_seconds": elapsed, "usage": usage, "timings": timings,
                            "branch_id": branch, "compaction_id": receipt_id,
                            "compaction_status": receipt, "exact_answer_checks": checks,
                            "exact_archive_retrieval": archive_gets,
                            "response_sha256": sha256(content.encode("utf-8")),
                            "same_visible_answer_as_seed": content == (original_response.get("choices", [{}])[0]
                                                                         .get("message", {}).get("content") or "")}
        output["passed"] = bool(timings.get("cache_source") == "ssd" and
                                int(timings.get("cache_n", 0)) > 0 and
                                all(x.get("pass") for x in checks) and
                                all(x.get("pass") for x in archive_gets))
    except Exception as exc:
        output["error"] = str(exc)[:2000]
    finally:
        try:
            setup.stop()
        except Exception as exc:
            output["server_stop_error"] = str(exc)[:500]
        log = root / "server-2.log"
        if log.is_file():
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            restores = [line for line in lines if "auto_ssd restored:" in line]
            misses = [line for line in lines if "auto_ssd miss:" in line]
            output["cache_log"] = {"ssd_restore_count": len(restores), "miss_count": len(misses),
                                   "ssd_restores": restores, "misses": misses}
            if output.get("passed") and not restores:
                output["passed"] = False
                output["error"] = "API timing reported SSD but server log had no committed restore event"
        raw = (json.dumps(output, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        target = root / f"post-restart-{args.attempt}.json"
        temp = target.with_suffix(".json.tmp")
        temp.write_bytes(raw)
        if temp.read_bytes() != raw:
            raise RuntimeError("post-restart evidence failed byte verification")
        json.loads(temp.read_bytes().decode("utf-8"))
        temp.replace(target)
        if target.read_bytes() != raw:
            raise RuntimeError("post-restart evidence changed during publication")
        print(json.dumps({"event": "complete", "passed": output.get("passed", False),
                          "path": str(target), "error": output.get("error")}, ensure_ascii=False), flush=True)
    return 0 if output.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
