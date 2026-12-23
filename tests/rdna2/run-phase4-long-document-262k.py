#!/usr/bin/env python3
"""Exercise an over-context file result during an active tool turn at the B1 262K preset."""
import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import sys
from types import SimpleNamespace

RUNTIME = pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime")
EVIDENCE = RUNTIME / "evidence"
HERE = pathlib.Path(__file__).resolve().parent
BASE_RUNNER = HERE / "run-phase4-closeout.py"
CONTEXT = 262144
FACTS = [
    ("PHASE4_LONGDOC_FACT_1", "741206", "excludes provisional rows"),
    ("PHASE4_LONGDOC_FACT_2", "582941", "excludes reversed transactions"),
    ("PHASE4_LONGDOC_FACT_3", "931508", "excludes duplicate invoice IDs"),
    ("PHASE4_LONGDOC_FACT_4", "406273", "excludes pending adjustments"),
    ("PHASE4_LONGDOC_FACT_5", "815694", "excludes reversed credits"),
]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_runner():
    spec = importlib.util.spec_from_file_location("phase4_closeout_runner", BASE_RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_document(lines_per_section, document_path):
    fillers = (
        "This archived report section records a reviewed operational observation, its source lineage, "
        "and the distinction between a measured value and an estimate. The section is retained verbatim "
        "for later exact retrieval; repeated narrative is included only to exercise bounded document handling."
    )
    rows = ["Long document compaction fixture. Preserve the five keyed facts and their caveats exactly."]
    for index, (marker, value, caveat) in enumerate(FACTS, 1):
        rows.append(f'{marker}; numeric_value={value}; exact_path={document_path}; exact_caveat="{caveat}"; section={index}.')
        for line in range(lines_per_section):
            rows.append(f"Section {index} record {line:06d}: {fillers}")
    return "\n".join(rows) + "\n"


def answer_checks(content, document_path):
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return [{"marker": f[0], "pass": False, "reason": "final response is not raw JSON"} for f in FACTS]
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return [{"marker": f[0], "pass": False, "reason": "JSON root is not an array"} for f in FACTS]
    checks = []
    for marker, value, caveat in FACTS:
        row = next((item for item in parsed if isinstance(item, dict) and item.get("marker") == marker), None)
        actual_path = str(row.get("exact_path", "")) if row else ""
        path_ok = pathlib.Path(actual_path).resolve() == document_path.resolve() if actual_path else False
        value_ok = str(row.get("numeric_value", row.get("exact_value", ""))) == value if row else False
        caveat_ok = str(row.get("caveat", row.get("exact_caveat", ""))).rstrip(".") == caveat if row else False
        checks.append({"marker": marker, "pass": bool(row and path_ok and value_ok and caveat_ok),
                       "path_exact": path_ok, "value_exact": value_ok, "caveat_exact": caveat_ok})
    return checks


def main():
    global CONTEXT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path,
                    default=EVIDENCE / "phase4-long-document-262k-20261213")
    ap.add_argument("--context", type=int, default=CONTEXT,
                    help="isolated test context; does not modify saved presets")
    ap.add_argument("--base-request", type=pathlib.Path,
                    default=BASE_RUNNER.parent / "missing-threshold85-request.json",
                    help="captured OpenAI-compatible request containing the active full system prompt and tools")
    args = ap.parse_args()
    if args.context < 65536 or args.context > 262144:
        raise RuntimeError("this focused test accepts context sizes from 65,536 through 262,144")
    CONTEXT = args.context
    root = args.root.resolve()
    base_request = args.base_request.resolve()
    if not base_request.is_file():
        raise RuntimeError(f"captured setup request does not exist: {base_request}")
    template = json.loads(base_request.read_bytes())
    if not isinstance(template.get("messages"), list) or not isinstance(template.get("tools"), list):
        raise RuntimeError("captured setup request is missing messages or tools arrays")
    system_messages = [message for message in template["messages"]
                       if isinstance(message, dict) and message.get("role") == "system"]
    if len(system_messages) != 1 or not isinstance(system_messages[0].get("content"), str):
        raise RuntimeError("captured setup request must contain exactly one text system message")
    tool_names = {tool.get("function", {}).get("name", tool.get("name"))
                  for tool in template["tools"] if isinstance(tool, dict)}
    if "read_text_file" not in tool_names:
        raise RuntimeError("captured tool manifest does not include read_text_file")
    if root.drive.upper() != "D:" or root.exists():
        raise RuntimeError("choose a new, isolated D: evidence directory")
    root.mkdir(parents=True)
    for name in ("documents", "archive", "ssd-cache", "localappdata", "tmp", "slots", "prompt-logs"):
        (root / name).mkdir()

    runner = load_runner()
    runner.BASE = base_request
    setup = runner.Closeout(SimpleNamespace(root=root, ctx=CONTEXT, health_timeout=180,
                                            host_tool_fixture=False))
    result = {"schema": 1, "scope": "single over-context document returned by a tool during an active turn",
              "context": CONTEXT, "preset": {"weights": "B1-9B.Q8_0", "kv": "q8_0/q8_0",
              "ngl": 99, "batch": 512, "ubatch": 64, "threads": 8, "temperature": 0.4,
              "server_output_limit": 32768, "device": "ROCm0"}, "passed": False}
    try:
        setup.tools = template["tools"]
        setup.template = {key: template[key] for key in
                          ("top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "seed")
                          if key in template}
        setup.template["seed"] = 20261213
        setup.history = [next(message for message in template["messages"] if message.get("role") == "system")]
        policy = {"schema": 4, "max_file_bytes": 80000000000, "max_model_bytes": 80000000000,
                  "reserve_ram_bytes": 536870912, "entries": [], "cache_dir": str(root / "ssd-cache"),
                  "prefix_mode": "incremental_pre_prompt_v1"}
        runner.atomic_json(root / "auto-ssd-policy.json", policy)
        tools_hash = sha256_bytes(json.dumps(setup.tools, sort_keys=True, separators=(",", ":")).encode())
        result["setup"] = {"tool_count": len(setup.tools), "tools_sha256": tools_hash,
                           "system_chars": len(setup.history[0]["content"]),
                           "system_sha256": sha256_bytes(setup.history[0]["content"].encode()),
                           "base_request_path": str(base_request),
                           "base_request_sha256": sha256_bytes(base_request.read_bytes()),
                           "context": CONTEXT, "output_override_isolated_to_probe": 512}

        launch = setup.launch()
        result["launch"] = launch

        document_path = (root / "documents" / "long-document.txt").resolve()
        # Keep the test just beyond its selected context so it proves overflow
        # handling without turning the focused check into a multi-million-token
        # throughput run.
        lines_per_section = max(24, math.ceil(1500 * (CONTEXT * 1.12 / 450189)))
        text = make_document(lines_per_section, document_path)
        tokens = setup.token_count(text)
        if tokens <= CONTEXT:
            lines_per_section = math.ceil(lines_per_section * (CONTEXT * 1.12 / max(tokens, 1)))
            text = make_document(lines_per_section, document_path)
            tokens = setup.token_count(text)
        encoded = text.encode("utf-8")
        document_path.write_bytes(encoded)
        result["document"] = {"path": str(document_path), "bytes": len(encoded),
                              "tokens": tokens, "sha256": sha256_bytes(encoded),
                              "exceeds_context": tokens > CONTEXT, "lines_per_section": lines_per_section}

        user_prompt = {"role": "user", "content":
            f"Read the complete document at {document_path} using read_text_file. "
            "Return all five markers PHASE4_LONGDOC_FACT_1, PHASE4_LONGDOC_FACT_2, PHASE4_LONGDOC_FACT_3, "
            "PHASE4_LONGDOC_FACT_4, and PHASE4_LONGDOC_FACT_5. "
            "After the tool result, return only a JSON array with marker, numeric_value, exact_path, and caveat "
            "for all five PHASE4_LONGDOC_FACT entries. Preserve every value and caveat exactly."}
        request = setup.body(setup.history + [user_prompt],
                             {"type": "function", "function": {"name": "read_text_file"}})
        first, first_headers, first_elapsed = setup.post("/v1/chat/completions", request, setup.branch,
                                                        "long-document-tool-call", timeout=600)
        branch, _ = setup.branch_from(first_headers, setup.branch)
        assistant = first.get("choices", [{}])[0].get("message", {})
        calls = assistant.get("tool_calls") or []
        if len(calls) != 1 or calls[0].get("function", {}).get("name") != "read_text_file":
            raise RuntimeError("model did not make the required read_text_file tool call")
        call = calls[0]
        call_args = json.loads(call.get("function", {}).get("arguments", "{}"))
        if runner.PathNorm(call_args.get("path", "")) != runner.PathNorm(str(document_path)):
            raise RuntimeError("model selected a different path than the planted document")
        actual = document_path.read_text(encoding="utf-8")
        if actual.encode("utf-8") != encoded:
            raise RuntimeError("tool result bytes changed after archive source was written")
        setup.history.extend([user_prompt, assistant,
                              {"role": "tool", "name": "read_text_file", "tool_call_id": call["id"],
                               "content": actual}])

        final, final_headers, final_elapsed = setup.post("/v1/chat/completions", setup.body(setup.history),
                                                        branch, "long-document-midturn-compaction", timeout=1800)
        branch, _ = setup.branch_from(final_headers, branch)
        message = final.get("choices", [{}])[0].get("message", {})
        content = message.get("content") or ""
        response_headers = {key.lower(): value for key, value in final_headers.items()}
        compaction_id = response_headers.get("x-llama-compaction-id")
        checks = answer_checks(content, document_path)
        usage = final.get("usage") or {}
        compaction_status = setup.compaction(compaction_id, branch) if compaction_id else None
        retrieval = [setup.search_get(branch, marker, [marker, value, caveat, str(document_path)])
                     for marker, value, caveat in FACTS]
        result["active_turn"] = {"tool_call_name": call["function"]["name"],
                                 "tool_call_arguments_sha256": sha256_bytes(call["function"]["arguments"].encode()),
                                 "first_request_seconds": first_elapsed,
                                 "completion_seconds": final_elapsed,
                                 "compaction_id": compaction_id,
                                 "compaction_status": compaction_status,
                                 "usage": usage,
                                 "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                 "exact_answer_checks": checks,
                                 "exact_archive_retrieval": retrieval,
                                 "branch_id": branch}
        result["passed"] = bool(tokens > CONTEXT and compaction_id and compaction_status and
                                compaction_status.get("receipt", {}).get("status") == "completed" and
                                all(item["pass"] for item in checks) and all(item.get("pass") for item in retrieval))
    except Exception as exc:
        result["error"] = str(exc)[:1500]
    finally:
        try:
            setup.stop()
        except Exception as exc:
            result["server_stop_error"] = str(exc)[:500]
        runner.atomic_json(root / "result.json", result)
        print(json.dumps({"event": "complete", "passed": result.get("passed", False),
                          "root": str(root), "error": result.get("error")}, ensure_ascii=False), flush=True)
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
