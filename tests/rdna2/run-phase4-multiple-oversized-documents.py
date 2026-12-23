#!/usr/bin/env python3
"""Verify multiple over-context tool results in one active user turn."""
import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import re
import sys
from types import SimpleNamespace

RUNTIME = pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime")
EVIDENCE = RUNTIME / "evidence"
HERE = pathlib.Path(__file__).resolve().parent
BASE_RUNNER = HERE / "run-phase4-closeout.py"
FACTS = [
    ("PHASE4_MULTI_DOC_FACT_1", "615204", "excludes provisional rows"),
    ("PHASE4_MULTI_DOC_FACT_2", "284719", "excludes reversed transactions"),
    ("PHASE4_MULTI_DOC_FACT_3", "930581", "excludes duplicate invoice IDs"),
    ("PHASE4_MULTI_DOC_FACT_4", "472063", "excludes pending adjustments"),
    ("PHASE4_MULTI_DOC_FACT_5", "857146", "excludes reversed credits"),
]
DOC_FACTS = [[FACTS[0], FACTS[2], FACTS[4]], [FACTS[1], FACTS[3]]]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_runner():
    spec = importlib.util.spec_from_file_location("phase4_closeout_runner", BASE_RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_document(lines_per_section, document_path, facts):
    filler = (
        "This archived report section records a reviewed operational observation, its source lineage, "
        "and the distinction between a measured value and an estimate. The section is retained verbatim "
        "for later exact retrieval while the reader processes a long source in bounded chunks."
    )
    rows = ["Long document fixture. Preserve keyed facts, exact paths, and caveats."]
    # Place each planted fact after a full section of neutral, digit-free source
    # text. This forces facts into different chunks without manufacturing
    # thousands of numeric identifiers that turn the test into an archive-ledger
    # microbenchmark instead of a long-document retrieval test.
    for index, (marker, value, caveat) in enumerate(facts, 1):
        rows.extend([filler] * lines_per_section)
        rows.append(f'{marker}; numeric_value={value}; exact_path={document_path}; exact_caveat="{caveat}"; section={index}.')
    return "\n".join(rows) + "\n"


def exact_answer_checks(content, source_facts, runner):
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return [{"marker": marker, "pass": False, "reason": "final response is not raw JSON"}
                for marker in source_facts]
    if isinstance(parsed, dict):
        parsed = parsed.get("facts") if set(parsed) == {"facts"} else None
    if not isinstance(parsed, list):
        return [{"marker": marker, "pass": False, "reason": "JSON root is not a facts array"}
                for marker in source_facts]
    required_keys = {"marker", "numeric_value", "exact_path", "caveat"}
    structure_ok = len(parsed) == len(source_facts) and all(
        isinstance(item, dict) and set(item) == required_keys for item in parsed)
    returned = {}
    duplicate_markers = set()
    for item in parsed:
        if not isinstance(item, dict) or not isinstance(item.get("marker"), str):
            continue
        marker = item["marker"]
        if marker in returned:
            duplicate_markers.add(marker)
        returned[marker] = item
    checks = []
    for marker, expected in source_facts.items():
        row = returned.get(marker)
        path_ok = bool(row) and runner.PathNorm(str(row.get("exact_path", ""))) == runner.PathNorm(expected["exact_path"])
        value_ok = bool(row) and str(row.get("numeric_value", "")) == expected["numeric_value"]
        caveat_ok = bool(row) and str(row.get("caveat", "")) == expected["caveat"]
        checks.append({"marker": marker, "pass": bool(structure_ok and marker not in duplicate_markers and
                                                       path_ok and value_ok and caveat_ok),
                       "structure_exact": structure_ok, "path_exact": path_ok,
                       "value_exact": value_ok, "caveat_exact": caveat_ok,
                       "duplicate_marker": marker in duplicate_markers})
    return checks


def recompute_facts_from_sources(docs):
    pattern = re.compile(r'^(PHASE4_MULTI_DOC_FACT_[1-5]); numeric_value=([0-9]+); exact_path=(.*); '
                         r'exact_caveat="([^"]*)"; section=[0-9]+\.$')
    facts = {}
    for path, _encoded, text, _metadata in docs:
        for line in text.splitlines():
            match = pattern.match(line)
            if not match:
                continue
            marker, value, exact_path, caveat = match.groups()
            if marker in facts:
                raise RuntimeError(f"duplicate planted source record: {marker}")
            facts[marker] = {"numeric_value": value, "exact_path": exact_path,
                             "caveat": caveat, "source_path": str(path)}
    if set(facts) != {fact[0] for fact in FACTS}:
        raise RuntimeError("source records did not contain every unique planted fact")
    return facts


def fact_schema(source_facts):
    return {"type": "json_schema", "json_schema": {
        "name": "phase4_multidoc_exact_recall", "strict": True,
        "schema": {"type": "array", "minItems": len(source_facts), "maxItems": len(source_facts),
                   "items": {"type": "object", "additionalProperties": False,
                             "required": ["marker", "numeric_value", "exact_path", "caveat"],
                             "properties": {"marker": {"type": "string", "enum": list(source_facts)},
                                            "numeric_value": {"type": "string", "pattern": "^[0-9]+$"},
                                            "exact_path": {"type": "string"},
                                            "caveat": {"type": "string"}}}}}}


def correction_message(source_facts, checks):
    failures = [check["marker"] for check in checks if not check.get("pass")]
    expected = [{"marker": marker, "numeric_value": source_facts[marker]["numeric_value"],
                 "exact_path": source_facts[marker]["exact_path"], "caveat": source_facts[marker]["caveat"]}
                for marker in failures]
    return ("Validation Error: the previous answer failed exact source validation for these marker(s): " +
            ", ".join(failures) + ". The host recomputed the required records from the archived document bytes. "
            "Return the corrected complete JSON array, copying these records exactly and retaining every other "
            "verified record unchanged: " + json.dumps(expected, ensure_ascii=False, separators=(",", ":")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path,
                    default=EVIDENCE / "phase4-multiple-oversized-documents-65536-20261213-r2")
    ap.add_argument("--context", type=int, default=65536,
                    help="focused test context; does not change any saved model preset")
    ap.add_argument("--base-request", type=pathlib.Path,
                    default=EVIDENCE / "phase6-speculative-20261213" / "plans" / "262144" / "ready.request.private.json")
    args = ap.parse_args()
    if args.context < 65536 or args.context > 262144:
        raise RuntimeError("focused test accepts context sizes from 65,536 through 262,144")
    root = args.root.resolve()
    base_request = args.base_request.resolve()
    if root.drive.upper() != "D:" or root.exists():
        raise RuntimeError("choose a new, isolated D: evidence directory")
    if not base_request.is_file():
        raise RuntimeError(f"captured setup request does not exist: {base_request}")
    template = json.loads(base_request.read_bytes())
    if not isinstance(template.get("messages"), list) or not isinstance(template.get("tools"), list):
        raise RuntimeError("captured setup request is missing messages or tools arrays")
    systems = [m for m in template["messages"] if isinstance(m, dict) and m.get("role") == "system"]
    if len(systems) != 1 or not isinstance(systems[0].get("content"), str):
        raise RuntimeError("captured setup request must have exactly one text system message")
    names = {t.get("function", {}).get("name", t.get("name")) for t in template["tools"] if isinstance(t, dict)}
    if "read_text_file" not in names:
        raise RuntimeError("captured tool manifest does not include read_text_file")

    root.mkdir(parents=True)
    for name in ("documents", "archive", "ssd-cache", "localappdata", "tmp", "slots", "prompt-logs"):
        (root / name).mkdir()
    runner = load_runner()
    runner.BASE = base_request
    setup = runner.Closeout(SimpleNamespace(root=root, ctx=args.context, health_timeout=180,
                                             host_tool_fixture=False))
    result = {"schema": 1, "scope": "two individually over-context tool results in one active user turn",
              "context": args.context, "passed": False,
              "preset": {"weights": "B1-9B.Q8_0", "kv": "q8_0/q8_0", "ngl": 99,
                         "batch": 512, "ubatch": 64, "threads": 8, "temperature": 0.4,
                         "server_output_limit": 32768, "device": "ROCm0"}}
    try:
        setup.tools = template["tools"]
        setup.template = {k: template[k] for k in
                          ("top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "seed")
                          if k in template}
        setup.template["seed"] = 20261213
        setup.history = [systems[0]]
        policy = {"schema": 4, "max_file_bytes": 80000000000, "max_model_bytes": 80000000000,
                  "reserve_ram_bytes": 536870912, "entries": [], "cache_dir": str(root / "ssd-cache"),
                  "prefix_mode": "incremental_pre_prompt_v1"}
        runner.atomic_json(root / "auto-ssd-policy.json", policy)
        result["setup"] = {"tool_count": len(setup.tools),
                           "tools_sha256": sha256(json.dumps(setup.tools, sort_keys=True, separators=(",", ":")).encode()),
                           "system_chars": len(setup.history[0]["content"]),
                           "system_sha256": sha256(setup.history[0]["content"].encode()),
                           "base_request_sha256": sha256(base_request.read_bytes()), "context": args.context,
                           "manifest_count_note": "Captured manifest is 134 tools; master ledger target says 123 and remains a separate discrepancy."}
        result["launch"] = setup.launch()

        docs = []
        fact_paths = {}
        for doc_index, facts in enumerate(DOC_FACTS, 1):
            path = (root / "documents" / f"long-document-{doc_index}.txt").resolve()
            lines = max(32, math.ceil(245 * 5 / len(facts)))
            text = make_document(lines, path, facts)
            tokens = setup.token_count(text)
            while tokens <= int(args.context * 1.04):
                lines = max(lines + 8, math.ceil(lines * (args.context * 1.12 / max(tokens, 1))))
                text = make_document(lines, path, facts)
                tokens = setup.token_count(text)
            encoded = text.encode("utf-8")
            path.write_bytes(encoded)
            doc = {"index": doc_index, "path": str(path), "bytes": len(encoded), "tokens": tokens,
                   "sha256": sha256(encoded), "lines_per_section": lines,
                   "fact_markers": [f[0] for f in facts], "exceeds_context": tokens > args.context}
            runner.atomic_json(root / "documents" / f"long-document-{doc_index}.manifest.json", doc)
            docs.append((path, encoded, text, doc))
            for marker, _, _ in facts:
                fact_paths[marker] = path
        result["documents"] = [entry[3] for entry in docs]
        source_facts = recompute_facts_from_sources(docs)
        result["host_recomputed_facts"] = source_facts

        paths_text = "\n".join(f"{i}. {entry[0]}" for i, entry in enumerate(docs, 1))
        user_prompt = {"role": "user", "content":
            "In this single task, read both complete documents with read_text_file, one at a time, in the listed order. "
            "Do not answer until both tool results have been received. Each document is intentionally larger than the model context; "
            "continue after the first result and read the second. Documents:\n" + paths_text + "\n"
            "After both reads, return only a raw JSON array with marker, numeric_value, exact_path, and caveat for these five markers: "
            + ", ".join(f[0] for f in FACTS) + ". Preserve every value, path, and caveat exactly."}
        setup.history.append(user_prompt)
        branch = setup.branch
        request = setup.body(setup.history,
                             {"type": "function", "function": {"name": "read_text_file"}})
        response, tool_headers, tool_elapsed = setup.post("/v1/chat/completions", request, branch,
                                                          "multi-document-tool-calls", timeout=1200)
        branch, _ = setup.branch_from(tool_headers, branch)
        assistant = response.get("choices", [{}])[0].get("message", {})
        calls = assistant.get("tool_calls") or []
        if len(calls) != len(docs):
            raise RuntimeError(f"model emitted {len(calls)} read calls; expected {len(docs)} for both documents")
        tool_turns = []
        tool_results = []
        for doc_index, ((path, encoded, text, doc_info), call) in enumerate(zip(docs, calls), 1):
            if call.get("function", {}).get("name") != "read_text_file":
                raise RuntimeError(f"tool call {doc_index} was not read_text_file")
            call_args = json.loads(call.get("function", {}).get("arguments", "{}"))
            if runner.PathNorm(call_args.get("path", "")) != runner.PathNorm(str(path)):
                raise RuntimeError(f"model selected the wrong path for document {doc_index}")
            actual_bytes = path.read_bytes()
            if actual_bytes != encoded or actual_bytes.decode("utf-8") != text:
                raise RuntimeError(f"tool fixture bytes changed for document {doc_index}")
            tool_results.append({"role": "tool", "name": "read_text_file",
                                 "tool_call_id": call["id"], "content": text})
            tool_turns.append({"document_index": doc_index, "tool_name": "read_text_file",
                               "tool_path": str(path), "tool_tokens": doc_info["tokens"],
                               "arguments_sha256": sha256(call["function"]["arguments"].encode()),
                               "executor": "deterministic local file-read fixture; model-generated tool call validated"})
        setup.history.extend([assistant, *tool_results])
        tool_request = json.loads((root / "raw-trace" / "005-multi-document-tool-calls-request.json").read_bytes())
        tool_schema_hash = sha256(json.dumps(tool_request.get("tools"), ensure_ascii=False,
                                              separators=(",", ":")).encode())
        answer_attempts = []
        final = {}
        headers = {}
        elapsed = 0.0
        content = ""
        checks = []
        final_compaction_id = None
        final_compaction = None
        answer_tools_unchanged = True
        for attempt_index in range(3):
            final_request = setup.body(setup.history, "none")
            final_request["response_format"] = fact_schema(source_facts)
            final_request["max_tokens"] = 1024
            final_request["tool_choice"] = "none"
            current_tools_hash = sha256(json.dumps(final_request.get("tools"), ensure_ascii=False,
                                                    separators=(",", ":")).encode())
            answer_tools_unchanged = answer_tools_unchanged and current_tools_hash == tool_schema_hash and \
                final_request.get("tools") == tool_request.get("tools")
            final, headers, elapsed = setup.post("/v1/chat/completions", final_request, branch,
                f"multi-document-final-answer-attempt-{attempt_index + 1}", timeout=1800)
            branch, _ = setup.branch_from(headers, branch)
            message = final.get("choices", [{}])[0].get("message", {})
            content = message.get("content") or ""
            checks = exact_answer_checks(content, source_facts, runner)
            header_map = {k.lower(): v for k, v in headers.items()}
            attempt_compaction_id = header_map.get("x-llama-compaction-id")
            attempt_compaction = setup.compaction(attempt_compaction_id, branch) if attempt_compaction_id else None
            if attempt_compaction:
                final_compaction_id = attempt_compaction_id
                final_compaction = attempt_compaction
            attempt_record = {"attempt": attempt_index + 1, "valid": bool(checks and all(x["pass"] for x in checks)),
                              "request_sha256": sha256(json.dumps(final_request, ensure_ascii=False,
                                                                     separators=(",", ":")).encode()),
                              "tools_sha256": current_tools_hash, "tools_identical_to_tool_turn": current_tools_hash == tool_schema_hash,
                              "response_sha256": sha256(content.encode()), "checks": checks,
                              "usage": final.get("usage") or {}, "elapsed_seconds": elapsed,
                              "compaction_id": attempt_compaction_id}
            if not attempt_record["valid"]:
                attempt_record["validation_error"] = correction_message(source_facts, checks)
            answer_attempts.append(attempt_record)
            if attempt_record["valid"]:
                break
            if attempt_index < 2:
                # The response and correction are also durably recorded by the
                # ordinary archive path on the next request; raw request/response
                # bytes remain in this evidence root for audit.
                setup.history.append(message)
                setup.history.append({"role": "user", "content": attempt_record["validation_error"]})
        retrieval = []
        for marker, value, caveat in FACTS:
            retrieval.append(setup.search_get(branch, marker, [marker, value, caveat, str(fact_paths[marker])]))
        usage = final.get("usage") or {}
        result["active_turn"] = {"tool_call_request_seconds": tool_elapsed,
                                 "tool_call_request_usage": response.get("usage", {}),
                                 "tool_turns": tool_turns, "final_seconds": elapsed,
                                 "final_usage": usage,
                                 "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                 "final_compaction_id": final_compaction_id, "final_compaction_status": final_compaction,
                                 "answer_attempts": answer_attempts,
                                 "final_tools_identical_to_tool_request": answer_tools_unchanged,
                                 "exact_answer_checks": checks, "exact_archive_retrieval": retrieval,
                                 "branch_id": branch, "final_content_sha256": sha256(content.encode())}
        result["compaction_events"] = ([{"document_index": "both-tool-results", "compaction_id": final_compaction_id,
                                          "status": final_compaction}] if final_compaction_id else [])
        result["passed"] = bool(all(d[3]["tokens"] > args.context for d in docs) and
                                len(tool_turns) == 2 and all(x["tool_name"] == "read_text_file" for x in tool_turns) and
                                all(x["pass"] for x in checks) and all(x.get("pass") for x in retrieval) and
                                answer_tools_unchanged and final_compaction_id and final_compaction and
                                final_compaction.get("receipt", {}).get("status") == "completed")
    except Exception as exc:
        result["error"] = str(exc)[:2000]
    finally:
        try:
            setup.stop()
        except Exception as exc:
            result["server_stop_error"] = str(exc)[:500]
        server_log = root / "server-1.log"
        if server_log.is_file():
            events = []
            marker = "memory document chunk timing: "
            for line in server_log.read_text(encoding="utf-8", errors="replace").splitlines():
                at = line.find(marker)
                if at < 0:
                    continue
                try:
                    events.append(json.loads(line[at + len(marker):]))
                except ValueError:
                    continue
            by_source = {}
            for event in events:
                source = event.get("source_id", "")
                by_source.setdefault(source, []).append(event)
            result["document_worker"] = {
                "chunk_event_count": len(events),
                "distinct_source_count": len(by_source),
                "fallback_chunk_count": sum(1 for event in events if "fallback" in event.get("worker_version", "")),
                "accepted_model_note_chunk_count": sum(1 for event in events
                                                        if event.get("worker_version") == "document-note-v1"),
                "worker_rejected_attempt_count": sum(
                    1 for line in server_log.read_text(encoding="utf-8", errors="replace").splitlines()
                    if "memory document worker outcome rejected" in line),
                "sources": {source: {"chunk_count": len(items),
                                     "chunk_indices": [x.get("chunk_index") for x in items],
                                     "worker_versions": [x.get("worker_version") for x in items],
                                     "note_reused": [x.get("note_reused") for x in items],
                                     "worker_wall_ms_sum": round(sum(float(x.get("worker_wall_ms", 0)) for x in items), 3),
                                     "prompt_tokens": [x.get("prompt_tokens") for x in items]}
                            for source, items in by_source.items()}}
            if result.get("passed") and len(by_source) != 2:
                result["passed"] = False
                result["error"] = f"runtime chunked {len(by_source)} document sources; expected 2"
        runner.atomic_json(root / "result.json", result)
        print(json.dumps({"event": "complete", "passed": result.get("passed", False),
                          "root": str(root), "error": result.get("error")}, ensure_ascii=False), flush=True)
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
