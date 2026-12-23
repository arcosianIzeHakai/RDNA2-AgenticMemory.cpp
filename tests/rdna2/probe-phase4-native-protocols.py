#!/usr/bin/env python3
"""Controlled live probes for archive_search/archive_get on protocol adapters.

The script does not start or stop a server. A model request is possible only
with --run-live; default execution performs local schema/prefix preflight.
Raw requests and responses stay in the preserved K D: evidence root.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parents[2]
RUNNER_FILE = REPO / "tests" / "rdna2" / "run-phase4-closeout.py"
K_ROOT = pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase4-closeout-functional-20261212K")
PROFILE = "phase4-closeout-20261212"
CONVERSATION = "phase4-closeout-20261212-live"
BASE = pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase4-current-20261211-141513\live-final-current\threshold85-request.json")


def atomic_json(path, value):
    path = pathlib.Path(path)
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    if tmp.read_bytes() != raw:
        raise RuntimeError(f"evidence byte check failed for {path}")
    json.loads(tmp.read_bytes().decode("utf-8"))
    os.replace(tmp, path)
    if path.read_bytes() != raw:
        raise RuntimeError(f"on-disk evidence byte check failed for {path}")


def load_module(path):
    spec = importlib.util.spec_from_file_location("phase4_closeout_runner", path)
    if not spec or not spec.loader:
        raise RuntimeError(f"cannot import existing closeout helper {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def responses_tools(chat_tools):
    result = []
    for tool in chat_tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise RuntimeError("K tool manifest contains an unsupported non-function schema")
        if set(tool) != {"type", "function"}:
            raise RuntimeError("Responses adapter cannot preserve unexpected top-level tool metadata")
        result.append({"type": "function", **tool["function"]})
    return result


def anthropic_tools(chat_tools):
    result = []
    for tool in chat_tools:
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise RuntimeError("K tool manifest contains an unsupported non-function schema")
        function = tool["function"]
        if set(tool) != {"type", "function"} or not {"name", "description", "parameters"}.issubset(function):
            raise RuntimeError("Anthropic adapter cannot losslessly map a K tool schema")
        if set(function) != {"name", "description", "parameters"}:
            raise RuntimeError("K tool schema has fields without an Anthropic wire equivalent")
        result.append({"name": function["name"], "description": function["description"],
                       "input_schema": function["parameters"]})
    return result


def roundtrip_responses_tools(wire_tools):
    return [{"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
            for tool in wire_tools]


def roundtrip_anthropic_tools(wire_tools):
    return [{"type": "function", "function": {
        "name": tool["name"], "description": tool["description"], "parameters": tool["input_schema"]}}
        for tool in wire_tools]


def response_input(chat_messages):
    items = []
    for message in chat_messages:
        role = message.get("role")
        if role in ("system",):
            continue
        if role in ("user", "developer"):
            items.append({"role": role, "content": message.get("content", "")})
        elif role == "assistant":
            content = message.get("content", "")
            has_message = isinstance(content, str) and bool(content)
            if has_message:
                items.append({"type": "message", "role": "assistant", "content": content})
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                items.append({"type": "function_call", "call_id": call.get("id", ""),
                              "name": function.get("name", ""),
                              "arguments": function.get("arguments", "{}")})
            if not has_message and not message.get("tool_calls"):
                raise RuntimeError("Responses history contains an empty assistant item")
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": message.get("tool_call_id", ""),
                          "output": message.get("content", "")})
        else:
            raise RuntimeError(f"cannot faithfully map K transcript role {role!r} to Responses input")
    return items


def anthropic_messages(chat_messages):
    result = []
    pending_tool_results = []
    for message in chat_messages:
        role = message.get("role")
        if role == "system":
            continue
        if role == "tool":
            pending_tool_results.append({"type": "tool_result",
                "tool_use_id": message.get("tool_call_id", ""), "content": message.get("content", "")})
            continue
        if pending_tool_results:
            result.append({"role": "user", "content": pending_tool_results})
            pending_tool_results = []
        if role == "user":
            result.append({"role": "user", "content": message.get("content", "")})
        elif role == "assistant":
            blocks = []
            content = message.get("content", "")
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                try:
                    arguments = json.loads(function.get("arguments", "{}"))
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("K transcript has malformed tool-call JSON") from exc
                if not isinstance(arguments, dict):
                    raise RuntimeError("K transcript tool call arguments are not an object")
                blocks.append({"type": "tool_use", "id": call.get("id", ""),
                               "name": function.get("name", ""), "input": arguments})
            if blocks:
                result.append({"role": "assistant", "content": blocks})
            elif not content:
                raise RuntimeError("Anthropic history contains an empty assistant item")
        elif role == "developer":
            raise RuntimeError("Anthropic Messages wire format cannot preserve a K developer message here")
        else:
            raise RuntimeError(f"cannot faithfully map K transcript role {role!r} to Anthropic Messages")
    if pending_tool_results:
        result.append({"role": "user", "content": pending_tool_results})
    return result


def _profile_db(root):
    profile_hash = hashlib.sha256(PROFILE.encode("utf-8")).hexdigest()
    db = root / "archive" / profile_hash / "archive.sqlite"
    if not db.is_file():
        raise RuntimeError(f"K archive database missing for profile hash {profile_hash}")
    return db


def _event_source_ids(db_path, branch, kind):
    uri = pathlib.Path(db_path).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=10) as db:
        return [row[0] for row in db.execute(
            "SELECT DISTINCT e.source_id FROM events e JOIN branch_archive_events b ON b.source_id=e.source_id "
            "WHERE b.conversation_id=? AND b.branch_id=? AND e.kind=? ORDER BY e.created_ms DESC",
            (CONVERSATION, branch, kind)).fetchall()]


def _receipt_events(db_path, branch):
    uri = pathlib.Path(db_path).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=10) as db:
        return db.execute(
            "SELECT DISTINCT e.source_id,e.role,e.kind,e.status FROM events e "
            "JOIN branch_archive_events b ON b.source_id=e.source_id "
            "WHERE b.conversation_id=? AND b.branch_id=? AND e.kind='runtime_archive_call_v1'",
            (CONVERSATION, branch)).fetchall()


def receipt_ids(db_path, branch):
    return set(_event_source_ids(db_path, branch, "runtime_archive_call_v1"))


def branch_descends_from(db_path, branch, ancestor):
    """Check stored branch ancestry without inferring it from returned headers."""
    uri = pathlib.Path(db_path).resolve().as_uri() + "?mode=ro"
    seen = set()
    current = branch
    with sqlite3.connect(uri, uri=True, timeout=10) as db:
        while current and current not in seen:
            if current == ancestor:
                return True
            seen.add(current)
            row = db.execute(
                "SELECT parent_branch_id FROM branches WHERE conversation_id=? AND branch_id=?",
                (CONVERSATION, current)).fetchone()
            if not row:
                return False
            current = row[0]
    return False


def get_payload(runner, branch, source_id, label):
    data, _, _ = runner.post("/v1/memory/get", {
        "profile_id": PROFILE, "conversation_id": CONVERSATION,
        "branch_id": branch, "source_id": source_id,
    }, branch, label, 90)
    payload = data.get("payload")
    if not isinstance(payload, dict):
        raise RuntimeError(f"memory/get returned no object payload for {source_id}")
    return payload


def latest_manifest(runner, db_path, branch, label):
    candidates = _event_source_ids(db_path, branch, "chat_prefix_manifest_v3")
    if not candidates:
        raise RuntimeError(f"no durable pinned chat-prefix manifest found on branch {branch}")
    source_id = candidates[0]
    payload = get_payload(runner, branch, source_id, label)
    if payload.get("schema") != 3 or not isinstance(payload.get("static_prefix"), list) or not isinstance(payload.get("tools"), list):
        raise RuntimeError("pinned chat-prefix manifest has an invalid shape")
    return source_id, payload


def validate_manifest_tools(manifest, client_tools, protocol):
    base_names = [tool["function"]["name"] for tool in client_tools]
    if len(base_names) != 134 or len(set(base_names)) != len(base_names):
        raise RuntimeError(f"expected 134 distinct client tools, found {len(base_names)}")
    pinned = manifest["tools"]
    by_name = {tool.get("function", {}).get("name"): tool for tool in pinned
               if isinstance(tool, dict) and isinstance(tool.get("function"), dict)}
    if len(by_name) != len(pinned):
        raise RuntimeError("pinned manifest tool names are missing or duplicated")
    if set(by_name) != set(base_names) | {"archive_search", "archive_get"}:
        raise RuntimeError("pinned manifest does not contain the full K client tool set plus runtime archive tools")
    wire_roundtrip = roundtrip_responses_tools(responses_tools(client_tools)) if protocol == "responses" else roundtrip_anthropic_tools(anthropic_tools(client_tools))
    for normalized in wire_roundtrip:
        name = normalized["function"]["name"]
        if normalized != by_name[name]:
            raise RuntimeError(f"{protocol} conversion would drift the pinned tool schema for {name}")
    return {"client_tool_count": len(base_names), "pinned_tool_count": len(pinned),
            "runtime_tools_present": True, "schema_equal": True}


def response_history(chat_history):
    systems = [message.get("content", "") for message in chat_history if message.get("role") == "system"]
    if len(systems) != 1 or not isinstance(systems[0], str):
        raise RuntimeError("K history must contain exactly one string system prefix")
    return systems[0], response_input(chat_history)


def anthropic_history(chat_history):
    systems = [message.get("content", "") for message in chat_history if message.get("role") == "system"]
    if len(systems) != 1 or not isinstance(systems[0], str):
        raise RuntimeError("K history must contain exactly one string system prefix")
    if systems[0].lower().startswith("x-anthropic-billing-header:"):
        raise RuntimeError("Anthropic adapter rewrites a billing header; refusing private-prefix drift")
    return systems[0], anthropic_messages(chat_history)


def extract_answer(protocol, response):
    text = []
    if protocol == "responses":
        direct = response.get("output_text")
        if isinstance(direct, str) and direct:
            text.append(direct)
        for item in response.get("output", []):
            if item.get("type") == "function_call":
                raise RuntimeError("Responses output exposed an owned tool frame instead of hiding it")
            for block in item.get("content", []) if isinstance(item, dict) else []:
                if block.get("type") == "output_text" and isinstance(block.get("text"), str):
                    text.append(block["text"])
    else:
        for block in response.get("content", []):
            if block.get("type") == "tool_use" and block.get("name") in ("archive_search", "archive_get"):
                raise RuntimeError("Anthropic output exposed an owned tool frame instead of hiding it")
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                text.append(block["text"])
    answer = "\n".join(part for part in text if part).strip()
    if not answer:
        raise RuntimeError(f"{protocol} response has no visible assistant text")
    return answer


def make_body(protocol, runner, history, tool_name, prompt):
    sampling = dict(runner.template)
    seed = sampling.pop("seed", 20261212)
    if protocol == "responses":
        system, items = response_history(history + [{"role": "user", "content": prompt}])
        extra = {k: v for k, v in sampling.items() if k not in ("top_p", "top_k")}
        extra["seed"] = seed
        body = {
            "model": "local-model", "instructions": system, "input": items,
            "tools": responses_tools(runner.tools),
            "tool_choice": {"type": "function", "name": tool_name},
            "temperature": 0.4, "max_output_tokens": 512, "stream": False,
            "extra_params": extra,
        }
        if "top_p" in sampling:
            body["top_p"] = sampling["top_p"]
        if "top_k" in sampling:
            extra["top_k"] = sampling["top_k"]
        return body
    system, messages = anthropic_history(history + [{"role": "user", "content": prompt}])
    extra = {k: v for k, v in sampling.items() if k not in ("top_p", "top_k")}
    extra["seed"] = seed
    body = {
        "model": "local-model", "system": system, "messages": messages,
        "tools": anthropic_tools(runner.tools),
        "tool_choice": {"type": "tool", "name": tool_name},
        "max_tokens": 512, "temperature": 0.4, "stream": False,
        "extra_params": extra,
    }
    if "top_p" in sampling:
        body["top_p"] = sampling["top_p"]
    if "top_k" in sampling:
        body["top_k"] = sampling["top_k"]
    return body


def call_and_verify(runner, db_path, protocol, route, branch, history, name, args, marker, label):
    before_receipts = receipt_ids(db_path, branch)
    prompt = (f"Call {name} exactly once with this exact JSON arguments object: "
              f"{json.dumps(args, ensure_ascii=False, separators=(',', ':'))}. "
              "After its tool result, stop using tools and answer DISPATCH_OK.")
    body = make_body(protocol, runner, history, name, prompt)
    response, headers, elapsed = runner.post(route, body, branch, label, 1800)
    next_branch, choices = runner.branch_from(headers, branch)
    if not next_branch or not any(isinstance(c, dict) and c.get("branch_id") == next_branch for c in choices):
        raise RuntimeError("native response omitted its isolated archive branch receipt")
    answer = extract_answer(protocol, response)
    after_receipts = receipt_ids(db_path, next_branch)
    new_ids = sorted(after_receipts - before_receipts)
    completed_ids = {row[0] for row in _receipt_events(db_path, next_branch)
                     if row[1] == "runtime" and row[2] == "runtime_archive_call_v1" and row[3] == "completed"}
    verified = []
    for index, source_id in enumerate(new_ids):
        payload = get_payload(runner, next_branch, source_id, f"{label}-receipt-{index + 1}")
        call = payload.get("call", {})
        function = call.get("function", {}) if isinstance(call, dict) else {}
        raw_arguments = function.get("arguments", "")
        try:
            parsed_arguments = json.loads(raw_arguments)
        except (TypeError, ValueError):
            parsed_arguments = None
        result = payload.get("result")
        okay = (source_id in completed_ids and payload.get("schema") == 1 and
                payload.get("choice") == 0 and payload.get("round") == 0 and
                call.get("type") == "function" and function.get("name") == name and
                parsed_arguments == args and isinstance(result, dict) and result.get("isError") is not True and
                result.get("conversation_id") == CONVERSATION and result.get("branch_id") == next_branch)
        if okay and name == "archive_search":
            results = result.get("results")
            okay = (isinstance(results, list) and bool(results) and
                    all(isinstance(hit.get("source_id"), str) and hit.get("source_id") for hit in results))
        elif okay and name == "archive_get":
            okay = (result.get("source_id") == args["source_id"] and isinstance(result.get("text"), str) and
                    marker in result.get("text", ""))
        verified.append({"source_id": source_id, "pass": bool(okay), "tool_name": function.get("name"),
                         "arguments": parsed_arguments, "arguments_sha256": hashlib.sha256(
                             raw_arguments.encode("utf-8") if isinstance(raw_arguments, str) else b"").hexdigest(),
                         "result_source_id": (result.get("source_id") if isinstance(result, dict) else None),
                         "result_hit_count": (len(result.get("results", [])) if isinstance(result, dict) and isinstance(result.get("results"), list) else None)})
    if len(verified) != 1 or not verified[0]["pass"]:
        raise RuntimeError(f"expected exactly one durable {name} receipt with exact arguments; found {len(verified)}")
    return {"branch_before": branch, "branch_after": next_branch, "elapsed_seconds": round(elapsed, 4),
            "visible_answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
            "receipt": verified[0], "new_receipt_ids": new_ids, "prompt": prompt}, next_branch, answer


def run_protocol(runner, db_path, protocol, history, start_branch, marker, source_path=None):
    route = "/v1/responses" if protocol == "responses" else "/v1/messages"
    branch = start_branch
    _manifest_id, pinned = latest_manifest(runner, db_path, branch, f"{protocol}-base-manifest")
    schema_gate = validate_manifest_tools(pinned, runner.tools, protocol)
    system_text = next(m["content"] for m in history if m.get("role") == "system")
    if pinned.get("static_prefix") != [{"role": "system", "content": system_text}]:
        raise RuntimeError("protocol request would change K's pinned system prefix")
    preflight_hit = runner.search_get(branch, marker, [marker], role="tool")
    if not preflight_hit.get("pass"):
        raise RuntimeError("existing K archive API search could not identify the probe source")
    search_args = {"query": marker, "limit": 1}
    search_gate, branch, answer = call_and_verify(runner, db_path, protocol, route, branch,
            history, "archive_search", search_args, marker, f"{protocol}-archive-search")
    history = history + [{"role": "user", "content": search_gate["prompt"]},
        {"role": "assistant", "content": answer}]
    search_result = get_payload(runner, branch, search_gate["receipt"]["source_id"],
            f"{protocol}-search-result-source")
    hits = search_result.get("result", {}).get("results", [])
    if not hits:
        raise RuntimeError("durable archive_search receipt did not include a result source")
    source_id = hits[0].get("source_id")
    if not isinstance(source_id, str) or not source_id:
        raise RuntimeError("archive_search receipt has no source_id for the archive_get probe")
    get_args = {"source_id": source_id, "text_offset": 0, "max_bytes": 12000}
    get_gate, branch, answer = call_and_verify(runner, db_path, protocol, route, branch,
            history, "archive_get", get_args, marker, f"{protocol}-archive-get")
    search_receipt_id = search_gate["receipt"]["source_id"]
    search_to_get_lineage = {
        "pass": (branch_descends_from(db_path, branch, search_gate["branch_after"]) and
                 search_receipt_id in receipt_ids(db_path, branch)),
        "search_branch": search_gate["branch_after"],
        "get_branch": branch,
        "search_receipt_id": search_receipt_id,
        "search_receipt_visible_on_get_branch": search_receipt_id in receipt_ids(db_path, branch),
    }
    if not search_to_get_lineage["pass"]:
        raise RuntimeError("archive_get did not preserve the search branch lineage and earlier durable search receipt")
    history = history + [{"role": "user", "content": get_gate["prompt"]},
        {"role": "assistant", "content": answer}]
    _manifest_id, final_manifest = latest_manifest(runner, db_path, branch, f"{protocol}-final-manifest")
    no_prefix_drift = (final_manifest.get("static_prefix") == pinned.get("static_prefix") and
                       final_manifest.get("tools") == pinned.get("tools") and
                       final_manifest.get("prefix_sha256") == pinned.get("prefix_sha256") and
                       final_manifest.get("tool_manifest_sha256") == pinned.get("tool_manifest_sha256"))
    return {"pass": bool(no_prefix_drift and search_gate["receipt"]["pass"] and get_gate["receipt"]["pass"] and
                         search_to_get_lineage["pass"]),
            "protocol": protocol, "route": route, "start_branch": start_branch,
            "search": search_gate, "get": get_gate, "search_to_get_lineage": search_to_get_lineage,
            "tool_schema_gate": schema_gate,
            "no_private_prefix_drift": no_prefix_drift,
            "base_prefix_sha256": pinned.get("prefix_sha256"),
            "final_prefix_sha256": final_manifest.get("prefix_sha256"),
            "base_tool_manifest_sha256": pinned.get("tool_manifest_sha256"),
            "final_tool_manifest_sha256": final_manifest.get("tool_manifest_sha256"),
            "final_branch": branch}


def preflight(root, protocol, tools, transcript):
    if len(tools) != 134:
        raise RuntimeError(f"expected 134 recorded client tools, found {len(tools)}")
    system = [m for m in transcript if m.get("role") == "system"]
    if len(system) != 1 or not isinstance(system[0].get("content"), str):
        raise RuntimeError("K transcript has no unique string pinned system prefix")
    if protocol == "responses":
        wire = responses_tools(tools)
        roundtrip = roundtrip_responses_tools(wire)
    else:
        wire = anthropic_tools(tools)
        roundtrip = roundtrip_anthropic_tools(wire)
    normalized = sorted(tools, key=lambda x: x["function"]["name"])
    normalized_back = sorted(roundtrip, key=lambda x: x["function"]["name"])
    if normalized != normalized_back:
        raise RuntimeError(f"{protocol} tool wire conversion changes the K schema")
    if any((x["function"]["name"] in ("archive_search", "archive_get")) for x in tools):
        raise RuntimeError("K client tools unexpectedly duplicate runtime-owned archive functions")
    return {"pass": True, "protocol": protocol, "client_tool_count": len(tools),
            "wire_tool_count": len(wire), "pinned_system_sha256": hashlib.sha256(
                system[0]["content"].encode("utf-8")).hexdigest(),
            "tool_schema_sha256": hashlib.sha256(json.dumps(normalized, sort_keys=True,
                ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
            "model_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=K_ROOT)
    parser.add_argument("--port", type=int, default=11564)
    parser.add_argument("--protocol", choices=("responses", "anthropic", "both"), default="both")
    parser.add_argument("--run-live", action="store_true", help="send the four bounded tool-forced model turns")
    args = parser.parse_args()
    root = args.root.resolve()
    if root.drive.upper() != "D:" or not root.is_dir():
        raise RuntimeError("K evidence root must exist on D:")
    os.environ["PYTHONPYCACHEPREFIX"] = str(root / "tmp" / "pycache")
    run = load_module(RUNNER_FILE)
    run.PORT = args.port
    tools_template = json.loads(BASE.read_text(encoding="utf-8"))
    tools = tools_template.get("tools")
    if not isinstance(tools, list):
        raise RuntimeError("pinned K tool manifest is missing")
    transcript = json.loads((root / "cycles-transcript.json").read_text(encoding="utf-8"))
    if not isinstance(transcript, list) or not transcript:
        raise RuntimeError("K transcript evidence is missing")
    protocols = [args.protocol] if args.protocol != "both" else ["responses", "anthropic"]
    preflights = {protocol: preflight(root, protocol, tools, transcript) for protocol in protocols}
    if not args.run_live:
        print(json.dumps({"status": "preflight_only", "protocols": preflights}, separators=(",", ":")))
        return 0

    cycle = json.loads((root / "cycle-3-result.json").read_text(encoding="utf-8"))
    start_branch = cycle.get("branch_id")
    if not isinstance(start_branch, str) or not start_branch:
        raise RuntimeError("K cycle-3 evidence lacks its source branch")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt_path = root / f"native-protocol-probes-{stamp}.json"
    if receipt_path.exists():
        raise RuntimeError("timestamped protocol receipt already exists; refusing to overwrite")
    args_ns = type("Args", (), {"root": root, "ctx": 40960, "health_timeout": 120,
                                  "host_tool_fixture": True})()
    runner = run.Closeout(args_ns)
    runner.tools = tools
    runner.template = {k: tools_template[k] for k in (
        "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty")
        if k in tools_template}
    runner.template["seed"] = 20261212
    runner.history = list(transcript)
    runner.branch = start_branch
    db_path = _profile_db(root)
    existing_trace_ids = []
    for item in (root / "raw-trace").glob("*-request.json"):
        match = re.match(r"(\d+)-", item.name)
        if match:
            existing_trace_ids.append(int(match.group(1)))
    runner.exchange = max(existing_trace_ids, default=0)
    marker = run.FACTS[0][0]
    state = {"schema": 1, "status": "running", "source_root": str(root),
             "source_branch": start_branch, "protocols": {}, "preflight": preflights,
             "expected_marker": marker, "run_live": True}
    atomic_json(receipt_path, state)
    try:
        for protocol in protocols:
            try:
                result = run_protocol(runner, db_path, protocol, list(transcript), start_branch, marker)
                state["protocols"][protocol] = result
            except Exception as exc:
                state["protocols"][protocol] = {"pass": False, "failure": str(exc)[:1000]}
            state["status"] = "running"
            atomic_json(receipt_path, state)
    finally:
        state["status"] = "completed" if all(v.get("pass") is True for v in state["protocols"].values()) else "failed_or_incomplete"
        state["pass"] = bool(state["protocols"]) and all(v.get("pass") is True for v in state["protocols"].values())
        state["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        atomic_json(receipt_path, state)
    print(json.dumps({"status": state["status"], "pass": state["pass"], "receipt": str(receipt_path)}, separators=(",", ":")))
    return 0 if state["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
