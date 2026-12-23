#!/usr/bin/env python3
"""Compare private, externally captured golden trajectories. No model execution.

Usage: golden_trace_gate.py baseline.json candidate.json --manifest manifest.json
                           --manifest-sha256 <sha256> [--report report.json]
Both documents are UTF-8 JSON objects:
  {"schema":1,"settings":{...},"provenance":{"build_sha256":"<64 hex>",
   "model_sha256":"<64 hex>","preset":"name"},"cases":[
   {"id":"case-id","turns":[{"role":"user","text":"..."},
    {"role":"assistant","tool_calls":[{"name":"read","arguments":{}}],
     "text":"","token_ids":[1,2]},
    {"role":"tool","text":"...","call_index":0},{"role":"assistant","text":"answer",
     "tool_calls":[],"token_ids":[3]}]}]}
The owner-pinned manifest has schema 1, model_sha256, settings_sha256 and
cases containing id and inputs_sha256 (canonical digest of non-assistant turns).
Settings must record the template and tokenizer hashes. Build and preset
names may differ, but model, rendered input and effective settings must match.
Use the capture's actual generated token IDs, including tool-call generation.
The tool validates capture structure and manifest identity. The recorder is
responsible for supplying genuine captures. Use opaque case IDs.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MINIMUM_RELEASE_CASES = 24


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def require(ok):
    if not ok:
        raise ValueError("invalid input")


def fields(obj, required, optional=()):
    require(isinstance(obj, dict) and set(required) <= obj.keys()
            and obj.keys() <= set(required) | set(optional))


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def read(raw):
    return json.loads(raw.decode("utf-8"),
                      object_pairs_hook=unique_pairs,
                      parse_constant=lambda _: require(False))


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def is_case_id(value):
    return isinstance(value, str) and re.fullmatch("[A-Za-z0-9_-]{1,80}", value) is not None


def input_digest(turns):
    return digest([turn for turn in turns if turn["role"] != "assistant"])


def validate_manifest(doc):
    fields(doc, ("schema", "model_sha256", "settings_sha256", "cases"))
    require(type(doc["schema"]) is int and doc["schema"] == 1)
    require(is_sha256(doc["model_sha256"]) and is_sha256(doc["settings_sha256"]))
    require(isinstance(doc["cases"], list) and bool(doc["cases"]))
    result = {}
    for case in doc["cases"]:
        fields(case, ("id", "inputs_sha256"))
        ident = case["id"]
        require(is_case_id(ident) and ident not in result and is_sha256(case["inputs_sha256"]))
        result[ident] = case["inputs_sha256"]
    require(len(set(result.values())) == len(result))
    return result


def validate(doc):
    fields(doc, ("schema", "settings", "provenance", "cases"))
    require(type(doc["schema"]) is int and doc["schema"] == 1)
    require(isinstance(doc["settings"], dict))
    require(is_sha256(doc["settings"].get("tokenizer_sha256")))
    require(is_sha256(doc["settings"].get("template_sha256")))
    p = doc["provenance"]
    fields(p, ("build_sha256", "model_sha256", "preset"))
    for key in ("build_sha256", "model_sha256"):
        require(is_sha256(p[key]))
    require(isinstance(p["preset"], str) and bool(p["preset"].strip()))
    require(isinstance(doc["cases"], list) and len(doc["cases"]) >= 1)
    cases = {}
    for case in doc["cases"]:
        fields(case, ("id", "turns"))
        ident = case["id"]
        require(is_case_id(ident) and ident not in cases)
        turns = case["turns"]
        require(isinstance(turns, list) and len(turns) >= 4)
        pending = set()
        ready_for_assistant = False
        user_turns = 0
        assistant_turns = 0
        for turn in turns:
            require(isinstance(turn, dict))
            role = turn.get("role")
            if role == "assistant":
                fields(turn, ("role", "text", "tool_calls", "token_ids"))
                require(ready_for_assistant and not pending and isinstance(turn["tool_calls"], list))
                for call in turn["tool_calls"]:
                    fields(call, ("name", "arguments"))
                    require(isinstance(call["name"], str) and bool(call["name"].strip())
                            and isinstance(call["arguments"], dict))
                ids = turn["token_ids"]
                require(isinstance(ids, list) and bool(ids)
                        and all(type(i) is int and i >= 0 for i in ids))
                pending = set(range(len(turn["tool_calls"])))
                ready_for_assistant = False
                assistant_turns += 1
            elif role == "tool":
                fields(turn, ("role", "text", "call_index"))
                index = turn["call_index"]
                require(type(index) is int and index in pending)
                pending.remove(index)
                ready_for_assistant = not pending
            else:
                fields(turn, ("role", "text"))
                require(role in ("user", "system") and not pending)
                if role == "system":
                    require(user_turns == 0)
                if role == "user":
                    user_turns += 1
                    ready_for_assistant = True
            require(isinstance(turn["text"], str))
        require(not pending and turns[-1]["role"] == "assistant"
                and not turns[-1]["tool_calls"] and bool(turns[-1]["text"].strip())
                and user_turns >= 2 and assistant_turns >= 2)
        cases[ident] = case
    return cases


def compare(base, candidate, manifest, minimum=MINIMUM_RELEASE_CASES):
    a, b = validate(base), validate(candidate)
    approved = validate_manifest(manifest)
    require(type(minimum) is int and minimum >= 1)
    errors = []
    if len(approved) < minimum:
        errors.append("insufficient_cases")
    if set(a) != set(approved) or set(b) != set(approved):
        errors.append("case_coverage")
    if any(digest(arm["settings"]) != manifest["settings_sha256"] for arm in (base, candidate)):
        errors.append("settings")
    if any(arm["provenance"]["model_sha256"] != manifest["model_sha256"] for arm in (base, candidate)):
        errors.append("model")
    results = []
    for ident in sorted(a.keys() & b.keys() & approved.keys()):
        x, y = a[ident], b[ident]
        failures = set()
        xt, yt = x["turns"], y["turns"]
        if input_digest(xt) != approved[ident] or input_digest(yt) != approved[ident]:
            failures.add("unapproved_inputs")
        if len(xt) != len(yt):
            failures.add("turn_sequence")
        divergent = 0
        for u, v in zip(xt, yt):
            if u["role"] != v["role"]:
                failures.add("turn_sequence")
                continue
            if u["role"] != "assistant":
                if u != v:
                    failures.add("input_or_tool_result")
                continue
            if digest(u["tool_calls"]) != digest(v["tool_calls"]):
                failures.add("tool_calls")
            if u["text"] != v["text"]:
                failures.add("visible_answer")
            ui, vi = u["token_ids"], v["token_ids"]
            divergent += sum(p != q for p, q in zip(ui, vi)) + abs(len(ui) - len(vi))
        if divergent:
            failures.add("token_divergence")
        results.append({"id": ident, "failures": sorted(failures),
                        "divergent_token_positions": divergent})
    return {"passed": not errors and not any(r["failures"] for r in results),
            "errors": errors, "cases": results,
            "baseline_count": len(a), "candidate_count": len(b),
            "baseline_build_sha256": base["provenance"]["build_sha256"],
            "candidate_build_sha256": candidate["provenance"]["build_sha256"]}


def run_comparison_cli(compare_captures, description):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    try:
        manifest_bytes = Path(args.manifest).read_bytes()
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        require(manifest_sha256 == args.manifest_sha256.lower())
        report = compare_captures(read(Path(args.baseline).read_bytes()),
                                  read(Path(args.candidate).read_bytes()), read(manifest_bytes))
        report["manifest_sha256"] = manifest_sha256
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        report = {"passed": False, "errors": ["invalid_or_unreadable_input"]}
    output = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if args.report:
        try:
            with Path(args.report).open("x", encoding="utf-8", newline="\n") as report_file:
                report_file.write(output)
        except (OSError, ValueError):
            print("report_write_failed", file=sys.stderr)
            return 2
    else:
        sys.stdout.write(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(run_comparison_cli(compare, __doc__))
