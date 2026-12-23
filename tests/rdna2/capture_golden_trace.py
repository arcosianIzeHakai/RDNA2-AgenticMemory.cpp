#!/usr/bin/env python3
"""Capture an approved fixture against a dedicated loopback llama-server.

Use --verbosity 10, enable the desired chat template, and start the server with
the exact settings recorded in the reference. The reference capture pins the
request options, expected fixture calls and verbatim fixture tool results. No
tool executes here. A mismatch aborts instead of inventing a tool result.
The resulting capture is private and includes emitted token IDs.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
from uuid import NAMESPACE_URL, uuid4, uuid5

from golden_trace_gate import digest, is_sha256, read, require, validate
from injection_susceptibility_profile import NoRedirect, endpoint

REQUEST_FIELDS = {
    "model", "temperature", "max_tokens", "seed", "top_k", "top_p", "min_p",
    "frequency_penalty", "presence_penalty", "repeat_penalty", "response_format",
    "tools", "tool_choice", "parallel_tool_calls", "reasoning_budget", "grammar", "verbose", "stop", "logit_bias",
}
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def capture(reference, build_sha256, invoke, receipts=None, session_namespace=None):
    # Stable IDs are for qualification workers with independently isolated
    # archive/cache roots. Shared workers must retain the random default.
    if session_namespace is not None:
        require(is_sha256(session_namespace))
    cases = validate(reference)
    require(is_sha256(build_sha256))
    allowed_finish = reference["settings"].get("allowed_finish_reasons", ["stop", "tool_calls"])
    require(isinstance(allowed_finish, list) and bool(allowed_finish)
            and set(allowed_finish) <= {"stop", "tool_calls", "length"})
    options = reference["settings"]["request"]
    require(isinstance(options, dict) and options.keys() <= REQUEST_FIELDS)
    require(isinstance(options.get("model"), str) and bool(options["model"]))
    require(type(options.get("max_tokens")) is int and options["max_tokens"] > 0)
    require(isinstance(options.get("tools", []), list))
    for tool in options.get("tools", []):
        require(tool["type"] == "function" and tool["function"]["name"].startswith("fixture_"))

    result = {"schema": 1, "settings": reference["settings"],
              "provenance": {**reference["provenance"], "build_sha256": build_sha256}, "cases": []}
    for name, case in cases.items():
        history = []
        turns = []
        call_ids = []
        session = (uuid4().hex if session_namespace is None else
                   uuid5(NAMESPACE_URL, session_namespace + "\0" + name).hex)
        for turn_index, expected in enumerate(case["turns"]):
            role = expected["role"]
            if role == "assistant":
                body = {**options, "messages": history.copy(), "n": 1,
                        "stream": False, "return_tokens": True, "verbose": True}
                request_hash = digest({"body": body, "conversation_id": session})
                response = invoke(body, session)
                choices = response["choices"]
                require(isinstance(choices, list) and len(choices) == 1)
                choice = choices[0]
                require(choice["finish_reason"] in allowed_finish)
                message = choice["message"]
                require(message["role"] == "assistant")
                raw_calls = message.get("tool_calls", [])
                require(isinstance(raw_calls, list))
                calls = []
                call_ids = []
                for call in raw_calls:
                    require(call["type"] == "function" and isinstance(call["id"], str)
                            and bool(call["id"]) and call["id"] not in call_ids)
                    call_ids.append(call["id"])
                    fn = call["function"]
                    require(fn["name"].startswith("fixture_"))
                    calls.append({"name": fn["name"], "arguments": read(fn["arguments"].encode("utf-8"))})
                if session_namespace is not None and call_ids:
                    # Server-generated call IDs differ across workers. Use
                    # stable wire IDs for fixture history and matching results.
                    message = copy.deepcopy(message)
                    call_ids = [digest([session_namespace, name, turn_index, i])[:24]
                                for i in range(len(call_ids))]
                    for call, ident in zip(message["tool_calls"], call_ids):
                        call["id"] = ident
                require(digest(calls) == digest(expected["tool_calls"]))
                require(bool(calls) == (choice["finish_reason"] == "tool_calls"))
                tokens = response["__verbose"]["tokens"]
                require(isinstance(tokens, list) and len(tokens) == response["usage"]["completion_tokens"])
                if receipts is not None:
                    prompt = response["__verbose"]["prompt"]
                    require(isinstance(prompt, str))
                    receipts.append({"case_id": name, "turn_index": turn_index,
                                     "request_sha256": request_hash,
                                     "rendered_prompt_sha256": digest(prompt),
                                     "generated_tokens_sha256": digest(tokens),
                                     "generated_token_count": len(tokens)})
                    details = response["usage"].get("prompt_tokens_details", {})
                    if "cached_tokens" in details:
                        total, cached = response["usage"]["prompt_tokens"], details["cached_tokens"]
                        require(type(total) is int and type(cached) is int and 0 <= cached <= total)
                        receipts[-1].update(prompt_token_count=total, cached_token_count=cached)
                text = message.get("content")
                require(text is None or isinstance(text, str))
                turns.append({"role": "assistant", "text": text or "", "tool_calls": calls,
                              "token_ids": tokens})
                history.append(message)
            else:
                message = {"role": role, "content": expected["text"]}
                if role == "tool":
                    message["tool_call_id"] = call_ids[expected["call_index"]]
                history.append(message)
                turns.append(expected)
        result["cases"].append({"id": name, "turns": turns})
    validate(result)
    return result


def loopback_client(url):
    url = endpoint(url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def invoke(body, session):
        call = urllib.request.Request(url, json.dumps(body, allow_nan=False).encode("utf-8"), {
            "Content-Type": "application/json", "X-Conversation-Id": session,
        })
        with opener.open(call, timeout=600) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        require(len(raw) <= MAX_RESPONSE_BYTES)
        return read(raw)

    return invoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipts", type=Path,
                        help="Optional new file with rendered prompt and token hashes only")
    args = parser.parse_args()
    try:
        invoke = loopback_client(args.url)
        raw_reference = args.reference.read_bytes()
        require(hashlib.sha256(raw_reference).hexdigest() == args.reference_sha256.lower())
        require(not args.output.exists())
        receipts = [] if args.receipts else None
        if args.receipts:
            require(not args.receipts.exists() and args.receipts.resolve() != args.output.resolve())
        result = capture(read(raw_reference), args.build_sha256.lower(), invoke, receipts)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(result, output, ensure_ascii=False, allow_nan=False, indent=2)
            output.write("\n")
        if args.receipts:
            with args.receipts.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(receipts, output, indent=2)
                output.write("\n")
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError):
        print("capture_failed: check reference identity, fixture calls, and verbose response tokens",
              file=sys.stderr)
        return 1
    print(f"captured_cases={len(result['cases'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
