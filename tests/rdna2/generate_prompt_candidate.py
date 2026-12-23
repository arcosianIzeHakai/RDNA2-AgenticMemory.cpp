#!/usr/bin/env python3
"""Generate one candidate capture against a dedicated, independently verified server.

The owner supplies a pinned baseline, selector manifest, and reviewed UTF-8
prompt. The server must already be running the pinned build/model/settings.
This client cannot attest the running process. Recorded fixture tool results
are reused only when the generated tool calls exactly match the baseline.
A changed tool trajectory aborts the capture without executing any tool.
"""
import argparse
import copy
import hashlib
from pathlib import Path
import sys

from capture_golden_trace import capture, loopback_client
from golden_trace_gate import digest, is_sha256, read, require, validate
from select_prompt_revision import compare


def pinned(path, expected):
    require(is_sha256(expected))
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected)
    return raw


def replace_prompt(base, prompt):
    plan = copy.deepcopy(base)
    for case in plan["cases"]:
        turns = case["turns"]
        require(turns[0]["role"] == "system")
        turns[0]["text"] = prompt
    return plan


def prepare(base, manifest, prompt):
    validate(base)
    require(isinstance(prompt, str) and bool(prompt.strip()))
    plan = replace_prompt(base, prompt)
    # Reuse the selector's manifest validation and input checks before requests.
    preflight = compare(base, plan, manifest)
    require(set(preflight["errors"]) <= {"development_no_improvement", "holdout_no_improvement"})
    require(all(not row["errors"] for row in preflight["cases"]))
    options = base["settings"]["request"]
    require(type(options["max_tokens"]) is int and 1 <= options["max_tokens"] <= 4096)
    requests = sum(t["role"] == "assistant" for c in base["cases"] for t in c["turns"])
    require(1 <= requests <= 4096)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "manifest", "prompt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("baseline", "manifest"):
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--receipts", type=Path,
                        help="New file for actual request/render/token/cache receipts; missing cache counts are never guessed")
    args = parser.parse_args()
    try:
        base = read(pinned(args.baseline, args.baseline_sha256))
        manifest = read(pinned(args.manifest, args.manifest_sha256))
        prompt = args.prompt.read_bytes().decode("utf-8")
        plan = prepare(base, manifest, prompt)
        require(not args.output.exists())
        if args.receipts:
            require(not args.receipts.exists() and args.receipts.resolve() != args.output.resolve())
        invoke = loopback_client(args.url)
        receipts = [] if args.receipts else None
        result = capture(plan, base["provenance"]["build_sha256"], invoke, receipts)
        # Exclusive creation prevents overwriting an existing private capture.
        import json
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        if args.receipts:
            with args.receipts.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(receipts, stream, allow_nan=False, indent=2)
                stream.write("\n")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
        print("candidate_capture_failed", file=sys.stderr)
        return 1
    print("candidate_cases=" + str(len(result["cases"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
