"""Exercise native streaming citation reports using a prior isolated worker run."""
import argparse
import json
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:11561")
    parser.add_argument("--tag", default="citation")
    args = parser.parse_args()
    out = args.evidence
    if not args.tag or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in args.tag):
        raise ValueError("tag must be a simple artifact filename prefix")
    provenance = json.loads((out / "provenance.json").read_bytes())
    first = json.loads((out / "worker-attempt-1.json").read_bytes())["payload"]
    source_id = first["source_id"]
    missing_id = "aux-" + "0" * 64
    body = json.loads((out / "request.json").read_bytes())
    previous = json.loads((out / "result.json").read_bytes())["response"]["choices"][0]["message"]
    body["messages"] += [previous, {"role": "user", "content":
        "Citation diagnostics only: print these two identifiers verbatim, one per line. "
        "The second is deliberately nonexistent. Do not retrieve anything or assert it is valid.\n" +
        source_id + "\n" + missing_id}]
    body.update({"stream": True, "stream_options": {"include_usage": True}, "tool_choice": "none"})
    profile = provenance["profile_id"]
    headers = {"Content-Type": "application/json", "X-Llama-Profile-Id": profile,
               "X-Conversation-Id": profile, "X-Llama-Conversation-Id": profile, "X-Llama-Branch-Id": "main"}
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    (out / (args.tag + "-stream-request.json")).write_bytes(raw)
    request = urllib.request.Request(args.url + "/v1/chat/completions", data=raw, headers=headers, method="POST")
    started = time.perf_counter()
    visible = ""
    first_visible_s = None
    lines = []
    timings = None
    with urllib.request.urlopen(request, timeout=3600) as response:
        response_headers = dict(response.headers.items())
        operation_id = response.headers.get("X-Llama-Citation-Id")
        branch = response.headers.get("X-Llama-Branch-Id")
        while True:
            line = response.readline()
            if not line:
                break
            lines.append(line)
            if line.strip() == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            if "timings" in chunk:
                timings = chunk["timings"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {}).get("content", "") or ""
                if delta and first_visible_s is None:
                    first_visible_s = time.perf_counter() - started
                visible += delta
    elapsed = time.perf_counter() - started
    (out / (args.tag + "-stream.sse")).write_bytes(b"".join(lines))
    (out / (args.tag + "-stream-headers.json")).write_text(json.dumps(response_headers, indent=2) + "\n", encoding="utf-8")
    if not operation_id or not branch:
        raise RuntimeError("Citation operation or branch header is absent")
    query = {"profile_id": profile, "conversation_id": profile, "branch_id": branch,
             "operation_id": operation_id, "choice_index": 0}
    (out / (args.tag + "-status-request.json")).write_text(json.dumps(query, indent=2) + "\n", encoding="utf-8")
    request = urllib.request.Request(args.url + "/v1/memory/citations/status", data=json.dumps(query).encode(),
                                     headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=60) as response:
        status = json.loads(response.read())
    (out / (args.tag + "-status-response.json")).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    citations = {item["source_id"]: item for item in status.get("receipt", {}).get("citations", [])}
    checks = {"header_present": bool(operation_id), "receipt_found": status.get("found", False),
              "valid_source_echoed": source_id in visible, "nonexistent_source_echoed": missing_id in visible,
              "valid_source_verified": citations.get(source_id, {}).get("status") == "verified",
              "valid_hash_returned": len(citations.get(source_id, {}).get("sha256", "")) == 64,
              "nonexistent_source_unverified": citations.get(missing_id, {}).get("status") == "unverified"}
    result = {"checks": checks, "elapsed_s": elapsed, "time_to_first_visible_s": first_visible_s,
              "visible_content": visible, "timings": timings, "receipt": status,
              "binary_sha256": json.loads((out / "citation-launch.json").read_bytes())["implementation_sha256"]}
    (out / (args.tag + "-stream-result.json")).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checks": checks, "elapsed_s": elapsed, "timings": timings}, indent=2), flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
