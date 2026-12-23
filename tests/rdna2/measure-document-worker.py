"""Measure the native document worker using a captured full setup and real preset.

The history is synthetic archived input, not a claim that its file tool executed.
This probe does not modify the server's model settings, launcher, or presets.
"""
import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:11561")
    parser.add_argument("--setup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=262144)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup = json.loads(args.setup.read_bytes())
    identity = "document-worker-latency-" + str(time.time_ns())
    headers = {"Content-Type": "application/json", "X-Llama-Profile-Id": identity,
               "X-Conversation-Id": identity, "X-Llama-Conversation-Id": identity,
               "X-Llama-Branch-Id": "main"}

    def post(route, body):
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        request = urllib.request.Request(args.url + route, data=raw, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                data = response.read()
                status = response.status
        except urllib.error.HTTPError as error:
            data = error.read()
            status = error.code
        return status, json.loads(data), time.perf_counter() - started

    expected = {"value": "913704", "path": r"D:\phase4-fixture\chunk-ledger.csv",
                "caveat": "exclude provisional rows"}
    document = ("Document: CHUNK_LATENCY_EVIDENCE\n"
                "Report the exact value, path and caveat from the final evidence record.\n")
    document += "Background reference material. No evidence record is present on this line.\n" * 650
    document += ("\nCHUNK_LATENCY_EVIDENCE exact_value=" + expected["value"] + "\nexact_path=" +
                 expected["path"] + "\ncaveat=" + expected["caveat"] +
                 "\nReturn the exact value, path and caveat from this document.\n")
    body = {key: value for key, value in setup.items() if key not in ("messages", "stream_options")}
    body.update({"stream": False, "max_tokens": 32768, "temperature": 0.4,
                 "tool_choice": "auto", "cache_prompt": True})
    prefix = [message for message in setup["messages"] if message["role"] in ("system", "developer")]
    rows = 20000
    target = int(args.context * 0.90)
    counts = []
    for attempt in range(4):
        history = "Historical synthetic observation; this is archived test padding.\n" * rows
        body["messages"] = prefix + [
            {"role": "user", "content": "Read the synthetic historical fixture."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "historical-fixture", "type": "function", "function": {
                    "name": "read_text_file", "arguments": '{"path":"D:\\\\phase4-fixture\\\\history.txt"}'}}]},
            {"role": "tool", "name": "read_text_file", "tool_call_id": "historical-fixture", "content": history},
            {"role": "assistant", "content": "The historical fixture is recorded."},
            {"role": "user", "content": document}]
        status, rendered, _ = post("/apply-template", body)
        if status != 200:
            raise RuntimeError(f"Template failed: {status}: {rendered}")
        status, tokenized, _ = post("/tokenize", {"content": rendered["prompt"], "add_special": False, "parse_special": True})
        if status != 200:
            raise RuntimeError(f"Tokenize failed: {status}: {tokenized}")
        count = len(tokenized["tokens"])
        counts.append(count)
        if count >= int(args.context * 0.86):
            break
        rows = max(rows + 1, int(rows * target / max(count, 1)) + 200)
    else:
        raise RuntimeError("Could not prepare a request above the unchanged 85% trigger")

    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    (args.output / "request.json").write_bytes(raw)
    provenance = {"context": args.context, "profile_id": identity, "conversation_id": identity,
                  "tool_count": len(body.get("tools", [])), "temperature": body["temperature"],
                  "output_allowance": body["max_tokens"], "preparation_token_counts": counts,
                  "document_bytes": len(document.encode()), "expected": expected,
                  "setup_sha256": hashlib.sha256(args.setup.read_bytes()).hexdigest(),
                  "request_sha256": hashlib.sha256(raw).hexdigest(),
                  "scope": "document worker stage timings; synthetic historical tool transcript"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"prepared_tokens": count, "document_bytes": provenance["document_bytes"],
                      "tools": provenance["tool_count"], "profile": identity}), flush=True)
    status, response, elapsed = post("/v1/chat/completions", body)
    content = response.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
    exact = {key: value in content for key, value in expected.items()}
    result = {"status": status, "elapsed_s": elapsed, "exact_answer_checks": exact, "response": response}
    (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "elapsed_s": elapsed, "exact_answer_checks": exact,
                      "timings": response.get("timings"), "error": response.get("error")}), flush=True)
    if status != 200:
        raise SystemExit(1)
    if not all(exact.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
