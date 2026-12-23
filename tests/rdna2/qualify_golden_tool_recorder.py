#!/usr/bin/env python3
"""Qualify native fixture tool recording on an isolated CPU worker. No tools run."""
import argparse
import json
from pathlib import Path
import sys

from capture_golden_trace import capture
from golden_trace_gate import digest, require
from qualify_golden_recorder import file_hash, tokenizer_hash, write
from qualify_setting_experiment import worker

MODEL_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"


def run(server, model, out):
    server, model, out = server.resolve(), model.resolve(), out.resolve()
    require(server.is_file() and model.is_file() and not out.exists())
    require(file_hash(model) == MODEL_SHA256)
    out.mkdir(parents=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
    from gguf import GGUFReader
    reader = GGUFReader(model)
    template = out / "native-template.jinja"
    template.write_bytes(reader.fields["tokenizer.chat_template"].contents().encode("utf-8"))
    build = file_hash(server)
    settings = {
        "tokenizer_sha256": tokenizer_hash(model), "template_sha256": file_hash(template),
        "context": 2048, "fixture_context_metadata_override": 2048,
        "kv_k": "q8_0", "kv_v": "q8_0", "flash_attention": True,
        "n_gpu_layers": 0, "n_batch": 128, "n_ubatch": 64, "n_parallel": 1,
        "allowed_finish_reasons": ["stop", "tool_calls", "length"],
        "request": {"model": "fixture", "temperature": 0, "max_tokens": 96, "seed": 42,
                    "tools": [{"type": "function", "function": {
                        "name": "fixture_lookup", "description": "Look up a synthetic color.",
                        "parameters": {"type": "object", "properties": {
                            "key": {"type": "string", "enum": ["alpha"]}},
                            "required": ["key"], "additionalProperties": False}}}]},
    }
    placeholder = {"role": "assistant", "text": "Placeholder", "tool_calls": [], "token_ids": [1]}
    reference = {"schema": 1, "settings": settings, "provenance": {
        "build_sha256": build, "model_sha256": MODEL_SHA256, "preset": "isolated-native-tool-q8"},
        "cases": [{"id": "native-tool-fixture", "turns": [
            {"role": "user", "text": "Call fixture_lookup with key alpha once. Report the result."},
            {"role": "assistant", "text": "", "tool_calls": [
                {"name": "fixture_lookup", "arguments": {"key": "alpha"}}], "token_ids": [1]},
            {"role": "tool", "text": "alpha is blue.", "call_index": 0},
            placeholder, {"role": "user", "text": "Acknowledge the result."}, placeholder]}]}
    write(out / "reference.json", reference)
    receipts = []
    observations = []
    with worker(server, model, template, out / "worker", 64) as client:
        def observed(body, session):
            response = client(body, session)
            choice = response["choices"][0]
            message = choice["message"]
            calls = message.get("tool_calls") or []
            observations.append({"finish_reason": choice.get("finish_reason"),
                                 "tool_count": len(calls),
                                 "calls_sha256": digest(calls),
                                 "content_length": len(message.get("content") or "")})
            return response
        try:
            captured = capture(reference, build, observed, receipts)
        finally:
            write(out / "observations.json", observations)
    write(out / "capture.json", captured)
    write(out / "receipts.json", receipts)
    summary = {"passed": True, "cases": 1, "assistant_receipts": len(receipts),
               "tool_calls": sum(len(t["tool_calls"]) for t in captured["cases"][0]["turns"]
                                 if t["role"] == "assistant"),
               "build_sha256": build, "model_sha256": MODEL_SHA256,
               "scope": "synthetic native tool fixture, no tool executed"}
    write(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.server, args.model, args.output)))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(json.dumps({"passed": False, "error_type": type(exc).__name__}))
        raise SystemExit(1)
