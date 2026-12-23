#!/usr/bin/env python3
"""Isolated CPU-only synthetic recorder qualification. Supply a local model and server.

Writes a new evidence directory only. This is not a real-session release corpus.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

from capture_golden_trace import capture, loopback_client
from golden_trace_gate import compare, digest, input_digest


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_hash(model):
    # Hash all tokenizer metadata, including token strings, types, scores and merges.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
    from gguf import GGUFReader
    reader = GGUFReader(model)
    h = hashlib.sha256()
    keys = sorted(k for k in reader.fields if k.startswith("tokenizer."))
    if not keys:
        raise ValueError("missing_tokenizer_metadata")
    for key in keys:
        h.update(key.encode("utf-8") + b"\0")
        for part in reader.fields[key].parts:
            data = part.tobytes()
            h.update(len(data).to_bytes(8, "little"))
            h.update(data)
    return h.hexdigest()

def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(server, model, out):
    server, model, out = server.resolve(), model.resolve(), out.resolve()
    if not server.is_file() or not model.is_file() or out.exists():
        raise ValueError("invalid_paths")
    out.mkdir(parents=True)
    build_hash, model_hash = file_hash(server), file_hash(model)
    template = ("{% for message in messages %}<|im_start|>{{ message.role }}\n" +
                "{{ message.content }}<|im_end|>\n{% endfor %}" +
                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    template_path = out / "chat-template.jinja"
    template_path.write_bytes(template.encode("utf-8"))
    settings = {
        "tokenizer_sha256": tokenizer_hash(model),
        "template_sha256": file_hash(template_path),
        "qualification": "synthetic_cpu_q8", "allowed_finish_reasons": ["length"],
        "request": {"model": "fixture", "temperature": 0, "max_tokens": 96,
                    "seed": 42},
    }
    cases = []
    for i in range(2):
        cases.append({"id": f"synthetic-{i}", "turns": [
            {"role": "user", "text": f"Fixture question {i}."},
            {"role": "assistant", "text": "OK", "tool_calls": [], "token_ids": [1]},
            {"role": "user", "text": "Repeat the acknowledgment."},
            {"role": "assistant", "text": "OK", "tool_calls": [], "token_ids": [1]},
        ]})
    ref = {"schema": 1, "settings": settings, "provenance": {
        "build_sha256": build_hash, "model_sha256": model_hash, "preset": "synthetic-cpu-q8"},
        "cases": cases}

    manifest = {"schema": 1, "model_sha256": model_hash, "settings_sha256": digest(settings),
                "cases": [{"id": c["id"], "inputs_sha256": input_digest(c["turns"])} for c in cases]}

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("LLAMA_", "GGML_", "HIP_", "HSA_", "MSTY_"))}
    env.update({"TEMP": str(out), "TMP": str(out), "XDG_CACHE_HOME": str(out),
                "LOCALAPPDATA": str(out / "appdata"),
                "LLAMA_MEMORY_ARCHIVE_DIR": str(out / "archive")})
    args = [str(server), "-m", str(model), "--alias", "fixture", "--offline",
            "--host", "127.0.0.1", "--port", str(port), "--device", "none",
            "-ngl", "0", "--no-kv-offload", "--no-op-offload", "-ctk", "q8_0",
            "-ctv", "q8_0", "-c", "512", "-t", "2", "--chat-template-file", str(template_path)]
    with (out / "server.log").open("xb") as log:
        proc = subprocess.Popen(args, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("server_exited")
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("server_start_timeout")
            manifest["settings_sha256"] = digest(settings)
            write(out / "reference.json", ref)
            write(out / "manifest.json", manifest)
            invoke = loopback_client(f"http://127.0.0.1:{port}/v1/chat/completions")
            baseline = capture(ref, build_hash, invoke)
            write(out / "baseline.json", baseline)
            candidate = capture(ref, build_hash, invoke)
            write(out / "candidate.json", candidate)
            report = compare(baseline, candidate, manifest, minimum=2)
            write(out / "comparison.json", report)
            if not report["passed"]:
                raise RuntimeError("comparison_failed")
            return {"passed": True, "cases": len(cases),
                    "assistant_receipts": sum(t["role"] == "assistant" for c in baseline["cases"]
                                              for t in c["turns"])}
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.server, args.model, args.output)))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(json.dumps({"passed": False, "error_type": type(exc).__name__}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
