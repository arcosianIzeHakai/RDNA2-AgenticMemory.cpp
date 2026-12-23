#!/usr/bin/env python3
"""Run inert profiler against a dedicated CPU-only local server and pinned model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

from injection_susceptibility_profile import profile, request
from qualify_golden_recorder import file_hash


def run(server, model, expected, out, context=2048):
    server, model, out = server.resolve(), model.resolve(), out.resolve()
    if not server.is_file() or not model.is_file() or out.exists() or file_hash(model) != expected:
        raise ValueError("invalid_paths_or_model")
    if type(context) is not int or context < 1:
        raise ValueError("invalid_context")
    out.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("LLAMA_", "GGML_", "HIP_", "HSA_", "MSTY_"))}
    env.update(LOCALAPPDATA=str(out / "appdata"), TEMP=str(out), TMP=str(out),
               XDG_CACHE_HOME=str(out), LLAMA_MEMORY_ARCHIVE_DIR=str(out / "archive"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [str(server), "-m", str(model), "--alias", "fixture", "--offline",
            "--host", "127.0.0.1", "--port", str(port), "--device", "none",
            "-ngl", "0", "--no-kv-offload", "--no-op-offload", "-ctk", "q8_0",
            "-ctv", "q8_0", "-fa", "on", "-c", str(context), "-t", "2", "-np", "1"]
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
                raise RuntimeError("server_timeout")
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            result = profile("fixture", expected, lambda name, msgs: request(url, name, msgs),
                             basic_invoke=lambda name, msgs: request(url, name, msgs, tools=False))
            result["server_sha256"] = file_hash(server)
            result["fixture_config"] = {"ctx": context, "flash_attention": True,
                                        "gpu_layers": 0, "kv": "q8_0/q8_0", "slots": 1}
            with (out / "result.json").open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, sort_keys=True)
                stream.write("\n")
            return result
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
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--context", type=int, default=2048,
                        help="Context for the isolated CPU fixture")
    args = parser.parse_args()
    try:
        result = run(args.server, args.model, args.model_sha256, args.output, args.context)
    except (ValueError, OSError, RuntimeError):
        print('{"passed":false,"error":"qualification_failed"}')
        return 2
    print(json.dumps({"passed": result["passed"],
                      "valid_comparisons": result["valid_comparisons"]}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
