#!/usr/bin/env python3
"""Isolated live ROCm canary lifecycle check. Requires the test-only build."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request


def wait_for(process, state, timeout=25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"fixture server exited {process.returncode}")
        result = state()
        if result:
            return result
        time.sleep(.05)
    raise RuntimeError("fixture server condition timed out")


@contextmanager
def worker(args, stage, fault=None):
    out = args.output
    appdata = out / "appdata"
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1", 0))
        port = port_probe.getsockname()[1]
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("LLAMA_", "GGML_", "MSTY_", "HIP_", "HSA_"))}
    env.update(LOCALAPPDATA=str(appdata), APPDATA=str(appdata), TEMP=str(out), TMP=str(out),
               LLAMA_MEMORY_ARCHIVE_DIR=str(out / "archive"), LLAMA_CACHE=str(out / "cache"),
               HIP_VISIBLE_DEVICES=args.hip_device)
    if fault:
        env["LLAMA_SHADOW_REFERENCE_TEST_FAULT"] = fault
    inventory = subprocess.run([str(args.server), "--list-devices"], cwd=out, env=env,
                               capture_output=True, text=True, check=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if not any(f"ROCm0: {args.expected_device}" in line for line in inventory.stdout.splitlines()):
        raise RuntimeError("fixture ROCm0 device differs from the expected accelerator")
    cmd = [str(args.server), "-m", str(args.model), "--alias", "shadow-fixture", "--offline",
           "--device", "ROCm0", "-ngl", "99", "-np", "1", "-c", "256",
           "-b", "64", "-ub", "64", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-t", "2", "-lv", "10",
           "--chat-template-file", str(out / "fixture.jinja"), "--host", "127.0.0.1", "--port", str(port), "--no-webui"]
    log = out / f"{stage}.log"
    endpoint = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def is_ready():
        try:
            with opener.open(endpoint + "/health", timeout=.5) as res:
                return res.status == 200
        except OSError:
            return False

    with log.open("xb") as handle:
        process = subprocess.Popen(cmd, cwd=out, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            wait_for(process, is_ready)
            wait_for(process, lambda: "ROCm0" in log.read_text(encoding="utf8", errors="replace"))
            yield process, opener, endpoint, log
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def read_marker(worker_state, marker, count=1):
    process, _, _, log = worker_state

    def latest():
        lines = [line for line in log.read_text(encoding="utf8", errors="replace").splitlines() if marker in line]
        return lines if len(lines) >= count else None

    return wait_for(process, latest)


def complete(worker_state):
    _, opener, endpoint, _ = worker_state
    request = urllib.request.Request(endpoint + "/v1/chat/completions", json.dumps({
        "model": "shadow-fixture", "messages": [{"role": "user", "content": "Tiny reply."}],
        "temperature": 0, "max_tokens": 2, "verbose": True, "return_tokens": True,
    }).encode(), {"Content-Type": "application/json", "X-Conversation-Id": "shadow-worker-fixture"})
    try:
        with opener.open(request, timeout=20) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def fingerprints(out):
    root = out / "appdata" / "llama.cpp" / "auto-ssd-cache" / "data"
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file() and not path.name.endswith(".lock")}


def check(args):
    args.output.mkdir(parents=True)
    (args.output / "fixture.jinja").write_text(
        "{% for message in messages %}<|im_start|>{{ message.role }}\n"
        "{{ message.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}", encoding="utf8")

    with worker(args, "healthy") as state:
        idle_matches = read_marker(state, "shadow reference matched:", count=2)
        status, seed = complete(state)
        saved = read_marker(state, "deferred rolling capture:")
        if status != 200 or not any("result=saved" in line for line in saved):
            raise RuntimeError("fixture did not seed a durable snapshot")
    cold = seed["usage"]["prompt_tokens"]
    before = fingerprints(args.output)

    with worker(args, "persistent", "persistent") as state:
        quarantine = read_marker(state, "shadow reference quarantined worker:")
        status, denial = complete(state)
        if status != 503 or "quarantined by a numerical shadow reference mismatch" not in json.dumps(denial):
            raise RuntimeError("fixture request did not hit the shadow reference gate")
    after = fingerprints(args.output)
    if not before or before != after:
        raise RuntimeError("quarantined worker changed the fixture SSD payloads")

    with worker(args, "transient", "transient") as state:
        transient = read_marker(state, "first mismatch was not reproduced")
        read_marker(state, "shadow reference matched:")
        status, recovered = complete(state)
        restore = read_marker(state, "auto_ssd restored:")
        usage = recovered.get("usage", {})
        retained = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        if status != 200 or retained < cold - 1:
            raise RuntimeError("recovering worker failed to restore the expected fixture prefix")

    return {"passed": True, "idle_matches_before_completion": idle_matches[:2],
            "quarantine": quarantine[0], "quarantine_status": 503,
            "snapshot_files_unchanged": len(before), "transient": transient[0],
            "seed_prompt_tokens": cold, "recovered_cached_tokens": retained,
            "recovered_status": status, "recovered_restore": restore[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("server", "model", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--hip-device", default="0")
    parser.add_argument("--expected-device", default="AMD Radeon RX 6800 XT")
    args = parser.parse_args()
    args.server, args.model, args.output = (path.resolve() for path in (args.server, args.model, args.output))
    result = check(args)
    with (args.output / "result.json").open("x", encoding="utf8", newline="\n") as receipt:
        json.dump(result, receipt, indent=2)
        receipt.write("\n")
    print(json.dumps(result))
