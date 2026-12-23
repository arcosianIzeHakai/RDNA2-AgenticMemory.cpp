#!/usr/bin/env python3
"""Exercise opt-in SSD fault seams against a fresh CPU-only cache namespace."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("selected_precommit", "commit_after_publish"), required=True)
    args = parser.parse_args()
    root = args.temp_root.resolve(strict=True)
    if root.drive.upper() != "D:" or os.name != "nt":
        raise ValueError("A Windows D: fixture root is required")
    work = Path(tempfile.mkdtemp(prefix="ssd-candidate-fault-", dir=root))
    print(f"Isolated evidence: {work}", flush=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = os.environ.copy()
    for key in ("MSTY_AUTO_SSD_CACHE_DISABLED", "MSTY_AUTO_SSD_CACHE_POLICY",
                "LLAMA_AUTO_SSD_CACHE_POLICY", "LLAMA_AUTO_SSD_TEST_FAULT"):
        env.pop(key, None)
    env.update(LOCALAPPDATA=str(work / "appdata"), TEMP=str(work), TMP=str(work),
               LLAMA_MEMORY_ARCHIVE_DIR=str(work / "archive"))
    command = [str(args.server.resolve(strict=True)), "-m", str(args.model.resolve(strict=True)),
               "-ngl", "0", "-c", "8192", "-b", "128", "-ub", "128", "-ctk", "q8_0",
               "-ctv", "q8_0", "-fa", "on", "-lm", "dio", "-t", "2", "--jinja",
               "--no-webui", "--ctx-checkpoints", "8", "--checkpoint-min-step", "128",
               "--host", "127.0.0.1", "--port", str(port)]
    headers = {"Content-Type": "application/json", "X-Llama-Profile-Id": "fault-test",
               "X-Llama-Conversation-Id": "isolated-fault", "X-Llama-Branch-Id": "main"}
    log = work / "server.log"

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, headers)
        try:
            with urllib.request.urlopen(req, timeout=75) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def stop(proc):
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=15)

    def launch(fault=False):
        child_env = env.copy()
        if fault:
            child_env["LLAMA_AUTO_SSD_TEST_FAULT"] = args.phase
        with log.open("ab") as output:
            proc = subprocess.Popen(command, cwd=work, env=child_env, stdout=output,
                                    stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    break
                try:
                    if request("/health")[0] == 200:
                        status, _ = request("/v1/runtime", {"op": "runtime.features.post",
                            "params": {"name": "rampart", "enabled": False}})
                        if status != 200:
                            raise RuntimeError("isolated feature setup failed")
                        return proc
                except OSError:
                    pass
                time.sleep(.2)
            raise RuntimeError("isolated server did not become healthy")
        except BaseException:
            stop(proc)
            raise

    def chat(messages):
        return request("/v1/chat/completions", {"messages": messages, "max_tokens": 8,
                                                "temperature": 0, "stream": False})

    def observe_restart(messages, proc, offset, fault=False):
        # The restore log is emitted after native commit. Stop this owned server
        # at the observed boundary to avoid waiting for unrelated projected text.
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(chat, messages)
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    with log.open("rb") as f:
                        f.seek(offset)
                        observed = f.read().decode("utf-8", "replace")
                    marker = f"auto_ssd test fault: {args.phase}"
                    rolling = re.search(r"auto_ssd restored: .*?kind=rolling_\w+ tokens=([1-9]\d*)", observed)
                    if (not fault or marker in observed) and rolling:
                        return None, {}, observed, int(rolling.group(1))
                    if pending.done():
                        status, response = pending.result()
                        return status, response, observed, 0
                    time.sleep(.1)
                raise RuntimeError("restart did not reach a bounded restore outcome")
            finally:
                stop(proc)

    def rolling_exists():
        for node in (work / "appdata").glob("**/nodes/*.json"):
            try:
                if json.loads(json.loads(node.read_bytes())["user_metadata"])["kind"].startswith("rolling_"):
                    return True
            except (ValueError, KeyError):
                continue
        return False

    result = {"schema": 1, "phase": args.phase, "passed": False,
              "server_sha256": hashlib.file_digest(args.server.open("rb"), "sha256").hexdigest(),
              "scope": "isolated CPU runtime fault and clean restart"}
    try:
        messages = [{"role": "system", "content": "Once upon a time, Lily lived in a small house. " * 20},
                    {"role": "user", "content": "Tell Lily a story about a bird. " * 8}]
        proc = launch()
        try:
            status, response = chat(messages)
            if status != 200:
                raise RuntimeError(f"seed HTTP {status}")
            messages += [{"role": "assistant", "content": response["choices"][0]["message"].get("content") or ""},
                         {"role": "user", "content": "Add one short line about the bird."}]
            for _ in range(100):
                if rolling_exists():
                    break
                time.sleep(.2)
            else:
                raise RuntimeError("rolling snapshot not published")
        finally:
            stop(proc)
        offset = log.stat().st_size
        proc = launch(True)
        fault_status, fault, fault_log, fault_tokens = observe_restart(messages, proc, offset, True)
        injected = f"auto_ssd test fault: {args.phase}" in fault_log
        after_fault = fault_log.split(f"auto_ssd test fault: {args.phase}", 1)[-1]
        required_match = re.search(r"auto_ssd shorter candidate skipped: .*?required=(\d+)", after_fault)
        if not required_match:
            required_match = re.search(r"auto_ssd required restore failed: .*?expected_prefix=(\d+)", after_fault)
        if not required_match:
            required_match = re.search(r"auto_ssd candidate rejected before commit: .*?tokens=(\d+)", after_fault)
        required = int(required_match.group(1)) if required_match else 0
        published = [int(n) for n in re.findall(r"auto_ssd restored: .*? tokens=(\d+)", after_fault)]
        shorter_skipped = "auto_ssd shorter candidate skipped:" in after_fault
        coverage_ok = required > 0 and bool(published) and all(n >= required for n in published)
        refused = fault_status in (500, 503) and "required SSD prefix restore failed" in str(fault.get("error"))
        recovered = (fault_tokens > 0
                     and "required SSD prefix restore failed" not in fault_log)
        blocked = refused and "model prefill blocked" in fault_log
        blocked_log = "model prefill blocked" in fault_log
        if blocked_log:
            blocked_at = fault_log.index("model prefill blocked")
            restored_at = fault_log.find("auto_ssd restored:", blocked_at)
            between = fault_log[blocked_at:restored_at] if restored_at >= 0 else fault_log[blocked_at:]
            recovered = recovered and "prompt processing, n_tokens" not in between
        if args.phase == "commit_after_publish":
            recovered = recovered and blocked_log and after_fault.index("model prefill blocked") < after_fault.index("auto_ssd restored:")
        result.update(fault_status=fault_status, injected=injected, required_restore_refused=refused,
                      prefill_blocked=blocked_log, verified_recovery=recovered,
                      required_tokens=required, published_tokens=published,
                      shorter_candidate_skipped=shorter_skipped, coverage_ok=coverage_ok)
        offset = log.stat().st_size
        proc = launch()
        status, _, _, restored_tokens = observe_restart(messages, proc, offset)
        result.update(recovery_status=status, restored_rolling_tokens=restored_tokens)
        result["passed"] = bool(injected and coverage_ok and
                                (shorter_skipped or args.phase == "commit_after_publish") and
                                (blocked or recovered) and
                                result["restored_rolling_tokens"] > 0)
    except Exception as error:
        result["error"] = str(error)
    (work / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
