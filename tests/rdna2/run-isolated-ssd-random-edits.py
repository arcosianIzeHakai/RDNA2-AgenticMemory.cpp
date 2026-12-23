#!/usr/bin/env python3
"""Qualify dense SSD prefix reuse at deterministic edited prompt positions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--temp-root", type=Path, required=True)
    args = p.parse_args()
    root = args.temp_root.resolve(strict=True)
    if os.name != "nt" or root.drive.upper() != "D:":
        raise ValueError("A Windows D: fixture root is required")
    work = Path(tempfile.mkdtemp(prefix="ssd-random-edits-", dir=root))
    print(f"Isolated evidence: {work}", flush=True)
    rng = random.Random(1267)
    words = "bird river garden window stone forest cloud meadow lantern bridge morning silver".split()
    original = [rng.choice(words) for _ in range(1000)]
    results = []
    projection_offset = None

    for trial, position in enumerate((137, 391, 733)):
        folder = work / f"trial-{trial}"
        folder.mkdir()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        env = os.environ.copy()
        for key in ("MSTY_AUTO_SSD_CACHE_DISABLED", "MSTY_AUTO_SSD_CACHE_POLICY",
                    "LLAMA_AUTO_SSD_CACHE_POLICY", "LLAMA_AUTO_SSD_TEST_FAULT"):
            env.pop(key, None)
        env.update(LOCALAPPDATA=str(folder / "appdata"), TEMP=str(folder), TMP=str(folder),
                   LLAMA_MEMORY_ARCHIVE_DIR=str(folder / "archive"))
        command = [str(args.server.resolve(strict=True)), "-m", str(args.model.resolve(strict=True)),
                   "-ngl", "0", "-c", "16384", "-b", "128", "-ub", "128", "-ctk", "q8_0",
                   "-ctv", "q8_0", "-fa", "on", "-lm", "dio", "-t", "2", "--jinja",
                   "--no-webui", "--ctx-checkpoints", "8", "--checkpoint-min-step", "128",
                   "--host", "127.0.0.1", "--port", str(port)]
        headers = {"Content-Type": "application/json", "X-Llama-Profile-Id": "edit-test",
                   "X-Llama-Conversation-Id": "isolated-edit", "X-Llama-Branch-Id": "main"}
        log = folder / "server.log"

        def request(path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, headers)
            with urllib.request.urlopen(req, timeout=150) as response:
                return json.loads(response.read())

        def stop(proc):
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)

        def launch():
            with log.open("ab") as output:
                proc = subprocess.Popen(command, cwd=folder, env=env, stdout=output,
                                        stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                for _ in range(150):
                    if proc.poll() is not None:
                        break
                    try:
                        request("/health")
                        request("/v1/runtime", {"op": "runtime.features.post",
                                "params": {"name": "rampart", "enabled": False}})
                        return proc
                    except OSError:
                        time.sleep(.2)
                raise RuntimeError("server did not become healthy")
            except BaseException:
                stop(proc)
                raise

        def messages(words_list):
            return [{"role": "system", "content": "Read the supplied sequence carefully."},
                    {"role": "user", "content": " ".join(words_list)}]

        def chat(msg):
            return request("/v1/chat/completions", {"messages": msg, "max_tokens": 1,
                                                    "temperature": 0, "stream": False})

        def rendered_tokens(msg):
            prompt = request("/apply-template", {"messages": msg})["prompt"]
            return request("/tokenize", {"content": prompt, "add_special": True,
                                         "parse_special": True})["tokens"]

        edited = original.copy()
        edited[position] = "zeppelin"  # absent from the seeded vocabulary
        seed_messages, edited_messages = messages(original), messages(edited)
        proc = launch()
        try:
            before, after = rendered_tokens(seed_messages), rendered_tokens(edited_messages)
            template_lcp = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b),
                                min(len(before), len(after)))
            if not 0 < template_lcp < len(before) - 1:
                raise RuntimeError("edit did not change an interior rendered token")
            chat(seed_messages)
        finally:
            stop(proc)
        offset = log.stat().st_size
        proc = launch()
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(chat, edited_messages)
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    with log.open("rb") as f:
                        f.seek(offset)
                        trace = f.read().decode("utf-8", "replace")
                    match = re.search(r"auto_ssd restored: .*?kind=rolling_\w+ tokens=(\d+)", trace)
                    if match:
                        break
                    if pending.done():
                        pending.result()
                        raise RuntimeError("request completed without rolling restore")
                    time.sleep(.1)
                else:
                    raise RuntimeError("no rolling restore within deadline")
            finally:
                stop(proc)
        comparisons = []
        for line in trace.splitlines():
            if "cache prefix comparison: " not in line:
                continue
            try:
                entry = json.loads(line.split("cache prefix comparison: ", 1)[1])
                if entry.get("source_kind", "").startswith("rolling_") and entry.get("relationship") == "mismatch":
                    comparisons.append(entry)
            except ValueError:
                continue
        restored = int(match.group(1))
        if not comparisons:
            raise RuntimeError("no authenticated rolling prefix comparison")
        expected = max(min(c["common_prefix_tokens"], c["requested_token_count"] - 1) for c in comparisons)
        # The runtime can prepend archive context absent from /apply-template.
        # Calibrate its offset once, then require the remaining edits to agree.
        if projection_offset is None:
            projection_offset = expected - template_lcp
        independently_expected = template_lcp + projection_offset
        results.append({"word_edit_position": position, "template_token_lcp": template_lcp,
                        "template_tokens": len(before), "runtime_expected_dense_prefix": expected,
                        "template_based_expected_prefix": independently_expected,
                        "restored_tokens": restored,
                        "passed": restored == expected == independently_expected})
    result = {"schema": 1, "scope": "dense Q8 KV CPU; one isolated seed and restart per edit",
              "server_sha256": hashlib.file_digest(args.server.open("rb"), "sha256").hexdigest(),
              "trials": results, "passed": all(r["passed"] for r in results)}
    (work / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
