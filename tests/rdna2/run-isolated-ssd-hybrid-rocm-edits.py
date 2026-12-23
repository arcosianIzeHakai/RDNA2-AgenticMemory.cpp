#!/usr/bin/env python3
"""Qualify hybrid SSD checkpoint selection on ROCm0 at edited positions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import struct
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
    p.add_argument("--extend-synthetic-context", action="store_true",
                   help="Copy a generated qwen35 test model and increase only its context-length metadata")
    args = p.parse_args()
    root = args.temp_root.resolve(strict=True)
    if os.name != "nt" or root.drive.upper() != "D:":
        raise ValueError("A Windows D: fixture root is required")
    work = Path(tempfile.mkdtemp(prefix="ssd-random-edits-", dir=root))
    print(f"Isolated evidence: {work}", flush=True)
    model = args.model.resolve(strict=True)
    device_env = os.environ.copy()
    for key in ("LLAMA_SHADOW_REFERENCE_TEST_FAULT", "LLAMA_AUTO_SSD_TEST_FAULT"):
        device_env.pop(key, None)
    device_env["HIP_VISIBLE_DEVICES"] = "0"
    inventory = subprocess.run([str(args.server.resolve(strict=True)), "--list-devices"],
        env=device_env, cwd=work, capture_output=True, text=True, timeout=30, check=True)
    devices = re.findall(r"^\s*(ROCm\d+):\s*(.+)$", inventory.stdout, re.MULTILINE)
    if len(devices) != 1 or devices[0][0] != "ROCm0" or "RX 6800 XT" not in devices[0][1]:
        raise RuntimeError("Expected exactly the RX 6800 XT as ROCm0")
    if args.extend_synthetic_context:
        if model.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("Only the small generated test model is supported")
        data = model.read_bytes()
        key = b"qwen35.context_length"
        marker = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 256)
        if data.count(marker) != 1 or b"tokenizer.ggml.model" not in data:
            raise ValueError("Unexpected generated model metadata")
        replacement = marker[:-4] + struct.pack("<I", 8192)
        model = work / "qwen35-test-context-8192.gguf"
        model.write_bytes(data.replace(marker, replacement, 1))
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
        env = device_env.copy()
        for key in ("MSTY_AUTO_SSD_CACHE_DISABLED", "MSTY_AUTO_SSD_CACHE_POLICY",
                    "LLAMA_AUTO_SSD_CACHE_POLICY", "LLAMA_AUTO_SSD_TEST_FAULT"):
            env.pop(key, None)
        env.update(LOCALAPPDATA=str(folder / "appdata"), TEMP=str(folder), TMP=str(folder),
                   LLAMA_MEMORY_ARCHIVE_DIR=str(folder / "archive"))
        command = [str(args.server.resolve(strict=True)), "-m", str(model),
                   "-ngl", "99", "--device", "ROCm0", "-c", "16384", "-b", "128", "-ub", "128", "-ctk", "q8_0",
                   "-ctv", "q8_0", "-fa", "on", "-lm", "dio", "-t", "2", "--jinja",
                   "--chat-template", "chatml", "-lv", "5",
                   "--no-webui", "--ctx-checkpoints", "64", "--checkpoint-min-step", "128",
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
        seed_trace = log.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", seed_trace):
            raise RuntimeError("ROCm model offload was not confirmed")
        created = sorted(set(int(n) for n in re.findall(
            r"created context checkpoint .*?n_tokens =\s*(\d+)", seed_trace)))
        if not created or len(created) >= 64:
            raise RuntimeError("cannot establish the checkpoint history")
        # No pinned anchors are requested by this fixture. Reconstruct the
        # recurrent policy independently, retaining the newest four and then
        # older checkpoints spaced at least 128 tokens apart.
        checkpoints = []
        for boundary in created:
            candidates = checkpoints + [boundary]
            retained = candidates[-4:]
            for older in reversed(candidates[:-4]):
                if retained[0] - older >= 128 and len(retained) < 64:
                    retained.insert(0, older)
            checkpoints = retained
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
            if args.extend_synthetic_context and projection_offset != 0:
                raise RuntimeError("synthetic fixture runtime differs from independent template prefix")
        independently_expected = template_lcp + projection_offset
        eligible = [n for n in checkpoints if n <= independently_expected]
        expected_checkpoint = max(eligible, default=0)
        ranked = re.search(r"auto_ssd recurrent candidate metadata: .*?common_prefix=(\d+) restorable_tokens=(\d+)", trace)
        results.append({"word_edit_position": position, "template_token_lcp": template_lcp,
                        "template_tokens": len(before), "runtime_lexical_prefix": expected,
                        "template_based_expected_prefix": independently_expected,
                        "seed_checkpoints": checkpoints, "expected_checkpoint": expected_checkpoint,
                        "ranked_checkpoint": int(ranked.group(2)) if ranked else 0,
                        "restored_tokens": restored,
                        "passed": bool(ranked and int(ranked.group(1)) == independently_expected == expected
                            and expected_checkpoint > 0 and restored == int(ranked.group(2)) == expected_checkpoint)})
    result = {"schema": 1, "scope": "hybrid Q8 KV ROCm0; one isolated seed and restart per edit",
              "device": devices[0][1],
              "server_sha256": hashlib.file_digest(args.server.open("rb"), "sha256").hexdigest(),
              "trials": results, "passed": all(r["passed"] for r in results)}
    (work / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
