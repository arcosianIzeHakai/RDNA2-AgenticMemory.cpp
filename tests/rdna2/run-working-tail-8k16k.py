#!/usr/bin/env python3
"""Regression: the second request in one conversation must succeed at 8K/16K.

The first request forces a document/compaction projection, which persists a
working-tail attachment. Before the fix the RAMPART render pushed that note
past the consumer's 8,192-byte limit, so the next request failed with HTTP 500
"invalid durable working-tail attachment". RAMPART stays at its default
(enabled) setting here.

Usage (Windows host, ROCm build):
  python tests/rdna2/run-working-tail-8k16k.py \
      --server build/phase7-rocm102/bin/llama-server.exe \
      --model D:/models/ornith-1.0-9b-Q8_0.gguf \
      --contexts 8192,16384
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_OUT = REPO / "evidence" / "rdna2-working-tail-2026-12-16"

PLANTED = ("PLANTED_AUDIT_FACT_ALPHA: value=948271 path=D:\\Audit\\alpha\\ledger_v9.dat "
           "caveat=excludes_pending_settlement")
FILLER = ("Technical log segment verifying RDNA2 gfx1030 async DMA queue alignment and SHA256 "
          "Merkle hashing of storage blocks. ") * 8


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def http(url, method="GET", payload=None, headers=None, timeout=900.0):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), time.perf_counter() - started
    except urllib.error.HTTPError as e:
        return e.code, e.read(), time.perf_counter() - started


class Server:
    def __init__(self, server: pathlib.Path, model: pathlib.Path, context: int,
                 state: pathlib.Path, out: pathlib.Path, port: int, rocm_bin: str,
                 rampart: bool = True):
        self.server = server
        self.model = model
        self.context = context
        self.state = state
        self.out = out
        self.port = port
        self.rocm_bin = rocm_bin
        self.rampart = rampart
        self.tag = f"working-tail-{context}" + ("" if rampart else "-norampart")
        self.base = f"http://127.0.0.1:{port}"
        self.proc = None
        self.log_f = None
        self.log_path = out / f"{self.tag}.log"

    def env(self):
        env = os.environ.copy()
        local = self.state / "localappdata"
        archive = self.state / "archive"
        cache = local / "llama.cpp" / "auto-ssd-cache" / "data"
        for d in (local, archive, cache, self.state / "tmp"):
            d.mkdir(parents=True, exist_ok=True)
        policy = self.state / "policy.json"
        if not policy.exists():
            policy.write_text(json.dumps({
                "schema": 4, "prefix_mode": "incremental_pre_prompt_v1",
                "cache_dir": str(cache).replace("\\", "/"),
                "max_file_bytes": 0, "max_model_bytes": 0,
                "reserve_disk_bytes": 0, "reserve_ram_bytes": 512 * 1024 * 1024,
                "entries": []}, indent=2))
        env["LOCALAPPDATA"] = str(local)
        env["LLAMA_AUTO_SSD_CACHE_POLICY"] = str(policy)
        env["LLAMA_MEMORY_ARCHIVE_DIR"] = str(archive)
        env["PATH"] = f"{self.server.parent};{self.rocm_bin};" + env.get("PATH", "")
        env.pop("LLAMA_RUNTIME_WORKSPACE", None)
        return env

    def start(self, timeout_s=300):
        args = [str(self.server), "-m", str(self.model), "-c", str(self.context),
                "-b", "512", "-ub", "64", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
                "-ngl", "99", "-np", "1", "-lm", "dio", "-t", "8", "-tb", "8",
                "--jinja", "--no-webui", "--host", "127.0.0.1", "--port", str(self.port),
                "--timeout", "900", "--ctx-checkpoints", "16", "--checkpoint-min-step", "512"]
        self.log_f = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self.log_f.write(f"\n===== start {time.strftime('%H:%M:%S')} ctx={self.context} =====\n")
        self.log_f.flush()
        self.proc = subprocess.Popen(args, stdout=self.log_f, stderr=subprocess.STDOUT,
                                    env=self.env(), cwd=str(self.out))
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.tag}: server exited rc={self.proc.returncode}")
            try:
                status, raw, _ = http(self.base + "/health", timeout=3)
                if status == 200 and b"ok" in raw:
                    # Keep the default feature stack; RAMPART is on by default.
                    http(self.base + "/v1/runtime", "POST",
                         {"op": "runtime.features.post",
                          "params": {"name": "logit_fingerprint_restore", "enabled": False}})
                    http(self.base + "/v1/runtime", "POST",
                         {"op": "runtime.features.post",
                          "params": {"name": "rampart", "enabled": self.rampart}})
                    return self
            except Exception:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"{self.tag}: health timeout")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10)
        if self.log_f:
            self.log_f.close()
            self.log_f = None

    def log_text(self):
        return self.log_path.read_text(encoding="utf-8", errors="replace") \
            if self.log_path.exists() else ""


def chat(server: Server, messages, conv: str, max_tokens: int):
    body = {"model": "local", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.0, "seed": 42}
    headers = {"X-Conversation-Id": conv, "X-Llama-Conversation-Id": conv,
               "X-Llama-Profile-Id": "working-tail", "X-Llama-Branch-Id": "main"}
    status, raw, dt = http(server.base + "/v1/chat/completions", "POST", body, headers)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"raw": raw[:400].decode("utf-8", "replace")}
    return status, parsed, dt


BOUNDED_LINE = re.compile(
    r"working-tail note bounded for persistence: full_bytes=(\d+) kept_bytes=(\d+) "
    r"archive=(\S+) key=(\S+)")


def run_context(args, context: int, result: list):
    out = pathlib.Path(args.out)
    state = out / "state" / f"working-tail-{context}"
    shutil.rmtree(state, ignore_errors=True)
    server = Server(pathlib.Path(args.server), pathlib.Path(args.model), context,
                    state, out, args.port, args.rocm_bin, rampart=args.rampart)
    conv = f"working-tail-regression-{context}"
    record = {"context": context, "conversation": conv,
              "server_sha256": sha256_file(pathlib.Path(args.server)),
              "rampart": "enabled" if args.rampart else "disabled"}
    reps = max(8, (context // 280) * 2)
    doc = PLANTED + "\n" + FILLER * reps
    messages = [{"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": doc + "\nReply with the single word READY."}]
    try:
        server.start()
        status1, reply1, dt1 = chat(server, messages, conv, max_tokens=8)
        record["first_request_http"] = status1
        record["first_request_s"] = round(dt1, 3)
        record["first_request_timings"] = reply1.get("timings")
        if status1 != 200:
            record["error"] = f"first request failed: {json.dumps(reply1)[:800]}"
            result.append(record)
            return
        messages.append({"role": "assistant",
                         "content": (reply1.get("choices") or [{}])[0].get("message", {}).get("content") or " "})
        messages.append({"role": "user",
                         "content": "Recall PLANTED_AUDIT_FACT_ALPHA: exact value, path and caveat."})
        status2, reply2, dt2 = chat(server, messages, conv, max_tokens=64)
        record["second_request_http"] = status2
        record["second_request_s"] = round(dt2, 3)
        record["second_request_timings"] = reply2.get("timings")
        record["second_request_error"] = None if status2 == 200 else json.dumps(reply2)[:400]
        answer = json.dumps(reply2)
        record["recall_value"] = "948271" in answer
        record["recall_caveat"] = "excludes_pending_settlement" in answer
        log = server.log_text()
        bounded = [{"full_bytes": int(m.group(1)), "kept_bytes": int(m.group(2)),
                    "archive": m.group(3), "key": m.group(4)}
                   for m in BOUNDED_LINE.finditer(log)]
        record["bounded_notes"] = bounded
        record["bounded_notes_count"] = len(bounded)
        record["max_kept_bytes"] = max((b["kept_bytes"] for b in bounded), default=0)
        record["all_kept_within_limit"] = all(b["kept_bytes"] <= 8192 for b in bounded)
        record["truncation_observed"] = any(b["full_bytes"] > 8192 for b in bounded)
        record["invalid_attachment_errors"] = log.count("invalid durable working-tail attachment")
        record["pass"] = (status1 == 200 and status2 == 200 and
                          record["all_kept_within_limit"] and
                          record["invalid_attachment_errors"] == 0 and
                          (record["truncation_observed"] or not args.rampart))
    finally:
        server.stop()
    result.append(record)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=str(REPO / "build" / "phase7-rocm102" / "bin" / "llama-server.exe"))
    ap.add_argument("--model", default=r"D:\models\ornith-1.0-9b-Q8_0.gguf")
    ap.add_argument("--rocm-bin", default=str(REPO / "toolchain" / "rocm-10.2.0-gfx103x" / "bin"))
    ap.add_argument("--contexts", default="8192,16384")
    ap.add_argument("--rampart", choices=("on", "off"), default="on")
    ap.add_argument("--port", type=int, default=18302)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--result-name", default="working-tail-8k16k.json")
    args = ap.parse_args()
    args.rampart = args.rampart == "on"
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = []
    for context in [int(part) for part in args.contexts.split(",") if part.strip()]:
        print(f"[working-tail] context {context} ...", flush=True)
        try:
            run_context(args, context, result)
        except Exception as e:
            result.append({"context": context, "pass": False,
                           "error": f"{type(e).__name__}: {e}"})
        print(json.dumps(result[-1], indent=2, default=str)[:2500], flush=True)
    path = out / args.result_name
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(f"[working-tail] wrote {path}", flush=True)
    return 0 if all(r.get("pass") for r in result) else 1


if __name__ == "__main__":
    sys.exit(main())
