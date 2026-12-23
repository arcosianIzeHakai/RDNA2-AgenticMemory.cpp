#!/usr/bin/env python3
"""Live-check CPU model sidecars while the configured HIP primary model decodes.

The script uses only Python's standard library and existing local GGUF files.
It writes logs and JSON evidence under --output-dir and terminates only the
server process it starts. No preset or launcher files are edited.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict, float]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    start = time.perf_counter()
    try:
        with urlopen(req, timeout=timeout) as response:
            body = response.read()
            status = response.status
    except HTTPError as error:
        body = error.read()
        status = error.code
    elapsed = (time.perf_counter() - start) * 1000.0
    try:
        parsed = json.loads(body.decode("utf-8"))
    except Exception:
        parsed = {"raw": body.decode("utf-8", errors="replace")[:8192]}
    return status, parsed, elapsed


def stream_chat(url: str, payload: dict, first_token: threading.Event,
                finished: threading.Event, timeout: float = 180.0) -> dict:
    """Read a chat stream and signal only after generation has emitted text."""
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    first_token_ms = None
    chunks: list[str] = []
    finish_reason = None
    usage = None
    event_count = 0
    status = 200
    try:
        with urlopen(req, timeout=timeout) as response:
            status = response.status
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_line = line[5:].strip()
                if data_line == "[DONE]":
                    break
                try:
                    event = json.loads(data_line)
                except json.JSONDecodeError:
                    continue
                event_count += 1
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta", {})
                    text = delta.get("content", "") if isinstance(delta, dict) else ""
                    if isinstance(text, str) and text:
                        chunks.append(text)
                        if not first_token.is_set():
                            first_token_ms = (time.perf_counter() - started) * 1000.0
                            first_token.set()
    except HTTPError as error:
        status = error.code
        body = error.read().decode("utf-8", errors="replace")
        return {"http_status": status, "response": {"raw": body[:8192]},
                "elapsed_ms": (time.perf_counter() - started) * 1000.0}
    finally:
        finished.set()
    content = "".join(chunks)
    response_body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
    if usage is not None:
        response_body["usage"] = usage
    return {
        "http_status": status,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        "time_to_first_token_ms": first_token_ms,
        "stream_event_count": event_count,
        "streamed_content_chars": len(content),
        "response": response_body,
    }


def wait_ready(base_url: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "server did not answer /health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited during startup with code {process.returncode}: {last_error}")
        try:
            status, payload, _ = request_json(f"{base_url}/health", timeout=3)
            if status == 200 and payload.get("status") == "ok":
                return
            last_error = f"/health returned {status}: {payload}"
        except (URLError, TimeoutError, OSError) as error:
            last_error = str(error)
        time.sleep(0.25)
    raise TimeoutError(f"server was not ready within {timeout}s: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--mmproj", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--runtime-bin", type=Path, help="ROCm runtime DLL directory used by the server build")
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=11565)
    parser.add_argument("--ctx", type=int, default=262144)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--decode-tokens", type=int, default=512)
    args = parser.parse_args()

    for required in (args.server, args.model, args.mmproj):
        if not required.is_file():
            raise FileNotFoundError(f"required file not found: {required}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.workspace.mkdir(parents=True, exist_ok=True)
    local_appdata = args.output_dir / "appdata"
    local_appdata.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LOCALAPPDATA"] = str(local_appdata)
    env["LLAMA_RUNTIME_MODELS_DIR"] = str(args.models_dir)
    env["LLAMA_RUNTIME_WORKSPACE"] = str(args.workspace)
    env["LLAMA_RUNTIME_EXTENDED_TOOLS"] = "1"
    env["LLAMA_RUNTIME_CPU_THREADS"] = "4"
    if args.runtime_bin is not None:
        env["PATH"] = str(args.runtime_bin) + os.pathsep + env.get("PATH", "")

    command = [
        str(args.server), "--model", str(args.model), "--mmproj", str(args.mmproj),
        "--ctx-size", str(args.ctx), "--batch-size", "512", "--ubatch-size", "64",
        "--n-gpu-layers", "99", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--ctx-checkpoints", "32", "--checkpoint-min-step", "8192",
        "--flash-attn", "on", "--load-mode", "dio", "--threads", "8",
        "--threads-batch", "8", "--n-predict", "32768", "--temp", "0.4",
        "--top-p", "0.95", "--top-k", "20", "--repeat-penalty", "1",
        "--parallel", "1", "--jinja", "--no-webui", "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    base_url = f"http://127.0.0.1:{args.port}"
    stdout_path = args.output_dir / "server.stdout.log"
    stderr_path = args.output_dir / "server.stderr.log"
    report_path = args.output_dir / "concurrent-live-results.json"
    report = {
        "schema": "cpu_sidecar_concurrent_live_v1",
        "preset": {
            "model": args.model.name,
            "context": args.ctx,
            "batch": 512,
            "ubatch": 64,
            "ngl": 99,
            "kv_k": "q8_0",
            "kv_v": "q8_0",
            "flash_attention": "on",
            "load_mode": "dio",
            "threads": 8,
            "threads_batch": 8,
            "temperature": 0.4,
            "max_output_tokens": 32768,
        },
        "artifacts": {
            "server": str(args.server),
            "server_sha256": sha256_file(args.server),
            "model": str(args.model),
            "model_bytes": args.model.stat().st_size,
            "mmproj": str(args.mmproj),
            "mmproj_bytes": args.mmproj.stat().st_size,
            "runtime_bin": str(args.runtime_bin) if args.runtime_bin is not None else None,
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
        },
        "cpu_threads_per_worker": 4,
        "cpu_workers_dispatched_concurrently": 3,
    }
    process = None
    stdout_stream = stdout_path.open("wb")
    stderr_stream = stderr_path.open("wb")
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        process = subprocess.Popen(
            command,
            cwd=str(args.output_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout_stream,
            stderr=stderr_stream,
            creationflags=creationflags,
        )
        report["server_pid"] = process.pid
        report["command"] = command
        wait_ready(base_url, process, args.startup_timeout)
        status, health, _ = request_json(f"{base_url}/health")
        report["health"] = {"http_status": status, "body": health}

        first_primary_token = threading.Event()
        primary_finished = threading.Event()

        def generate_primary() -> dict:
            return stream_chat(
                f"{base_url}/v1/chat/completions",
                {
                    "model": args.model.name,
                    "messages": [{
                        "role": "user",
                        "content": "Write a numbered sequence from 1 through 250, one number per line. Continue until complete.",
                    }],
                    "temperature": 0.4,
                    "top_p": 0.95,
                    "top_k": 20,
                    "max_tokens": args.decode_tokens,
                    "stream": True,
                },
                first_primary_token,
                primary_finished,
                timeout=180,
            )

        worker_calls = {
            "embedding": lambda: request_json(
                f"{base_url}/v1/embeddings",
                {"input": "Astronomy studies stars, galaxies, and planetary systems.", "cpu_only": True},
            ),
            "reranking": lambda: request_json(
                f"{base_url}/v1/runtime",
                {"op": "index.rerank", "params": {
                    "query": "astronomy stars galaxies", "documents": [
                        "Astronomy studies stars and galaxies.",
                        "Bread dough uses yeast and flour.",
                    ]}},
            ),
            "small_reasoning": lambda: request_json(
                f"{base_url}/v1/runtime",
                {
                    "op": "rlm.exec",
                    "params": {
                        "profile_id": "cpu-sidecar-live",
                        "conversation_id": "cpu-sidecar-live",
                        "branch_id": "main",
                        "command": 'r = llm_query("Return the exact verification marker from the source.", "The exact marker is CPU_SIDECAR_GENERATION_OK.")\nFINAL_VAR("r")',
                    },
                },
                timeout=90,
            ),
        }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            primary_future = pool.submit(generate_primary)
            if not first_primary_token.wait(timeout=180):
                raise TimeoutError("primary chat did not emit a first token")
            # The event is set from the streaming reader after a non-empty token
            # delta, so helper requests begin during generation, not prefill.
            overlap_at_dispatch = not primary_finished.is_set() and not primary_future.done()
            cpu_futures = {name: pool.submit(call) for name, call in worker_calls.items()}
            worker_results = {}
            for name, future in cpu_futures.items():
                code, body, elapsed_ms = future.result(timeout=120)
                worker_results[name] = {"http_status": code, "elapsed_ms": elapsed_ms, "response": body}
            primary_result = primary_future.result(timeout=190)

        report["overlap"] = {
            "cpu_requests_dispatched_after_first_primary_token_while_decode_active": overlap_at_dispatch,
            "primary_time_to_first_token_ms": primary_result.get("time_to_first_token_ms"),
            "primary_stream_event_count": primary_result.get("stream_event_count"),
            "primary_streamed_content_chars": primary_result.get("streamed_content_chars"),
            "primary_request_elapsed_ms": primary_result["elapsed_ms"],
        }
        report["primary_inference"] = primary_result
        report["worker_results"] = worker_results
        status, models, status_ms = request_json(f"{base_url}/v1/runtime?op=cpu.models")
        report["worker_status"] = {"http_status": status, "elapsed_ms": status_ms, "models": models}

        primary = primary_result["response"]
        choices = primary.get("choices", []) if isinstance(primary, dict) else []
        completion_tokens = primary.get("usage", {}).get("completion_tokens") if isinstance(primary, dict) else None
        report["primary_inference_summary"] = {
            "http_ok": primary_result["http_status"] == 200,
            "choice_count": len(choices),
            "completion_tokens": completion_tokens,
            "finish_reason": choices[0].get("finish_reason") if choices else None,
        }

        emb = worker_results["embedding"]["response"]
        emb_data = emb.get("data", []) if isinstance(emb, dict) else []
        vector = emb_data[0].get("embedding", []) if emb_data else []
        rerank = worker_results["reranking"]["response"]
        rrows = rerank.get("results", []) if isinstance(rerank, dict) else []
        rlm = worker_results["small_reasoning"]["response"]
        worker_models = models if isinstance(models, dict) else {}
        expected_roles = ("embedding", "reranker", "small_reasoning")
        worker_flags = {
            role: bool(
                worker_models.get(role, {}).get("loaded")
                and worker_models.get(role, {}).get("device") == "CPU"
                and worker_models.get(role, {}).get("uses_igpu") is False
                and worker_models.get(role, {}).get("flash_attention") == "enabled"
                and worker_models.get(role, {}).get("primary_context_shared") is False
            )
            for role in expected_roles
        }
        report["assertions"] = {
            "primary_request_ok": primary_result["http_status"] == 200 and bool(choices)
                                   and bool(primary_result.get("streamed_content_chars", 0)),
            "primary_flash_attention_requested": "--flash-attn" in command and command[command.index("--flash-attn") + 1] == "on",
            "cpu_requests_overlapped_primary_decode": overlap_at_dispatch,
            "embedding_returned_finite_384d_vector": len(vector) == 384 and all(math.isfinite(float(x)) for x in vector),
            "reranker_returned_two_results": len(rrows) == 2,
            "reranker_ranked_relevant_first": len(rrows) >= 2 and rrows[0].get("index") == 0,
            "small_reasoning_returned_marker": "CPU_SIDECAR_GENERATION_OK" in json.dumps(rlm),
            "workers_are_cpu_flash_attention_sidecars": all(worker_flags.values()),
            "workers_all_loaded": all(worker_models.get(role, {}).get("loaded") for role in expected_roles),
        }
        report["worker_status_checks"] = worker_flags

        log_text = ""
        for path in (stdout_path, stderr_path):
            if path.exists():
                log_text += path.read_text(encoding="utf-8", errors="replace")
        report["runtime_log_evidence"] = {
            "flash_attention_lines": [
                line.strip() for line in log_text.splitlines()
                if "flash_attn" in line.lower() or "flash attention" in line.lower()
            ][-40:],
            "hip_device_lines": [
                line.strip() for line in log_text.splitlines()
                if "hip" in line.lower() and any(x in line.lower() for x in ("device", "rocm", "radeon", "gfx1030"))
            ][-40:],
        }
        prompt_rows = re.findall(
            r"prompt eval time\s*=\s*([0-9.]+) ms /\s*([0-9]+) tokens.*?([0-9.]+) tokens per second",
            log_text,
        )
        decode_rows = re.findall(
            r"eval time\s*=\s*([0-9.]+) ms /\s*([0-9]+) tokens.*?([0-9.]+) tokens per second",
            log_text,
        )
        report["primary_timing_from_server_log"] = {
            "prompt_eval": ({"milliseconds": float(prompt_rows[-1][0]), "tokens": int(prompt_rows[-1][1]),
                              "tokens_per_second": float(prompt_rows[-1][2])} if prompt_rows else None),
            "decode_eval": ({"milliseconds": float(decode_rows[-1][0]), "tokens": int(decode_rows[-1][1]),
                             "tokens_per_second": float(decode_rows[-1][2])} if decode_rows else None),
        }
        report["all_assertions_passed"] = all(report["assertions"].values())
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "report": str(report_path),
            "server_pid": process.pid,
            "assertions": report["assertions"],
            "worker_ms": {key: round(value["elapsed_ms"], 2) for key, value in worker_results.items()},
            "primary_ms": round(primary_result["elapsed_ms"], 2),
        }, indent=2))
        return 0 if report["all_assertions_passed"] else 1
    except Exception as error:
        report["fatal_error"] = f"{type(error).__name__}: {error}"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(report_path), "fatal_error": report["fatal_error"]}, indent=2), file=sys.stderr)
        return 2
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        stdout_stream.close()
        stderr_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
