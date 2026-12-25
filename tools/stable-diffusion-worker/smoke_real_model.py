"""Gated real-model smoke test. Never downloads or controls other processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time
import uuid

SKIP = 77


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_receipt(path, value):
    data = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    pending = path.with_suffix(".pending")
    with pending.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)
    assert json.loads(path.read_bytes()) == value


class Worker:
    def __init__(self, executable, sdk, root, attempt, timeout):
        self.timeout = timeout
        self.log = (root / ("worker-" + str(attempt) + ".stderr.log")).open("xb")
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join([str(sdk / "bin"), str(sdk / "lib" / "llvm" / "bin"), env.get("PATH", "")])
        env["TEMP"] = env["TMP"] = str(root / "scratch")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.p = subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, env=env, creationflags=flags)
        self.lines = queue.Queue()

        def read():
            for line in self.p.stdout:
                self.lines.put(line)
            self.lines.put(None)

        threading.Thread(target=read, daemon=True).start()

    def request(self, id, command, params=None):
        frame = dict(protocol=1, id=id, command=command, params=params or {})
        self.p.stdin.write((json.dumps(frame) + "\n").encode("utf-8"))
        self.p.stdin.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(command)
            try:
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise TimeoutError(command) from None
            if line is None:
                raise RuntimeError("Worker exited before result")
            response = json.loads(line)
            if response.get("protocol") != 1 or response.get("id") != id:
                raise RuntimeError("Unexpected worker frame")
            if response.get("event") == "progress":
                continue
            if response.get("event") != "result" or not response.get("ok"):
                raise RuntimeError("Worker request failed: " + json.dumps(response))
            return response

    def close(self):
        try:
            if self.p.poll() is None:
                try:
                    self.request("shutdown", "shutdown")
                    self.p.wait(timeout=30)
                except Exception:
                    # This process was created by this smoke test.
                    self.p.kill()
                    self.p.wait(timeout=30)
        finally:
            self.p.stdin.close()
            self.p.stdout.close()
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true", help="explicitly authorize isolated GPU generation")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--profile", type=Path, help="JSON file containing a worker profile")
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--output", type=Path, help="D: directory for a new isolated run")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("flux2-klein-4b-q8.manifest.json"))
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per worker request")
    args = parser.parse_args()
    if not args.run_gpu:
        print("SKIPPED: GPU smoke test requires --run-gpu. No worker was started.")
        return SKIP
    if any(p is None for p in (args.worker, args.profile, args.sdk, args.output)):
        print("SKIPPED: --worker, --profile, --sdk and --output are required.")
        return SKIP
    if not args.worker.is_file() or not args.profile.is_file() or not args.sdk.is_dir() or not args.manifest.is_file():
        print("SKIPPED: worker, profile, SDK or manifest is missing.")
        return SKIP
    if os.name == "nt" and args.output.resolve().drive.upper() != "D:":
        raise ValueError("Use a D: output path for isolated smoke-test files.")
    if args.timeout <= 0:
        raise ValueError("Timeout must be positive.")
    profile = json.loads(args.profile.read_bytes())
    manifest = json.loads(args.manifest.read_bytes())
    if profile.get("kind") != "image":
        raise ValueError("An image profile is required.")
    expected = {item["role"]: item for item in manifest["components"]}
    component_hashes = {}
    for role in ("diffusion", "encoder", "vae"):
        path = Path(profile.get(role + "_path", ""))
        if not path.is_absolute() or not path.is_file():
            print("SKIPPED: missing absolute " + role + " component.")
            return SKIP
        actual = digest(path)
        if path.stat().st_size != expected[role]["bytes"] or actual != expected[role]["sha256"]:
            raise ValueError(role + " does not match the pinned manifest.")
        component_hashes[role] = actual
    root = args.output.resolve() / ("media-smoke-" + uuid.uuid4().hex)
    (root / "scratch").mkdir(parents=True, exist_ok=False)
    (root / "media").mkdir()
    profile = dict(profile, cache_mode="persistent", cache_dir=str(root / "conditioning"),
                   conditioning_cache_size=0)
    request = dict(output_root=str(root / "media"), prompt="A small red ceramic teapot on a wooden table, daylight",
                   width=512, height=512, steps=4, seed=424242, sampler="euler",
                   scheduler="auto", guidance=1.0)
    receipt = dict(schema=1, status="failed", worker_sha256=digest(args.worker),
                   profile=profile, profile_sha256=digest(args.profile),
                   component_sha256=component_hashes, request=request, runs=[])
    try:
        for attempt in (1, 2):
            worker = Worker(args.worker.resolve(), args.sdk.resolve(), root, attempt, args.timeout)
            try:
                health = worker.request("health", "health")["metrics"]
                if not health.get("fingerprint", {}).get("available"):
                    raise RuntimeError("HIP fingerprint unavailable")
                worker.request("load", "load_model", {"profile": profile})
                generated = worker.request("generate", "generate_image", request)
                artifact = generated["artifacts"][0]
                path = Path(artifact["path"]).resolve()
                if not path.is_relative_to((root / "media").resolve()):
                    raise RuntimeError("Artifact is outside the test output root")
                with path.open("rb") as f:
                    header = f.read(24)
                if header[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", header[16:24]) != (512, 512):
                    raise RuntimeError("Invalid PNG dimensions")
                if digest(path) != artifact["sha256"]:
                    raise RuntimeError("Artifact hash mismatch")
                status = worker.request("status", "status")["metrics"]
                worker.request("unload", "unload_model")
                unloaded = worker.request("unloaded", "status")["metrics"]
                if unloaded["resident"]:
                    raise RuntimeError("Worker retained the model after unload")
                receipt["runs"].append(dict(health=health["fingerprint"], artifact=artifact,
                                            cache=status["cache"], unloaded=True))
            finally:
                worker.close()
        first, second = receipt["runs"]
        receipt["byte_exact"] = first["artifact"]["sha256"] == second["artifact"]["sha256"]
        if first["cache"]["writes"] < 1 or second["cache"]["hits"] < 1:
            raise RuntimeError("Persistent conditioning was not reused after restart")
        if not receipt["byte_exact"]:
            raise RuntimeError("Same-seed PNGs differ")
        receipt["status"] = "passed"
    except Exception as exc:
        receipt["error"] = str(exc)
        raise
    finally:
        write_receipt(root / "receipt.json", receipt)
        print("Receipt:", root / "receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
