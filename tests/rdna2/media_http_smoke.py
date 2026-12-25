"""Isolated HTTP smoke test. Usage: python media_http_smoke.py SERVER FAKE_WORKER SCRATCH_DIR.

Starts and stops only its own loopback router. No model weights or GPU are used.
All generated files and server logs remain in a unique directory under SCRATCH_DIR.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def main():
    server, worker, scratch = map(lambda s: Path(s).resolve(), sys.argv[1:4])
    scratch.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="media-http-", dir=scratch))
    models = root / "models"
    models.mkdir()
    # A catalogue entry only. It must never be loaded.
    (models / "fence-fixture.gguf").write_bytes(b"")
    for name in ("diffusion", "encoder", "vae"):
        (root / name).write_bytes(name.encode())
    profile = dict(id="fixture", kind="image", backend="hip", architecture="gfx1030",
                   device=0, weight_format="q8", diffusion_path=str(root / "diffusion"),
                   encoder_path=str(root / "encoder"), vae_path=str(root / "vae"),
                   cache={"mode": "disabled", "conditioning_cache_size": 0})
    cfg = dict(version=1, worker_path=str(worker), output_root=str(root / "output"),
               profiles=[profile, dict(profile, id="fixture-fail-load")])
    raw = json.dumps(cfg, indent=2).encode("utf-8")
    temp = root / "profiles.tmp"
    temp.write_bytes(raw)
    temp.replace(root / "profiles.json")
    assert json.loads((root / "profiles.json").read_bytes()) == cfg
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "BEELLAMA_", "MSTY_"))}
    env.update(BEELLAMA_MEDIA_PROFILES_CONFIG=str(root / "profiles.json"),
               LLAMA_API_KEY=key, LLAMA_CACHE=str(root / "cache"),
               LLAMA_RUNTIME_WORKSPACE=str(root / "workspace"),
               LLAMA_RUNTIME_MODELS_DIR=str(models),
               LLAMA_MEMORY_ARCHIVE_DIR=str(root / "archive"),
               LLAMA_AUTO_SSD_CACHE_POLICY=str(root / "policy.json"),
               LLAMA_MEDIA_CACHE_DIR=str(root / "media-cache"),
               LLAMA_RUNTIME_TOOL_ARTIFACTS_DIR=str(root / "artifacts"),
               LOCALAPPDATA=str(root / "local"), APPDATA=str(root / "roaming"),
               HF_HOME=str(root / "hf"), TEMP=str(root), TMP=str(root),
               HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
               CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key_name in ("LLAMA_ARG_API_KEY_FILE", "LLAMA_SERVER_ROUTER_PORT",
                     "LLAMA_SERVER_CHILD_ROLE", "BEELLAMA_MEDIA_LEASE_TOKEN"):
        env.pop(key_name, None)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    log = (root / "server.log").open("wb")
    proc = subprocess.Popen([str(server), "--host", "127.0.0.1", "--port", str(port),
                             "--models-dir", str(models), "--no-models-autoload",
                             "--device", "none", "--offline"], cwd=root, env=env,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                            creationflags=flags)
    base = f"http://127.0.0.1:{port}"

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, body=None, auth=True):
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(base + path, headers=headers,
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with opener.open(req, timeout=10) as res:
                return res.status, json.load(res)
        except urllib.error.HTTPError as err:
            try:
                value = json.loads(err.read())
            except ValueError:
                value = {}
            return err.code, value

    def op(name, **params):
        return request("/v1/runtime", {"op": name, "params": params})

    def wait(job_id, wanted=None):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            status, response = op("media.status", job_id=job_id)
            assert status == 200, response
            job = response["job"]
            if job["state"] in ("completed", "failed", "cancelled"):
                if wanted:
                    assert job["state"] == wanted, job
                return job
            if wanted == "generating" and job["state"] == "generating":
                return job
            time.sleep(0.05)
        raise AssertionError("media job timed out")

    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise AssertionError(f"router exited {proc.returncode}; see {root}")
            try:
                if request("/health")[0] == 200:
                    break
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.25)
        else:
            raise AssertionError(f"router startup timed out; see {root}")

        assert request("/v1/runtime", {"op": "media.models"}, auth=False)[0] in (401, 403)
        status, response = op("media.models")
        assert status == 200 and len(response["profiles"]) == 2, response
        for internal in ("media.lease_park", "media.lease_restore", "media.local_park", "media.local_restore"):
            assert op(internal)[0] == 403, internal

        status, response = op("media.generate_image", profile_id="fixture",
                              prompt="fixture:slow")
        assert status == 200, response
        slow_id = response["job_id"]
        wait(slow_id, "generating")
        status, response = request("/models/load", {"model": "fence-fixture"})
        assert status >= 400 and "media GPU lease" in json.dumps(response), response
        status, response = op("media.cancel", job_id=slow_id)
        assert status == 200, response
        wait(slow_id, "cancelled")

        for profile_id, prompt in (("fixture-fail-load", "test"), ("fixture", "fixture:fail")):
            status, response = op("media.generate_image", profile_id=profile_id, prompt=prompt)
            assert status == 200, response
            wait(response["job_id"], "failed")

        params = dict(profile_id="fixture", prompt="fixture:ok", seed=42, replay=True)
        status, response = op("media.generate_image", **params)
        assert status == 200, response
        job_id = response["job_id"]
        job = wait(job_id, "completed")
        artifact = job["artifacts"][0]
        status, part = op("media.artifact", job_id=job_id, offset=0, length=8)
        assert status == 200 and part["next_offset"] == 8, part
        status, rest = op("media.artifact", job_id=job_id, offset=8, length=4096)
        assert status == 200 and rest["next_offset"] == rest["total_bytes"], rest
        data = base64.b64decode(part["data_base64"]) + base64.b64decode(rest["data_base64"])
        assert hashlib.sha256(data).hexdigest() == artifact["sha256"]
        status, response = op("media.generate_image", **params)
        assert status == 200, response
        replay = wait(response["job_id"], "completed")
        assert replay["replayed"] and replay["artifacts"][0]["path"] == artifact["path"], replay
        print(f"Media HTTP smoke passed. Evidence: {root}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


if __name__ == "__main__":
    main()
