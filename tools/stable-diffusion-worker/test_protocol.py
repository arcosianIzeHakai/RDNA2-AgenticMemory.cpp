"""Protocol-only tests. These tests never load a model or initialize a GPU."""
import argparse
import json
import os
import queue
import subprocess
import threading


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("worker")
    parser.add_argument("--sdk")
    args = parser.parse_args()
    env = os.environ.copy()
    if args.sdk:
        env["PATH"] = os.pathsep.join([
            os.path.join(args.sdk, "bin"),
            os.path.join(args.sdk, "lib", "llvm", "bin"),
            env.get("PATH", ""),
        ])
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    p = subprocess.Popen([args.worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, env=env, creationflags=flags)
    lines = queue.Queue()

    def read():
        for line in p.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()

    def request(id, command, params=None, ok=True):
        frame = dict(protocol=1, id=id, command=command, params=params or {})
        p.stdin.write((json.dumps(frame) + "\n").encode("utf-8"))
        p.stdin.flush()
        while True:
            line = lines.get(timeout=20)
            assert line is not None, "worker exited early"
            response = json.loads(line)
            assert response["protocol"] == 1 and response["id"] == id, response
            if response["event"] == "progress":
                continue
            assert response["event"] == "result" and response["ok"] == ok, response
            return response

    try:
        health = request("health", "health", {"probe_device": False})["metrics"]
        assert health["backend"] == "hip" and health["architecture"] == "gfx1030"
        assert not health["qualified_image"] and not health["qualified_video"]
        status = request("status", "status")["metrics"]
        assert not status["resident"] and status["current_job"] is None
        assert request("cancel", "cancel", {"target_id": "missing"})["metrics"]["cancelled"] is False
        request("bad", "unknown", ok=False)
        request("backend", "load_model", {"profile": {
            "id": "bad", "kind": "image", "backend": "vulkan",
            "device": 0, "architecture": "gfx1030",
        }}, ok=False)
        request("generate", "generate_image", {"prompt": "test"}, ok=False)
        # Tampered interp negatives (validation runs before any model/GPU use):
        # removed rife_vulkan mode refused by name, rife_hip requires a weights
        # key, and a nonexistent weights path is refused.
        rv = request("rife_vulkan", "generate_video",
                     {"prompt": "test", "latent_interp_2x": True, "latent_interp_mode": "rife_vulkan"}, ok=False)
        assert "unsupported and removed" in rv["error"]["message"], rv
        nw = request("rife_hip_no_weights", "generate_video",
                     {"prompt": "test", "latent_interp_2x": True, "latent_interp_mode": "rife_hip"}, ok=False)
        assert "interp_rife_weights is required" in nw["error"]["message"], nw
        bad = request("rife_hip_bad_weights", "generate_video",
                      {"prompt": "test", "latent_interp_2x": True, "latent_interp_mode": "rife_hip",
                       "interp_rife_weights": "missing-rife-weights.packed"}, ok=False)
        assert "does not exist or is not a regular file" in bad["error"]["message"], bad
        request("unload", "unload_model")
        request("shutdown", "shutdown")
        assert p.wait(timeout=20) == 0
        print("Protocol regression checks passed; no model loaded.")
    finally:
        if p.poll() is None:
            p.kill()  # Only the process created by this test.
            p.wait()


if __name__ == "__main__":
    main()
