"""Validate GGUF rejection paths without initializing HIP or loading models."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import uuid


def gguf(path, tensor_type, block_bytes):
    name = b"weight"
    header = (b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
              + struct.pack("<Q", len(name)) + name
              + struct.pack("<IQQIQ", 2, 32, 2, tensor_type, 0))
    header += bytes((-len(header)) % 32)
    path.write_bytes(header + bytes(block_bytes * 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--sdk", required=True, type=Path)
    args = parser.parse_args()
    root = args.scratch / ("profile-test-" + uuid.uuid4().hex)
    root.mkdir(parents=True)
    q8, q4, invalid = root / "q8.gguf", root / "q4.gguf", root / "invalid.gguf"
    gguf(q8, 8, 34)
    gguf(q4, 2, 18)
    invalid.write_bytes(b"not a GGUF")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(args.sdk / "bin"),
                                   str(args.sdk / "lib" / "llvm" / "bin"),
                                   env.get("PATH", "")])
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    for diffusion, encoder, message in [
        (q4, q8, "Q8_0 matrix weights"),
        (q8, invalid, "valid GGUF files"),
    ]:
        profile = dict(id="test", kind="image", backend="hip", device=0,
                       architecture="gfx1030", diffusion_path=str(diffusion.resolve()),
                       encoder_path=str(encoder.resolve()), vae_path=str(invalid.resolve()))
        request = dict(protocol=1, id="load", command="load_model", params=dict(profile=profile))
        stop = dict(protocol=1, id="stop", command="shutdown", params={})
        # Keep stdin open until the load result, so EOF cannot cancel the request.
        p = subprocess.Popen([str(args.worker.resolve())], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             env=env, creationflags=flags)
        try:
            p.stdin.write((json.dumps(request) + "\n").encode()); p.stdin.flush()
            while True:
                frame = json.loads(p.stdout.readline())
                if frame["event"] == "result":
                    assert not frame["ok"] and message in frame["error"]["message"], frame
                    break
            p.stdin.write((json.dumps(stop) + "\n").encode()); p.stdin.flush()
            assert json.loads(p.stdout.readline())["ok"]
            assert p.wait(timeout=20) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    print("Q8 metadata rejection checks passed without HIP initialization.")
    print("Test data:", root)


if __name__ == "__main__":
    main()
