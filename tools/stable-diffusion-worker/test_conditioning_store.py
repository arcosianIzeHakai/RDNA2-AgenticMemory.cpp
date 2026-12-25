"""Exercise persistent conditioning in separate CPU-only processes."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import uuid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test_exe", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    root = args.scratch / ("conditioning-test-" + uuid.uuid4().hex)
    root.mkdir(parents=True, exist_ok=False)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def run(mode):
        subprocess.run([str(args.test_exe.resolve()), mode, str(root.resolve())],
                       check=True, timeout=30, creationflags=flags)

    run("write")
    run("read")  # A new process, with no in-memory cache.
    run("identity-miss")
    run("prompt-miss")
    run("reference-miss")
    run("budget-miss")
    files = list(root.glob("*.cond"))
    assert len(files) == 1, files
    entry = files[0]
    original = entry.read_bytes()
    bad = bytearray(original)
    bad[-1] ^= 1
    entry.write_bytes(bad)
    run("corrupt-miss")
    # A valid checksum cannot make an invalid tensor rank acceptable.
    bad = bytearray(original)
    bad[88:96] = (2**63).to_bytes(8, "little")
    bad[52:84] = hashlib.sha256(bad[84:]).digest()
    entry.write_bytes(bad)
    run("invalid-shape-miss")
    entry.write_bytes(original)
    run("read")
    run("large-write")
    run("large-read")  # 12 MiB tensor crosses the 1 MiB streaming block.
    print("Persistent conditioning restart, identity, input, checksum and shape checks passed.")
    print("Test data:", root)


if __name__ == "__main__":
    main()
