"""Create deterministic numerical test vectors; never opens a GGUF or model."""
import argparse
import math
from pathlib import Path
import struct

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("xb") as stream:
    for group in range(112):
        vector = [
            (group % 7 - 3) * 5.0 + math.sin((group + 1) * (index + 1) * 0.013)
            for index in range(512)
        ]
        stream.write(struct.pack("<512f", *vector))
print(f"Wrote112 synthetic512-float groups to {args.output}")
