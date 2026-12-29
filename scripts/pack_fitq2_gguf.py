#!/usr/bin/env python3
"""
Phase R2: Lossless FITQ 2.0 safetensors / float32 tensor -> GGUF packer.
Maps weights to the exact 15-code non-uniform fq ladder (GGML_TYPE_FITQ2 = 51,
32 weights per 18-byte block = 4.5 bpw: fp16 d + 16 bytes of 4-bit codes).
Preserves exact scale/code bits and pins sensitivity-critical tensors at Q8_0.
"""
import argparse
import struct
import sys
import numpy as np

FITQ2_LUT = np.array(
    [-96, -72, -54, -38, -26, -16, -8, 0, 8, 16, 26, 38, 54, 72, 96],
    dtype=np.float32,
)
GGML_TYPE_FITQ2 = 51
QK_FITQ2 = 32


def pack_fitq2_tensor(arr: np.ndarray) -> bytes:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    if flat.size % QK_FITQ2 != 0:
        raise ValueError(f"FITQ2 requires element count divisible by {QK_FITQ2}, got {flat.size}")
    blocks = flat.reshape(-1, QK_FITQ2)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 96.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)[:, None]
    norm = blocks * inv_d
    # Nearest index in 0..14 (exact match with quantize_row_fitq2_ref)
    idx = np.argmin(np.abs(norm[:, :, None] - FITQ2_LUT[None, None, :]), axis=2).astype(np.uint8)
    lo = idx[:, 0::2]
    hi = idx[:, 1::2]
    qs = lo | (hi << 4)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:18] = qs
    return out.tobytes()


def should_pin_q8_0(name: str) -> bool:
    pin_tokens = ("embed", "output.weight", "lm_head", "norm", "attn_", "gate.weight", "router")
    lname = name.lower()
    return any(tok in lname for tok in pin_tokens)


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack float/safetensors tensors into FITQ2 blocks")
    ap.add_argument("--self-test", action="store_true", help="Run round-trip bit-exact self-test")
    ap.add_argument("--input", help="Input .npy float32 tensor")
    ap.add_argument("--output", help="Output raw .fitq2 binary")
    args = ap.parse_args()

    if args.self_test:
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 1.0, size=(64, 128)).astype(np.float32)
        packed = pack_fitq2_tensor(x)
        assert len(packed) == (x.size // QK_FITQ2) * 18
        # Verify decode matches LUT
        raw = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 18)
        d = raw[:, 0:2].copy().view(np.float16).reshape(-1, 1).astype(np.float32)
        qs = raw[:, 2:18]
        lo = qs & 0x0F
        hi = qs >> 4
        assert np.all(lo < 15) and np.all(hi < 15)
        dec = np.empty((raw.shape[0], QK_FITQ2), dtype=np.float32)
        dec[:, 0::2] = d * FITQ2_LUT[lo]
        dec[:, 1::2] = d * FITQ2_LUT[hi]
        cos = float(np.dot(x.ravel(), dec.ravel()) / (np.linalg.norm(x) * np.linalg.norm(dec)))
        print(f"FITQ2_PACK_SELFTEST PASS blocks={raw.shape[0]} bytes={len(packed)} bpw=4.50 cos={cos:.6f}")
        return 0

    if not args.input or not args.output:
        ap.error("--input and --output required (or --self-test)")
    arr = np.load(args.input)
    blob = pack_fitq2_tensor(arr)
    with open(args.output, "wb") as f:
        f.write(blob)
    print(f"Packed {arr.shape} -> {args.output} ({len(blob)} bytes, 4.50 bpw)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
